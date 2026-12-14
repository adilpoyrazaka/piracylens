"""The single test evaluation of the chosen audit model, with the business metric and checks.

Everything here is fixed in the design file before the test set is read, and one run reads it:
the run refuses to start when its report already exists. The chosen gradient-boosted trees are
scored on test with the stored validation threshold and isotonic calibrator, unchanged. PR-AUC
and Brier are paired with the domain past rate and the logistic regression, overall, by domain
history and for domains that first appear on or after the test start, with the design's
domain-level bootstrap. Precision and recall at the stored threshold are reported as reached on
test, and the business metric is the share and count of test no-action URLs in flagged rows.

The checks refit the chosen model's settings on variants of the stored training sample with the
saved encoding (requests filed from the stability start; without the excluded owner groups;
without the reporter inputs), with the class weight recomputed from each variant's rows. Each is
scored on validation and test in the same run against the chosen model on the same rows; a
PR-AUC drop above the design's gap counts as large. Per-group figures cover owner groups with
enough test rows, and the no-reporter table adds the rows whose owner entered the scope only
through the design's source subset. Before any of this the saved model must reproduce its stored
validation PR-AUC. `--dry-run` reads no label and no outcome counter.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import xgboost

from piracylens.audit.leakage import column_inputs, input_columns, stored_pr_auc, tree_settings
from piracylens.audit.models import (
    CHUNK_ROWS,
    DEFAULT_FEATURES,
    DEFAULT_OUT_DIR,
    DEFAULT_SAMPLE,
    INPUT_SELECT,
    MISSING,
    AuditEncoder,
    _connect,
    _interval,
    _peak_gb,
    _same_vocabulary,
    _sample_pos_weight,
    _select,
    _value,
    bootstrap,
    domain_draws,
    draw_sample,
    rank_rows,
    read_sample_rows,
    row_metrics,
    score,
    use_sample,
)
from piracylens.audit.preregistration import SOURCE_FLAGS, Preregistration, load_preregistration

# The saved models were written while the model module ran as a script, so their files name the
# encoder class as an attribute of the running script; this module must therefore expose it.
__all__ = ["AuditEncoder", "run", "stage", "threshold_counts"]

DEFAULT_SCOPED_REQUESTS = Path("data/interim/scoped_requests.parquet")
DEFAULT_SCOPED_DOMAINS = Path("data/interim/scoped_domains.parquet")
REPORT = "evaluation_test.json"
SUBSETS = ("all", "with_history", "without_history", "unseen_domains")


def stage(
    con: duckdb.DuckDBPyConnection,
    p: Preregistration,
    features: Path,
    scoped_requests: Path,
    scoped_domains: Path,
    split: str,
    *,
    labels: bool,
) -> int:
    """One split's rows in a temp table `ev`, with row number, dense domain id and row flags."""
    n, distinct = con.execute(
        "SELECT count(*), count(DISTINCT (request_id, domain)) FROM read_parquet(?) WHERE split = ?",
        [str(features), split],
    ).fetchone()
    if n != distinct:
        raise SystemExit(f"{split}: {n - distinct} repeated (request, domain) rows")
    listed = list(p.source_subset)
    others = sorted(SOURCE_FLAGS - set(listed))
    only = f"({' OR '.join(listed)})" + (f" AND NOT ({' OR '.join(others)})" if others else "")
    decided = " + ".join(p.decided_counters) + " > 0"
    ctes = [f"src AS (SELECT request_id, {only} AS source_only FROM read_parquet(?))"]
    params = [str(scoped_requests)]
    extra, join = "", ""
    if labels:
        ctes.append(
            f"""u AS (SELECT request_id, lower(trim(domain)) AS domain,
                         sum({p.label_counter}) AS no_action_urls
                  FROM read_parquet(?) WHERE in_window AND {decided} GROUP BY 1, 2)"""
        )
        params.append(str(scoped_domains))
        extra = (
            ", label_primary, has_domain_history AS history_flag, "
            "coalesce(u.no_action_urls, 0)::DOUBLE AS no_action_urls"
        )
        join = "LEFT JOIN u USING (request_id, domain)"
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE ev AS
            WITH {", ".join(ctes)}
            SELECT (row_number() OVER (ORDER BY domain, request_id) - 1)::BIGINT AS rn,
                   (dense_rank() OVER (ORDER BY domain) - 1)::BIGINT AS did,
                   request_id,
                   (dense_rank() OVER (ORDER BY coalesce(owner_group, '{MISSING}')) - 1)::INTEGER
                       AS gid,
                   {_select(INPUT_SELECT)},
                   coalesce(src.source_only, false) AS source_only,
                   NOT coalesce(has_domain_age AND epoch(requested_at_utc)
                       - domain_age_days * 86400 < epoch(TIMESTAMP '{p.test.start}'), false)
                       AS unseen{extra}
            FROM read_parquet(?) AS f LEFT JOIN src USING (request_id) {join}
            WHERE split = ?""",
        [*params, str(features), split],
    )
    return con.execute("SELECT count(*) FROM ev").fetchone()[0]


def group_names(con: duckdb.DuckDBPyConnection) -> tuple[list[str], np.ndarray]:
    """Owner-group names by code, and the row count of each code, for the staged split."""
    rows = con.execute(
        f"SELECT gid, any_value(coalesce(owner_group, '{MISSING}')), count(*) FROM ev "
        "GROUP BY 1 ORDER BY 1"
    ).fetchall()
    return [r[1] for r in rows], np.array([r[2] for r in rows])


def chunks(con: duckdb.DuckDBPyConnection, n: int, rows: int):
    for start in range(0, n, rows):
        yield con.execute(
            "SELECT * FROM ev WHERE rn >= ? AND rn < ? ORDER BY rn", [start, start + rows]
        ).fetchnumpy()


def threshold_counts(
    s: np.ndarray, y: np.ndarray, urls: np.ndarray, domain: np.ndarray, threshold: float, n: int
) -> np.ndarray:
    """Per domain: flagged rows, flagged positives, positives, flagged no-action URLs, all."""
    flag = s >= threshold
    pos = y > 0.5
    out = np.zeros((n, 5))
    for j, v in enumerate((flag, flag & pos, pos, np.where(flag, urls, 0.0), urls)):
        out[:, j] = np.bincount(domain, weights=v.astype(float), minlength=n)
    return out


def _at_threshold(totals: np.ndarray) -> dict[str, float | None]:
    flagged, tp, pos, url_flagged, url_all = totals
    return {
        "flagged_rows": float(flagged),
        "precision": _value(tp / flagged) if flagged else None,
        "recall": _value(tp / pos) if pos else None,
        "no_action_urls_flagged": float(url_flagged),
        "no_action_urls": float(url_all),
        "no_action_url_share": _value(url_flagged / url_all) if url_all else None,
    }


def _threshold_report(counts: np.ndarray, draws: np.ndarray, conf: float) -> dict[str, Any]:
    point = _at_threshold(counts.sum(axis=0))
    boot = draws @ counts  # resamples x 5
    with np.errstate(invalid="ignore", divide="ignore"):
        ratios = {
            "precision": boot[:, 1] / boot[:, 0],
            "recall": boot[:, 1] / boot[:, 2],
            "no_action_url_share": boot[:, 3] / boot[:, 4],
        }
    out = {}
    for key, value in point.items():
        out[key] = {"value": value}
        if key in ratios:
            out[key].update(_interval(ratios[key], conf))
    return out


def _pr_auc(s: np.ndarray, y: np.ndarray, domain: np.ndarray, target: float) -> float | None:
    if len(y) == 0:
        return None
    r = rank_rows(s, y, s, domain)
    return _value(row_metrics(r, np.ones(len(r.y)), target)[0])


def _gap(main: float | None, other: float | None, large: float) -> dict[str, Any]:
    if main is None or other is None:
        return {"main": main, "variant": other, "drop": None, "large": None}
    return {"main": main, "variant": other, "drop": main - other, "large": main - other > large}


def _fit(params: dict[str, Any], x: Any, y: np.ndarray, weighted: bool) -> tuple[Any, float]:
    if weighted:
        params = {**params, "scale_pos_weight": _sample_pos_weight(y)}
    t = time.perf_counter()
    model = xgboost.XGBClassifier(**params).fit(x, y)
    return model, round(time.perf_counter() - t, 1)


def _variant_info(model: Any, rows: np.ndarray, cols: np.ndarray | None) -> dict[str, Any]:
    return {
        "training_rows": int(rows.sum()),
        "columns": None if cols is None else len(cols),
        "class_weight": model.get_params().get("scale_pos_weight"),
    }


def _score_split(con, n, encoder, models, chunk_rows, *, labels: bool) -> dict[str, np.ndarray]:
    """One pass: encode each chunk once and score every model on its columns."""
    names = list(models)
    out = {k: np.empty(n) for k in names}
    keep = ["did", "gid", "source_only", "unseen", "has_domain_history", "domain_past_rate"]
    if labels:
        keep += ["label_primary", "no_action_urls"]
    cols = {k: [] for k in keep}
    pos = 0
    for chunk in chunks(con, n, chunk_rows):
        x = encoder.transform(chunk)
        m = x.shape[0]
        for k in names:
            model, columns, trees = models[k]
            out[k][pos : pos + m] = score(model, x if columns is None else x[:, columns], trees)
        for k in keep:
            cols[k].append(np.asarray(chunk[k]))
        pos += m
    if pos != n:
        raise SystemExit("rows changed while scoring")
    for k in names:
        if not np.isfinite(out[k]).all():
            raise SystemExit(f"non-finite scores from {k}, stopped before any output")
    out.update({k: np.concatenate(v) for k, v in cols.items()})
    return out


def run(
    p: Preregistration,
    features: Path,
    sample_path: Path,
    out_dir: Path,
    scoped_requests: Path = DEFAULT_SCOPED_REQUESTS,
    scoped_domains: Path = DEFAULT_SCOPED_DOMAINS,
    *,
    dry_run: bool = False,
    memory_limit: str = "14GB",
    chunk_rows: int = CHUNK_ROWS,
    workers: int = 6,
) -> dict[str, Any] | None:
    """Score the chosen model once on test, with the business metric and the checks."""
    fe = p.final_evaluation
    t0 = time.perf_counter()
    report_path = out_dir / REPORT
    if report_path.exists():
        raise SystemExit(f"{report_path} exists: the test set has been read; nothing run")
    if not sample_path.is_file():
        raise SystemExit(f"{sample_path} must already hold the models' training sample")
    saved = joblib.load(out_dir / "xgboost.joblib")
    encoder, winner, n_trees = saved["encoder"], saved["model"], saved["n_trees"]
    threshold, calibrator, base_rate = saved["threshold"], saved["calibrator"], saved["base_rate"]
    ref = joblib.load(out_dir / "logreg.joblib")
    if (
        not _same_vocabulary(encoder, ref["encoder"])
        or encoder.n_columns != ref["encoder"].n_columns
    ):
        raise SystemExit("the logistic regression was not fitted on the same encoding")
    if threshold is None:
        raise SystemExit("the chosen model has no stored validation threshold")
    columns = column_inputs(encoder)
    no_reporter = np.setdiff1d(np.arange(len(columns)), input_columns(columns, fe.reporter_inputs))

    con = _connect(memory_limit)
    ids = draw_sample(con, features, p.require_train_requests(), p.seed)
    use_sample(con, ids, sample_path)  # stops if the file holds another sample
    train = read_sample_rows(con, features, sample_path, labels=not dry_run)
    filed = con.execute(
        """SELECT requested_at_utc >= ?::TIMESTAMP FROM read_parquet(?) AS f
           SEMI JOIN read_parquet(?) AS s USING (request_id)
           WHERE f.split = 'train' ORDER BY request_id, domain""",
        [str(p.stability_train_start), str(features), str(sample_path)],
    ).fetchnumpy()
    recent = np.asarray(next(iter(filed.values())), dtype=bool)
    x_train = encoder.transform(train)
    con.close()
    groups = np.asarray(train["owner_group"])
    kept = ~np.isin(groups, list(p.excluded_groups))

    if dry_run:
        con = _connect(memory_limit)
        n_test = stage(con, p, features, scoped_requests, scoped_domains, "test", labels=False)
        t = time.perf_counter()
        first = next(chunks(con, n_test, chunk_rows))
        x = encoder.transform(first)
        score(winner, x, n_trees)
        score(ref["model"], x)
        per_chunk = time.perf_counter() - t
        n_chunks = -(-n_test // chunk_rows)
        print(
            f"training rows {x_train.shape[0]:,}: {int(recent.sum()):,} filed from "
            f"{p.stability_train_start}, {int(kept.sum()):,} outside {', '.join(p.excluded_groups)}"
        )
        print(
            f"test {n_test:,} rows in {n_chunks} chunks, about {per_chunk:.1f}s to encode and "
            f"score one chunk with two models; peak memory so far {_peak_gb():.1f} GB"
        )
        print(
            f"dry run: no label or outcome counter read, nothing written ({time.perf_counter() - t0:.1f}s)"
        )
        return None

    y_train = np.asarray(train["label_primary"], dtype=float)
    del train
    weight = winner.get_params().get("scale_pos_weight")
    weighted = weight is not None
    if weighted and not np.isclose(weight, _sample_pos_weight(y_train), rtol=1e-12):
        raise SystemExit("the training sample's class weight differs from the saved model's")

    # A weighted winner gets its class weight recomputed from each variant's rows in _fit.
    params = tree_settings(winner, n_trees)
    fits, seconds, variants = {}, {}, {}
    for name, rows, cols in (
        ("stability", recent, None),
        ("without_excluded_groups", kept, None),
        ("without_reporter_inputs", np.ones(len(y_train), dtype=bool), no_reporter),
    ):
        x = x_train[rows] if cols is None else x_train[:, cols]
        model, seconds[name] = _fit(params, x, y_train[rows], weighted)
        fits[name] = (model, cols, n_trees)
        variants[name] = _variant_info(model, rows, cols)
        print(f"fitted {name}: {int(rows.sum()):,} rows, {seconds[name]}s", flush=True)
    del x_train

    models = {"chosen": (winner, None, n_trees), **fits}
    con = _connect(memory_limit)
    n_val = stage(con, p, features, scoped_requests, scoped_domains, "validation", labels=True)
    val = _score_split(con, n_val, encoder, models, chunk_rows, labels=True)
    val["names"], _ = group_names(con)
    stored = stored_pr_auc(out_dir / "xgboost.json")
    got = _pr_auc(
        val["chosen"],
        val["label_primary"].astype(float),
        val["did"],
        p.precision_target,
    )
    if got is None or abs(got - stored) > 1e-6:
        raise SystemExit(f"the saved model does not reproduce its report: {got} vs {stored}")
    print(f"saved model reproduces its validation PR-AUC {stored:.4f}", flush=True)
    n_test = stage(con, p, features, scoped_requests, scoped_domains, "test", labels=True)
    test = _score_split(
        con,
        n_test,
        encoder,
        {**models, "logistic_regression": (ref["model"], None, None)},
        chunk_rows,
        labels=True,
    )
    test["names"], test_group_rows = group_names(con)
    con.close()
    scores_path = out_dir / "evaluation_test_scores.npz"
    tmp_scores = scores_path.with_name("evaluation_test_scores.tmp.npz")
    np.savez(tmp_scores, **{k: v for k, v in test.items() if k != "names"})
    tmp_scores.replace(scores_path)

    # Final evaluation on test.
    y = test["label_primary"].astype(np.uint8)
    dom = test["did"].astype(np.int32)
    n_domains = int(dom.max()) + 1
    hist = test["has_domain_history"].astype(bool)
    past = np.where(hist, test["domain_past_rate"], base_rate).astype(np.float32)
    s = test["chosen"]
    probs = {
        "model": (s, calibrator.predict(s.astype(float)).astype(np.float32)),
        "domain_past_rate": (past, past),
        "logistic_regression": (
            test["logistic_regression"],
            ref["calibrator"].predict(test["logistic_regression"].astype(float)).astype(np.float32),
        ),
    }
    masks = {
        "all": np.ones(n_test, dtype=bool),
        "with_history": hist,
        "without_history": ~hist,
        "unseen_domains": test["unseen"].astype(bool),
    }
    cases = {}
    for who, (sc, pr) in probs.items():
        for name, m in masks.items():
            cases[(who, name)] = rank_rows(sc[m], y[m], pr[m], dom[m])
    point = {k: row_metrics(r, np.ones(len(r.y)), p.precision_target) for k, r in cases.items()}
    t_boot = time.perf_counter()
    boot = bootstrap(cases, n_domains, p, p.bootstrap_resamples, workers, scratch=out_dir)
    t_boot = time.perf_counter() - t_boot
    draws = domain_draws(n_domains, p.seed, p.bootstrap_resamples)
    conf = p.bootstrap_confidence
    final = []
    for name, m in masks.items():
        entry = {
            "subset": name,
            "rows": int(m.sum()),
            "label_rate": _value(y[m].mean()) if m.any() else None,
        }
        for j, metric in ((0, "pr_auc"), (2, "brier")):
            mv = point[("model", name)][j]
            entry[metric] = {
                "model": {"value": _value(mv), **_interval(boot[("model", name)][:, j], conf)}
            }
            for other in ("domain_past_rate", "logistic_regression"):
                ov = point[(other, name)][j]
                diff = boot[("model", name)][:, j] - boot[(other, name)][:, j]
                entry[metric][other] = {
                    "value": _value(ov),
                    **_interval(boot[(other, name)][:, j], conf),
                }
                entry[metric][f"difference_vs_{other}"] = {
                    "value": _value(mv - ov),
                    **_interval(diff, conf),
                }
        counts = threshold_counts(
            s[m], y[m].astype(float), test["no_action_urls"][m], dom[m], threshold, n_domains
        )
        entry["at_validation_threshold"] = _threshold_report(counts, draws, conf)
        final.append(entry)

    # Checks on validation and test, against the chosen model on the same rows.
    def split_checks(d: dict[str, np.ndarray], n_rows: int) -> dict[str, Any]:
        yy = d["label_primary"].astype(float)
        dd = d["did"]
        codes = [i for i, name in enumerate(d["names"]) if name in p.excluded_groups]
        src = d["source_only"].astype(bool)
        notex = ~np.isin(d["gid"], codes)
        every = np.ones(n_rows, dtype=bool)

        def pr(who: str, m: np.ndarray) -> float | None:
            return _pr_auc(d[who][m].astype(float), yy[m], dd[m], p.precision_target)

        out = {
            "stability": _gap(pr("chosen", every), pr("stability", every), p.large_gap_pr_auc),
            "without_excluded_groups": _gap(
                pr("chosen", notex), pr("without_excluded_groups", notex), p.large_gap_pr_auc
            ),
            "without_reporter_inputs": _gap(
                pr("chosen", every), pr("without_reporter_inputs", every), p.large_gap_pr_auc
            ),
            "source_subset": {
                "rows": int(src.sum()),
                **_gap(pr("chosen", src), pr("without_reporter_inputs", src), p.large_gap_pr_auc),
            },
        }
        out["rows"] = {"all": n_rows, "outside_excluded_groups": int(notex.sum())}
        return out

    checks = {"validation": split_checks(val, n_val), "test": split_checks(test, n_test)}
    big = [
        name
        for name, n in zip(test["names"], test_group_rows, strict=True)
        if n >= p.per_group_min_test_rows
    ]
    per_group = {}
    for gname in big:
        row = {}
        for split, d in (("validation", val), ("test", test)):
            m = (
                d["gid"] == d["names"].index(gname)
                if gname in d["names"]
                else np.zeros(len(d["gid"]), bool)
            )
            yy = d["label_primary"].astype(float)
            row[split] = {
                "rows": int(m.sum()),
                "label_rate": _value(yy[m].mean()) if m.any() else None,
                "pr_auc": _pr_auc(d["chosen"][m], yy[m], d["did"][m], p.precision_target),
            }
        per_group[gname] = row

    result = {
        "model": fe.model,
        "test_rows": n_test,
        "test_domains": n_domains,
        "threshold": threshold,
        "precision_target": p.precision_target,
        "bootstrap": {
            "resamples": p.bootstrap_resamples,
            "unit": p.bootstrap_unit,
            "confidence": conf,
            "seed": p.seed,
        },
        "final": final,
        "checks": checks,
        "large_gap_pr_auc": p.large_gap_pr_auc,
        "per_group": per_group,
        "variants": variants,
        "fit_seconds": seconds,
        "bootstrap_seconds": round(t_boot, 1),
        "public_names": fe.public_names,
        "peak_gb": round(_peak_gb(), 2),
    }
    tmp = report_path.with_name(report_path.name + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(report_path)
    _print(result)
    print(f"written {report_path} ({time.perf_counter() - t0:.0f}s, peak {_peak_gb():.1f} GB)")
    return result


def _fmt(v: dict[str, Any]) -> str:
    if v.get("value") is None:
        return "n/a"
    ci = "" if v.get("ci_low") is None else f" [{v['ci_low']:.4f}, {v['ci_high']:.4f}]"
    return f"{v['value']:.4f}{ci}"


def _print(r: dict[str, Any]) -> None:
    print(f"test, read once: {r['test_rows']:,} rows, {r['test_domains']:,} domains")
    for e in r["final"]:
        print(f"  {e['subset']:<16} rows {e['rows']:>11,}  label rate {e['label_rate'] or 0:.4f}")
        for metric in ("pr_auc", "brier"):
            parts = [f"{who} {_fmt(v)}" for who, v in e[metric].items()]
            print(f"      {metric:<7}" + "  ".join(parts))
        a = e["at_validation_threshold"]
        print(
            f"      at the validation threshold: flagged {a['flagged_rows']['value']:,.0f} rows, "
            f"precision {_fmt(a['precision'])}, recall {_fmt(a['recall'])}, no-action URLs "
            f"{a['no_action_urls_flagged']['value']:,.0f} of {a['no_action_urls']['value']:,.0f} "
            f"({_fmt(a['no_action_url_share'])})"
        )
    print(
        f"checks (PR-AUC, chosen vs variant on the same rows; large drop > {r['large_gap_pr_auc']}):"
    )
    for split, c in r["checks"].items():
        for name in (
            "stability",
            "without_excluded_groups",
            "without_reporter_inputs",
            "source_subset",
        ):
            g = c[name]
            if g["drop"] is None:
                print(f"  {split:<10} {name:<26} n/a")
                continue
            flag = "LARGE" if g["large"] else "ok"
            print(
                f"  {split:<10} {name:<26} {g['main']:.4f} vs {g['variant']:.4f} "
                f"(drop {g['drop']:+.4f}) {flag}"
            )
    print(f"per owner group with enough test rows: {len(r['per_group'])}")
    for gname, row in r["per_group"].items():
        t, v = row["test"], row["validation"]
        tp = "n/a" if t["pr_auc"] is None else f"{t['pr_auc']:.4f}"
        vp = "n/a" if v["pr_auc"] is None else f"{v['pr_auc']:.4f}"
        print(f"  {gname:<24} test rows {t['rows']:>10,} PR-AUC {tp}  (validation {vp})")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Single test evaluation of the audit model.")
    parser.add_argument("--dry-run", action="store_true", help="read no label, write nothing")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--scoped-requests", type=Path, default=DEFAULT_SCOPED_REQUESTS)
    parser.add_argument("--scoped-domains", type=Path, default=DEFAULT_SCOPED_DOMAINS)
    parser.add_argument("--memory-limit", default="14GB")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    run(
        load_preregistration(),
        args.features,
        args.sample,
        args.out_dir,
        args.scoped_requests,
        args.scoped_domains,
        dry_run=args.dry_run,
        memory_limit=args.memory_limit,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
