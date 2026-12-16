"""Post-hoc analyses of the saved test scores of the chosen audit model.

These analyses were declared in the design file after the single test run and before any of
their figures was computed. They read the test scores saved by that run and the training split;
they do not read the test split again, and they change no model, threshold or input. The
pre-registered test results stay the official ones.

H1 repeats the headline test figures without one owner group. H2 scores each test row with its
owner group's training label rate (groups without training rows get the training rate of all
rows) and compares that score with the chosen model overall and without the group, with the
design's domain-level bootstrap. H3 divides each owner group's test PR-AUC by its test label rate
(a ranking by chance has a PR-AUC near the label rate) and summarises it weighted by test rows.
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

from piracylens.audit.evaluate import REPORT, _threshold_report, threshold_counts
from piracylens.audit.models import (
    DEFAULT_FEATURES,
    DEFAULT_OUT_DIR,
    MISSING,
    AuditEncoder,
    _interval,
    _value,
    bootstrap,
    domain_draws,
    rank_rows,
    row_metrics,
)
from piracylens.audit.preregistration import Preregistration, load_preregistration

# The saved models were written while the model module ran as a script, so their files name the
# encoder class as an attribute of the running script; this module must therefore expose it.
__all__ = ["AuditEncoder", "group_names_by_code", "group_rates", "lift_summary", "run"]

SCORES = "evaluation_test_scores.npz"
OUT = "posthoc_test.json"


def group_names_by_code(
    con: duckdb.DuckDBPyConnection, features: Path
) -> tuple[list[str], np.ndarray]:
    """Owner-group names in the order of the saved group codes, with their test row counts."""
    rows = con.execute(
        f"""SELECT coalesce(owner_group, '{MISSING}') AS g, count(*) FROM read_parquet(?)
            WHERE split = 'test' GROUP BY 1 ORDER BY 1""",
        [str(features)],
    ).fetchall()
    return [r[0] for r in rows], np.array([r[1] for r in rows])


def group_rates(con: duckdb.DuckDBPyConnection, features: Path) -> tuple[dict[str, float], float]:
    """Training label rate per owner group, and the training rate of all rows."""
    rows = con.execute(
        f"""SELECT coalesce(owner_group, '{MISSING}'), avg(label_primary::DOUBLE)
            FROM read_parquet(?) WHERE split = 'train' GROUP BY 1""",
        [str(features)],
    ).fetchall()
    overall = con.execute(
        "SELECT avg(label_primary::DOUBLE) FROM read_parquet(?) WHERE split = 'train'",
        [str(features)],
    ).fetchone()[0]
    return {g: float(r) for g, r in rows}, float(overall)


def lift_summary(per_group: dict[str, Any]) -> dict[str, Any]:
    """Per-group lift on test (PR-AUC over label rate) and its row-weighted summary."""
    rows = []
    for name, g in per_group.items():
        t = g["test"]
        if t["pr_auc"] is None or not t["label_rate"]:
            continue
        rows.append({"group": name, "rows": t["rows"], "label_rate": t["label_rate"],
                     "pr_auc": t["pr_auc"], "lift": t["pr_auc"] / t["label_rate"]})  # fmt: skip
    rows.sort(key=lambda r: (-r["rows"], r["group"]))
    n = np.array([r["rows"] for r in rows], dtype=float)
    lift = np.array([r["lift"] for r in rows])
    order = np.argsort(lift)
    cum = np.cumsum(n[order]) / n.sum()
    return {
        "groups": rows,
        "row_weighted_mean_lift": float((lift * n).sum() / n.sum()),
        "row_weighted_median_lift": float(lift[order][np.searchsorted(cum, 0.5)]),
        "share_of_rows_with_lift_below_2": float(n[lift < 2].sum() / n.sum()),
    }


def run(
    p: Preregistration,
    features: Path,
    out_dir: Path,
    *,
    dry_run: bool = False,
    workers: int = 3,
) -> dict[str, Any] | None:
    ph = p.posthoc
    t0 = time.perf_counter()
    if not (out_dir / REPORT).is_file() or not (out_dir / SCORES).is_file():
        raise SystemExit("the single test run's report and saved scores are needed first")
    con = duckdb.connect()
    names, counts = group_names_by_code(con, features)
    saved = np.load(out_dir / SCORES)
    gid = saved["gid"]
    if len(names) != int(gid.max()) + 1 or not np.array_equal(
        np.bincount(gid, minlength=len(names)), counts
    ):
        raise SystemExit("the saved group codes do not match the test split's owner groups")
    if ph.without_group not in names:
        raise SystemExit(f"{ph.without_group!r} is not an owner group of the test split")
    out_code = names.index(ph.without_group)
    rates, overall = group_rates(con, features)
    con.close()
    m = joblib.load(out_dir / "xgboost.joblib")
    if not np.isclose(overall, m["base_rate"], rtol=1e-9):
        raise SystemExit("the training rate differs from the chosen model's stored base rate")
    print(
        f"test rows {len(gid):,}; {ph.without_group}: {int(counts[out_code]):,} rows; "
        f"{sum(g in rates for g in names)} of {len(names)} test owner groups have training rows"
    )
    if dry_run:
        print(f"dry run: no test label read, nothing written ({time.perf_counter() - t0:.1f}s)")
        return None

    y = saved["label_primary"].astype(np.uint8)
    dom = saved["did"].astype(np.int32)
    n_domains = int(dom.max()) + 1
    s = saved["chosen"]
    urls = saved["no_action_urls"]
    prob = m["calibrator"].predict(s).astype(np.float32)
    code_rate = np.array([rates.get(g, overall) for g in names])
    gr = code_rate[gid]
    keep = gid != out_code
    masks = {"all": np.ones(len(y), dtype=bool), f"without_{ph.without_group}": keep}
    cases = {}
    for name, mk in masks.items():
        cases[("model", name)] = rank_rows(s[mk], y[mk], prob[mk], dom[mk])
        cases[("group_rate", name)] = rank_rows(gr[mk], y[mk], gr[mk].astype(np.float32), dom[mk])
    point = {k: row_metrics(r, np.ones(len(r.y)), p.precision_target) for k, r in cases.items()}
    t = time.perf_counter()
    boot = bootstrap(cases, n_domains, p, p.bootstrap_resamples, workers, scratch=out_dir)
    t_boot = time.perf_counter() - t
    draws = domain_draws(n_domains, p.seed, p.bootstrap_resamples)
    conf = p.bootstrap_confidence
    subsets = []
    for name, mk in masks.items():
        e = {"subset": name, "rows": int(mk.sum()), "label_rate": _value(y[mk].mean())}
        for j, metric in ((0, "pr_auc"), (2, "brier")):
            mv, gv = point[("model", name)][j], point[("group_rate", name)][j]
            bm, bg = boot[("model", name)][:, j], boot[("group_rate", name)][:, j]
            e[metric] = {
                "model": {"value": _value(mv), **_interval(bm, conf)},
                "group_rate": {"value": _value(gv), **_interval(bg, conf)},
                "difference_vs_group_rate": {"value": _value(mv - gv), **_interval(bm - bg, conf)},
            }
        counts_t = threshold_counts(
            s[mk], y[mk].astype(float), urls[mk], dom[mk], m["threshold"], n_domains
        )
        e["at_validation_threshold"] = _threshold_report(counts_t, draws, conf)
        subsets.append(e)
    report = json.loads((out_dir / REPORT).read_text(encoding="utf-8"))
    result = {
        "status": "post-hoc: declared after the single test run, from the saved test scores",
        "without_group": ph.without_group,
        "without_group_share_of_test_positives": _value(y[~keep].sum() / y.sum()),
        "group_rate_source": ph.group_rate_source,
        "subsets": subsets,
        "lift": lift_summary(report["per_group"]),
        "bootstrap_seconds": round(t_boot, 1),
    }
    out = out_dir / OUT
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(out)

    def fmt(v: dict[str, Any]) -> str:
        if v.get("value") is None:
            return "n/a"
        ci = "" if v.get("ci_low") is None else f" [{v['ci_low']:.4f}, {v['ci_high']:.4f}]"
        return f"{v['value']:.4f}{ci}"

    print(f"POST-HOC (not pre-registered). {ph.without_group} holds "
          f"{result['without_group_share_of_test_positives']:.1%} of test positives")  # fmt: skip
    for e in subsets:
        print(f"  {e['subset']:<16} rows {e['rows']:>11,}  label rate {e['label_rate']:.4f}")
        for metric in ("pr_auc", "brier"):
            print(f"      {metric:<7}" + "  ".join(f"{k} {fmt(v)}" for k, v in e[metric].items()))
        a = e["at_validation_threshold"]
        print(
            f"      at the validation threshold: precision {fmt(a['precision'])}, recall "
            f"{fmt(a['recall'])}, no-action URLs {fmt(a['no_action_url_share'])}"
        )
    lf = result["lift"]
    print(
        f"  lift over {len(lf['groups'])} groups: row-weighted mean {lf['row_weighted_mean_lift']:.2f}, "
        f"median {lf['row_weighted_median_lift']:.2f}; rows in groups with lift < 2: "
        f"{lf['share_of_rows_with_lift_below_2']:.1%}"
    )
    print(f"written {out} ({time.perf_counter() - t0:.0f}s)")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Post-hoc analyses of the saved test scores.")
    parser.add_argument("--dry-run", action="store_true", help="read no test label, write nothing")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    run(
        load_preregistration(),
        args.features,
        args.out_dir,
        dry_run=args.dry_run,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
