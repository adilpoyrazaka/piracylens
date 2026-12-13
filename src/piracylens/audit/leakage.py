"""Leakage audit of the fitted gradient-boosted trees: which inputs the chosen model uses.

The audit rules are fixed in the design file before any importance is read. This module
computes the first part, the importance of each input: the total gain of every split in the
trees the chosen model actually uses (the saved fit grows more trees and is scored with its
first ones), summed over the encoded columns of each input. A one-hot or flag input counts as
one input, and so do all character n-grams together; the strongest individual n-grams are
listed as well. Inputs are listed from the largest gain down until they carry the design's
share of the total gain, and the inputs built from the outcome counters are always listed.
Gain only selects what to inspect; it favours inputs with many split points and is never the
verdict.

The second part scores each inspected input on its own and refits the model without inputs
that need a closer look. Each inspected input alone (all its encoded columns) is fitted as trees
with the chosen model's settings at the design's depth and size, on the same training sample and
encoding, and scored on validation by PR-AUC. An input at or above the stored logistic
regression's validation PR-AUC is flagged. The chosen model's settings are then refit without
each flagged input, and without the inputs built from the outcome counters together, and the
change in validation PR-AUC is reported. Before any of this, the saved model must reproduce its
own stored validation PR-AUC and the training sample its stored class weight, so every number
here comes from the same rows and encoding as the model under audit. The test set is not read.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import xgboost
from scipy import sparse

from piracylens.audit.models import (
    CHUNK_ROWS,
    DEFAULT_FEATURES,
    DEFAULT_OUT_DIR,
    DEFAULT_SAMPLE,
    FLAG_COLUMNS,
    NUMERIC_COLUMNS,
    ONE_HOT_COLUMNS,
    TOP_K_COLUMNS,
    XGB_N_JOBS,
    AuditEncoder,
    _connect,
    _peak_gb,
    _sample_pos_weight,
    draw_sample,
    rank_rows,
    read_sample_rows,
    row_metrics,
    score,
    stage_validation,
    use_sample,
    validation_chunks,
)
from piracylens.audit.preregistration import (
    LeakageAuditDesign,
    Preregistration,
    load_preregistration,
)

# The saved models were written while the model module ran as a script, so their files name the
# encoder class as an attribute of the running script; this module must therefore expose it.
__all__ = ["AuditEncoder", "column_inputs", "importance", "separation"]

NGRAM_INPUT = "domain_ngrams"
_FEATURE = re.compile(r"f(\d+)")


def column_inputs(encoder: AuditEncoder) -> list[tuple[str, str]]:
    """Return (input, column label) for every encoded column, in matrix order."""
    if encoder.ngrams is None:
        raise RuntimeError("the encoder is not fitted")
    vocab = encoder.ngrams.vocabulary_
    ngrams = [""] * len(vocab)
    for gram, j in vocab.items():
        ngrams[j] = gram
    out = [(NGRAM_INPUT, g) for g in ngrams]
    for c in (*TOP_K_COLUMNS, *ONE_HOT_COLUMNS):
        out.extend((c, str(v)) for v in encoder.categories[c])
    out.extend((c, c) for c in NUMERIC_COLUMNS)
    out.extend((c, c) for c in FLAG_COLUMNS)
    if len(out) != encoder.n_columns:
        raise RuntimeError(f"{len(out)} labelled columns, encoder has {encoder.n_columns}")
    return out


def column_gain(model: Any, n_trees: int, n_columns: int) -> dict[int, float]:
    """Total gain per encoded column over the model's first n_trees trees."""
    booster = model.get_booster()
    if booster.num_features() != n_columns:
        raise RuntimeError(
            f"the model has {booster.num_features()} columns, the encoder {n_columns}"
        )
    if not 1 <= n_trees <= booster.num_boosted_rounds():
        raise RuntimeError(
            f"{n_trees} trees requested, the model has {booster.num_boosted_rounds()}"
        )
    out: dict[int, float] = {}
    for key, gain in booster[0:n_trees].get_score(importance_type="total_gain").items():
        m = _FEATURE.fullmatch(key)
        if m is None:
            raise RuntimeError(f"unexpected feature name {key!r}")
        out[int(m.group(1))] = float(gain)
    return out


def gain_by_input(columns: list[tuple[str, str]], gains: dict[int, float]) -> list[dict[str, Any]]:
    """Sum the gain of each input's columns; largest first, with shares of the total."""
    total = sum(gains.values())
    if total <= 0:
        raise RuntimeError("the model has no split with positive gain")
    per: dict[str, float] = {}
    used: dict[str, int] = {}
    for j, g in gains.items():
        name = columns[j][0]
        per[name] = per.get(name, 0.0) + g
        used[name] = used.get(name, 0) + 1
    ranked = sorted(per, key=lambda k: (-per[k], k))
    rows, cum = [], 0.0
    for name in ranked:
        cum += per[name] / total
        rows.append(
            {
                "input": name,
                "gain": per[name],
                "share": per[name] / total,
                "cumulative_share": cum,
                "columns_used": used[name],
            }
        )
    return rows


def inspected_inputs(rows: list[dict[str, Any]], design: LeakageAuditDesign) -> list[str]:
    """Inputs down to the design's gain share, plus the inputs built from the outcome counters."""
    out: list[str] = []
    for r in rows:
        out.append(r["input"])
        if r["cumulative_share"] >= design.inspect_gain_share - 1e-12:
            break
    out.extend(c for c in design.partition_check_inputs if c not in out)
    return out


def top_columns(
    columns: list[tuple[str, str]], gains: dict[int, float], name: str, k: int
) -> list[dict[str, Any]]:
    """The k columns of one input with the largest gain."""
    total = sum(gains.values())
    own = [(j, g) for j, g in gains.items() if columns[j][0] == name]
    own.sort(key=lambda t: (-t[1], t[0]))
    return [{"column": columns[j][1], "gain": g, "share": g / total} for j, g in own[:k]]


def importance(out_dir: Path) -> dict[str, Any]:
    """Compute, print and write the gain importance of the saved gradient-boosted trees."""
    audit = load_preregistration().leakage_audit
    saved = joblib.load(out_dir / "xgboost.joblib")
    n_trees = saved.get("n_trees")
    if not isinstance(n_trees, int):
        raise SystemExit("xgboost.joblib records no chosen number of trees")
    report_path = out_dir / "xgboost.json"
    winner = json.loads(report_path.read_text(encoding="utf-8"))["winner"]
    if winner.get("n_trees") != n_trees:
        raise SystemExit(f"{report_path} names {winner.get('n_trees')} trees, the model {n_trees}")
    columns = column_inputs(saved["encoder"])
    gains = column_gain(saved["model"], n_trees, len(columns))
    rows = gain_by_input(columns, gains)
    inspect = inspected_inputs(rows, audit)
    result = {
        "model": "xgboost",
        "winner": winner,
        "trees_read": n_trees,
        "importance": audit.importance,
        "columns": len(columns),
        "columns_with_gain": len(gains),
        "inspect_gain_share": audit.inspect_gain_share,
        "inputs": rows,
        "inspected": inspect,
        "top_ngrams": top_columns(columns, gains, NGRAM_INPUT, audit.ngram_top_individual),
        "top_columns": {
            r["input"]: top_columns(columns, gains, r["input"], 5)
            for r in rows
            if r["input"] in inspect and r["input"] != NGRAM_INPUT
        },
    }
    out = out_dir / "xgboost_importance.json"
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)

    print(
        f"trees read {n_trees} of {saved['model'].get_booster().num_boosted_rounds()}; "
        f"columns with gain {len(gains):,} of {len(columns):,}"
    )
    print(f"{'input':<22}{'share':>8}{'cumulative':>12}{'columns':>9}")
    for r in rows:
        mark = "*" if r["input"] in inspect else " "
        print(
            f"{mark}{r['input']:<21}{r['share']:>8.4f}{r['cumulative_share']:>12.4f}"
            f"{r['columns_used']:>9,}"
        )
    print(f"inspected: {', '.join(inspect)}")
    print(f"top n-grams: {', '.join(repr(t['column']) for t in result['top_ngrams'][:10])}")
    print(f"written {out}")
    return result


# Single-input separation and ablation ---------------------------------------------------


def input_columns(columns: list[tuple[str, str]], names: list[str] | tuple[str, ...]) -> np.ndarray:
    """Indices of the encoded columns that belong to any of the named inputs."""
    known = {c[0] for c in columns}
    if missing := sorted(set(names) - known):
        raise RuntimeError(f"inputs without encoded columns: {missing}")
    wanted = set(names)
    return np.array([j for j, c in enumerate(columns) if c[0] in wanted], dtype=np.int64)


def flagged_inputs(single: dict[str, float], bar: float) -> list[str]:
    """Inputs whose single-input PR-AUC is at or above the bar, in the given order."""
    return [name for name, value in single.items() if value >= bar]


def ablation_sets(flagged: list[str], partition: tuple[str, ...]) -> dict[str, list[str]]:
    """Each flagged input on its own, and the counter-built inputs together."""
    sets = {name: [name] for name in flagged}
    sets["+".join(partition)] = list(partition)
    return sets


def tree_settings(model: Any, n_trees: int, depth: int | None = None) -> dict[str, Any]:
    """The saved model's settings with the given number of trees (and depth)."""
    params = {k: v for k, v in model.get_params().items() if v is not None}
    params["n_estimators"] = n_trees
    params["n_jobs"] = XGB_N_JOBS
    if depth is not None:
        params["max_depth"] = depth
    return params


def stored_pr_auc(report_path: Path, subset: str = "all") -> float:
    """A model's stored validation PR-AUC for one subset."""
    results = json.loads(report_path.read_text(encoding="utf-8"))["results"]
    for e in results:
        if e["subset"] == subset:
            return float(e["pr_auc"]["model"]["value"])
    raise SystemExit(f"{report_path} has no {subset!r} subset")


def _metrics(s: np.ndarray, y: np.ndarray, domain: np.ndarray, history: np.ndarray, target: float):
    out = {}
    for name, mask in (
        ("all", slice(None)),
        ("with_history", history),
        ("without_history", ~history),
    ):
        r = rank_rows(s[mask], y[mask], s[mask], domain[mask])
        ap, recall, _, _ = row_metrics(r, np.ones(len(r.y)), target)
        out[name] = {"pr_auc": ap, "recall_at_precision": recall}
    return out


def _score_validation(
    con: Any,
    n_val: int,
    encoder: AuditEncoder,
    models: dict[str, tuple[Any, np.ndarray | None, int]],
    chunk_rows: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """One pass over validation: encode each chunk once, score every model on its columns."""
    scores = {name: np.empty(n_val) for name in models}
    y = np.empty(n_val)
    domain = np.empty(n_val, dtype=np.int64)
    history = np.empty(n_val, dtype=bool)
    pos = 0
    for chunk in validation_chunks(con, n_val, chunk_rows):
        x = encoder.transform(chunk)
        n = x.shape[0]
        for name, (model, cols, trees) in models.items():
            part = x if cols is None else x[:, cols]
            scores[name][pos : pos + n] = score(model, part, trees)
        y[pos : pos + n] = chunk["label_primary"]
        domain[pos : pos + n] = chunk["did"]
        history[pos : pos + n] = chunk["history_flag"]
        pos += n
    if pos != n_val:
        raise SystemExit("validation rows changed while scoring")
    for name, s in scores.items():
        if not np.isfinite(s).all():
            raise SystemExit(f"non-finite validation scores from {name}, stopped before any output")
    return scores, y, domain, history


def _fit(params: dict[str, Any], x: sparse.csr_matrix, y: np.ndarray) -> tuple[Any, float]:
    t = time.perf_counter()
    model = xgboost.XGBClassifier(**params).fit(x, y)
    return model, round(time.perf_counter() - t, 1)


def separation(
    p: Preregistration,
    features: Path,
    sample_path: Path,
    out_dir: Path,
    *,
    dry_run: bool = False,
    memory_limit: str = "14GB",
    chunk_rows: int = CHUNK_ROWS,
) -> dict[str, Any] | None:
    """Single-input separation and ablation of the saved gradient-boosted trees."""
    audit = p.leakage_audit
    t0 = time.perf_counter()
    imp_path = out_dir / "xgboost_importance.json"
    if not imp_path.is_file():
        raise SystemExit(f"{imp_path} not found: run the importance step first")
    inspected = json.loads(imp_path.read_text(encoding="utf-8"))["inspected"]
    saved = joblib.load(out_dir / "xgboost.joblib")
    encoder, winner, n_trees = saved["encoder"], saved["model"], saved["n_trees"]
    columns = column_inputs(encoder)
    bar = stored_pr_auc(out_dir / "logreg.json")
    stored_winner = stored_pr_auc(out_dir / "xgboost.json")
    single_cols = {name: input_columns(columns, [name]) for name in inspected}
    print(f"inspected inputs {len(inspected)}; bar (stored logistic regression) {bar:.4f}")
    for name, cols in single_cols.items():
        print(f"  {name:<22}{len(cols):>9,} columns")

    if not sample_path.is_file():
        raise SystemExit(f"{sample_path} must already hold the models' training sample")
    con = _connect(memory_limit)
    ids = draw_sample(con, features, p.require_train_requests(), p.seed)
    use_sample(con, ids, sample_path)  # stops if the file holds another sample
    train = read_sample_rows(con, features, sample_path, labels=not dry_run)
    x_train = encoder.transform(train)
    con.close()
    if x_train.shape[1] != len(columns):
        raise SystemExit("the training matrix does not match the saved encoder")

    if dry_run:
        del train
        con = _connect(memory_limit)
        n_val = stage_validation(con, features, labels=False)
        t = time.perf_counter()
        x = encoder.transform(next(validation_chunks(con, n_val, chunk_rows)))
        score(winner, x, n_trees)
        t_chunk = time.perf_counter() - t
        n_chunks = -(-n_val // chunk_rows)
        print(
            f"training rows {x_train.shape[0]:,}; validation {n_val:,} rows in {n_chunks} chunks, "
            f"about {t_chunk:.1f}s to encode and score one chunk with the saved model"
        )
        print(f"peak memory so far {_peak_gb():.1f} GB")
        print(f"dry run: no label read, no model fitted ({time.perf_counter() - t0:.1f}s)")
        return None

    y_train = np.asarray(train["label_primary"], dtype=float)
    del train
    weight = winner.get_params().get("scale_pos_weight")
    if weight is not None and not np.isclose(weight, _sample_pos_weight(y_train), rtol=1e-12):
        raise SystemExit("the training sample's class weight differs from the saved model's")

    # Pass 1: each inspected input alone, and the saved model as the reference.
    params = tree_settings(winner, audit.single_input_trees, audit.single_input_depth)
    fits: dict[str, tuple[Any, np.ndarray | None, int]] = {"winner": (winner, None, n_trees)}
    seconds = {}
    for name, cols in single_cols.items():
        model, seconds[name] = _fit(params, x_train[:, cols], y_train)
        fits[name] = (model, cols, audit.single_input_trees)
        print(f"fitted {name} alone: {seconds[name]}s; peak {_peak_gb():.1f} GB", flush=True)
    con = _connect(memory_limit)
    n_val = stage_validation(con, features, labels=True)
    scores, y, domain, history = _score_validation(con, n_val, encoder, fits, chunk_rows)
    result_winner = _metrics(scores["winner"], y, domain, history, p.precision_target)
    got = result_winner["all"]["pr_auc"]
    if not np.isclose(got, stored_winner, rtol=1e-9, atol=0.0):
        raise SystemExit(f"the saved model does not reproduce its report: {got} vs {stored_winner}")
    print(f"saved model reproduces its validation PR-AUC {stored_winner:.4f}")
    single = {
        name: _metrics(scores[name], y, domain, history, p.precision_target) for name in single_cols
    }
    flagged = flagged_inputs({n: m["all"]["pr_auc"] for n, m in single.items()}, bar)

    # Pass 2: the chosen model's settings without each ablation set.
    full = tree_settings(winner, n_trees)
    ablate = ablation_sets(flagged, audit.partition_check_inputs)
    fits2 = {}
    for name, removed in ablate.items():
        keep = np.setdiff1d(np.arange(len(columns)), input_columns(columns, removed))
        model, seconds[f"without {name}"] = _fit(full, x_train[:, keep], y_train)
        fits2[name] = (model, keep, n_trees)
        print(f"fitted without {name}: {seconds[f'without {name}']}s", flush=True)
    del x_train
    scores2, *_ = _score_validation(con, n_val, encoder, fits2, chunk_rows)
    ablation = {
        name: _metrics(scores2[name], y, domain, history, p.precision_target) for name in ablate
    }

    result = {
        "model": "xgboost",
        "bar_logistic_regression_pr_auc": bar,
        "winner": result_winner,
        "single_input": single,
        "flagged": flagged,
        "single_input_settings": {
            "max_depth": params["max_depth"],
            "n_estimators": params["n_estimators"],
        },
        "ablation": {
            name: {
                "removed": ablate[name],
                "columns_kept": len(fits2[name][1]),
                **m,
                "pr_auc_change": m["all"]["pr_auc"] - result_winner["all"]["pr_auc"],
            }
            for name, m in ablation.items()
        },
        "fit_seconds": seconds,
        "validation_rows": n_val,
        "selection": "validation only; the test set is not read",
        "peak_gb": round(_peak_gb(), 2),
    }
    out = out_dir / "xgboost_leakage.json"
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)

    def line(name: str, m: dict[str, Any]) -> str:
        return (
            f"{name:<46}{m['all']['pr_auc']:>8.4f}{m['with_history']['pr_auc']:>9.4f}"
            f"{m['without_history']['pr_auc']:>9.4f}{m['all']['recall_at_precision']:>9.4f}"
        )

    print(f"{'validation PR-AUC':<46}{'all':>8}{'history':>9}{'none':>9}{'rec@p':>9}")
    print(line("saved model", result_winner))
    for name, m in single.items():
        print(line(("* " if name in flagged else "  ") + f"{name} alone", m))
    for name, m in ablation.items():
        print(
            line(f"  without {name}", m) + f"  ({result['ablation'][name]['pr_auc_change']:+.4f})"
        )
    print(f"flagged (alone >= {bar:.4f}): {', '.join(flagged) or 'none'}")
    print(f"written {out} ({time.perf_counter() - t0:.0f}s, peak {_peak_gb():.1f} GB)")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Leakage audit of the saved audit trees.")
    parser.add_argument("step", choices=["importance", "separation"])
    parser.add_argument("--dry-run", action="store_true", help="sizes and timing, read no label")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--memory-limit", default="14GB")
    args = parser.parse_args(argv)
    if args.step == "importance":
        importance(args.out_dir)
    else:
        separation(
            load_preregistration(),
            args.features,
            args.sample,
            args.out_dir,
            dry_run=args.dry_run,
            memory_limit=args.memory_limit,
        )


if __name__ == "__main__":
    main()
