"""SHAP explanation of the chosen gradient-boosted trees for the takedown audit.

The settings are fixed in the design file before any value is computed. SHAP values come from
the library's exact tree algorithm over the trees the chosen model is scored with, in margin
(log-odds) units, so each row's values plus the base value add up to its score; this is checked
on every batch. Every encoded column gets a value, so rows are processed in batches and summed
per input at once: the value of an input is the sum over its encoded columns, which keeps the
additivity. A uniform random sample of validation rows is explained; the test set is not read.
The values describe what the model learned, not why a request was decided as it was, and they
change no model, threshold or input.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import xgboost
from scipy import sparse

from piracylens.audit.leakage import NGRAM_INPUT, column_inputs
from piracylens.audit.models import (
    DEFAULT_FEATURES,
    DEFAULT_OUT_DIR,
    AuditEncoder,
    _connect,
    _peak_gb,
    score,
    stage_validation,
)
from piracylens.audit.preregistration import Preregistration, load_preregistration

# The saved models were written while the model module ran as a script, so their files name the
# encoder class as an attribute of the running script; this module must therefore expose it.
__all__ = ["AuditEncoder", "explain_rows", "input_matrix", "run", "shap_values"]

IDENTITY_INPUTS = ("owner_group", "reporter_group", "reporter_brand")
# Largest allowed gap between a row's score and its SHAP values plus base value (log-odds).
ADDITIVITY_TOLERANCE = 1e-3


def input_matrix(columns: list[tuple[str, str]]) -> tuple[list[str], sparse.csr_matrix]:
    """Input names in first-seen order and a column-by-input 0/1 matrix that sums columns."""
    names: list[str] = []
    index: dict[str, int] = {}
    for name, _ in columns:
        if name not in index:
            index[name] = len(names)
            names.append(name)
    rows = np.arange(len(columns))
    cols = np.array([index[c[0]] for c in columns])
    m = sparse.csr_matrix((np.ones(len(columns)), (rows, cols)), shape=(len(columns), len(names)))
    return names, m


def shap_values(model: Any, x: sparse.csr_matrix, n_trees: int) -> np.ndarray:
    """Exact tree SHAP per encoded column; the last column is the base value."""
    contribs = model.get_booster().predict(
        xgboost.DMatrix(x), pred_contribs=True, iteration_range=(0, n_trees)
    )
    margin = score(model, x, n_trees)
    gap = np.abs(contribs.sum(axis=1) - margin).max(initial=0.0)
    if gap > ADDITIVITY_TOLERANCE:
        raise RuntimeError(f"SHAP values do not add up to the score (largest gap {gap:.2e})")
    return contribs


def explain_rows(
    model: Any, x: sparse.csr_matrix, n_trees: int, columns: list[tuple[str, str]]
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Per-row SHAP summed per input: (input names, rows x inputs, base value per row)."""
    names, m = input_matrix(columns)
    contribs = shap_values(model, x, n_trees)
    per_input = np.asarray(m.T @ contribs[:, :-1].T).T
    return names, per_input, contribs[:, -1]


def draw_rows(n_val: int, n: int, seed: int) -> np.ndarray:
    """Sorted row numbers of n validation rows, uniform without replacement."""
    if n > n_val:
        raise SystemExit(f"the design asks for {n:,} rows, validation has {n_val:,}")
    return np.sort(np.random.default_rng(seed).choice(n_val, size=n, replace=False))


def run(
    p: Preregistration,
    features: Path,
    out_dir: Path,
    *,
    dry_run: bool = False,
    memory_limit: str = "14GB",
) -> dict[str, Any] | None:
    ex = p.explanation
    t0 = time.perf_counter()
    saved = joblib.load(out_dir / "xgboost.joblib")
    encoder, model, n_trees = saved["encoder"], saved["model"], saved["n_trees"]
    if not isinstance(n_trees, int):
        raise SystemExit("xgboost.joblib records no chosen number of trees")
    columns = column_inputs(encoder)
    names, m = input_matrix(columns)
    con = _connect(memory_limit)
    n_val = stage_validation(con, features, labels=False)
    rows = draw_rows(n_val, ex.validation_rows, p.seed)
    con.execute("CREATE TEMP TABLE picked AS SELECT unnest(?::BIGINT[]) AS rn", [rows.tolist()])
    data = con.execute(
        "SELECT v.* FROM val AS v SEMI JOIN picked USING (rn) ORDER BY rn"
    ).fetchnumpy()
    con.close()
    if len(data["rn"]) != len(rows):
        raise SystemExit("the drawn validation rows changed while reading")
    history = np.asarray(data["has_domain_history"], dtype=bool)

    n_cols = len(columns)
    abs_input = {k: np.zeros(len(names)) for k in ("all", "with_history", "without_history")}
    signed_input = np.zeros(len(names))
    abs_column = np.zeros(n_cols)
    signed_column = np.zeros(n_cols)
    base = 0.0
    batches = range(0, len(rows), ex.batch_rows)
    if dry_run:
        batches = batches[:2]
    t1 = time.perf_counter()
    done = 0
    for start in batches:
        part = {k: v[start : start + ex.batch_rows] for k, v in data.items()}
        x = encoder.transform(part)
        contribs = shap_values(model, x, n_trees)
        cols = contribs[:, :-1]
        per_input = np.asarray(m.T @ cols.T).T
        h = history[start : start + ex.batch_rows]
        abs_input["all"] += np.abs(per_input).sum(axis=0)
        abs_input["with_history"] += np.abs(per_input[h]).sum(axis=0)
        abs_input["without_history"] += np.abs(per_input[~h]).sum(axis=0)
        signed_input += per_input.sum(axis=0)
        abs_column += np.abs(cols).sum(axis=0)
        signed_column += cols.sum(axis=0)
        base += float(contribs[:, -1].sum())
        done += x.shape[0]
    t_batches = time.perf_counter() - t1

    if dry_run:
        per_batch = t_batches / max(len(batches), 1)
        n_batches = -(-len(rows) // ex.batch_rows)
        print(
            f"validation {n_val:,} rows; {len(rows):,} drawn; {n_cols:,} encoded columns, "
            f"{len(names)} inputs"
        )
        print(
            f"{len(batches)} batches of {ex.batch_rows} rows in {t_batches:.1f}s, additivity "
            f"checked; about {per_batch * n_batches / 60:.1f} min for all {n_batches} batches"
        )
        print(f"peak memory so far {_peak_gb():.1f} GB")
        print(f"dry run: no label read, nothing written ({time.perf_counter() - t0:.1f}s)")
        return None

    counts = {
        "all": done,
        "with_history": int(history.sum()),
        "without_history": int((~history).sum()),
    }
    inputs = []
    for j, name in enumerate(names):
        inputs.append(
            {
                "input": name,
                "mean_abs": abs_input["all"][j] / counts["all"],
                "mean_abs_with_history": abs_input["with_history"][j]
                / max(counts["with_history"], 1),
                "mean_abs_without_history": abs_input["without_history"][j]
                / max(counts["without_history"], 1),
                "mean_signed": signed_input[j] / counts["all"],
            }
        )
    inputs.sort(key=lambda r: (-r["mean_abs"], r["input"]))

    def top(name: str, k: int) -> list[dict[str, Any]]:
        own = [j for j, c in enumerate(columns) if c[0] == name]
        own.sort(key=lambda j: (-abs_column[j], j))
        return [
            {
                "column": columns[j][1],
                "mean_abs": abs_column[j] / done,
                "mean_signed": signed_column[j] / done,
            }
            for j in own[:k]
        ]

    result = {
        "model": "xgboost",
        "trees_read": n_trees,
        "method": ex.method,
        "rows": done,
        "rows_by_history": {k: counts[k] for k in ("with_history", "without_history")},
        "base_value": base / done,
        "units": "log-odds (margin)",
        "inputs": inputs,
        "top_columns": {name: top(name, ex.top_columns) for name in IDENTITY_INPUTS},
        "top_ngrams": top(NGRAM_INPUT, ex.top_ngrams),
        "seconds": round(time.perf_counter() - t0, 1),
        "peak_gb": round(_peak_gb(), 2),
    }
    out = out_dir / "xgboost_shap.json"
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)

    print(
        f"rows explained {done:,} ({counts['with_history']:,} with history); base {base / done:.4f}"
    )
    print(f"{'mean |SHAP| (log-odds)':<24}{'all':>8}{'history':>9}{'none':>9}{'signed':>9}")
    for r in inputs:
        print(
            f"{r['input']:<24}{r['mean_abs']:>8.4f}{r['mean_abs_with_history']:>9.4f}"
            f"{r['mean_abs_without_history']:>9.4f}{r['mean_signed']:>+9.4f}"
        )
    for name, cols in result["top_columns"].items():
        print(f"{name}: " + ", ".join(f"{c['column']} {c['mean_signed']:+.3f}" for c in cols[:5]))
    print("n-grams: " + ", ".join(repr(c["column"]) for c in result["top_ngrams"][:10]))
    print(f"written {out} ({result['seconds']:.0f}s, peak {result['peak_gb']:.1f} GB)")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SHAP explanation of the chosen audit trees.")
    parser.add_argument("--dry-run", action="store_true", help="time two batches, write nothing")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--memory-limit", default="14GB")
    args = parser.parse_args(argv)
    run(
        load_preregistration(),
        args.features,
        args.out_dir,
        dry_run=args.dry_run,
        memory_limit=args.memory_limit,
    )


if __name__ == "__main__":
    main()
