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
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import joblib

from piracylens.audit.models import (
    DEFAULT_OUT_DIR,
    FLAG_COLUMNS,
    NUMERIC_COLUMNS,
    ONE_HOT_COLUMNS,
    TOP_K_COLUMNS,
    AuditEncoder,
)
from piracylens.audit.preregistration import LeakageAuditDesign, load_preregistration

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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Leakage audit of the saved audit trees.")
    parser.add_argument("step", choices=["importance"])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)
    importance(args.out_dir)


if __name__ == "__main__":
    main()
