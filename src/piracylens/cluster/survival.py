"""How long sites keep being reported (Kaplan-Meier), and what their first weeks say (Cox).

Everything is read from the lifetime table; no other file is opened.

The curves show the share of sites still being reported after a number of days, for all sites
and by the year of the first report. Both silences of the design are computed. The last day of
a curve is the last one reached by a site of its group.

The Cox model takes the sites still being reported after the first 28 days and uses facts of
those days only. A hazard ratio above 1 means that sites with more of a fact stop being
reported sooner. It is fitted on earlier arrivals and tested on later ones with the concordance
index: of two sites whose order is known, how often did the one with the higher risk stop
first? A half is chance. Two things are added as description: the same index for the number of
requests alone, and the hazard ratios before and after day 180, because the model assumes that
they do not change with time.

Writes survival.json and survival.png to data/interim/cluster/.

Usage (from the repo root; needs the lifetime table):
    python -m piracylens.cluster.survival
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np

from piracylens.cluster.preregistration import (
    COVARIATES,
    DEFAULT_PATH,
    Bootstrap,
    Days,
    Preregistration,
    load_preregistration,
)
from piracylens.cluster.tables import TablesError, sha256

DEFAULT_FOLDER = Path("data/interim/cluster")
MARKS = (1, 7, 28, 90, 180, 365, 730, 1095)
SPLIT_DAY = 180
ALONE = "log_requests_any_owner"
# One hue from light to dark, because arrival years are ordered.
_BLUES = ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281")
_INK, _SECOND, _GRID = "#191919", "#666666", "#e3e3e3"


@dataclass(frozen=True)
class Curve:
    """Share still reported after each day on which at least one site was gone or censored."""

    day: np.ndarray
    share: np.ndarray
    low: np.ndarray
    high: np.ndarray

    def at(self, day: int) -> list[float] | None:
        """Share and interval after a day; nothing beyond the last day of the group."""
        if day > self.day[-1]:
            return None
        i = np.searchsorted(self.day, day, side="right") - 1
        if i < 0:
            return [1.0, 1.0, 1.0]
        return [float(self.share[i]), float(self.low[i]), float(self.high[i])]

    def median(self) -> int | None:
        """First day after which at most half of the sites are still reported."""
        below = np.flatnonzero(self.share <= 0.5)
        return int(self.day[below[0]]) if len(below) else None


def kaplan_meier(days: np.ndarray, gone: np.ndarray, confidence: float) -> Curve:
    """Kaplan-Meier curve with log-log intervals from Greenwood's variance."""
    day, index = np.unique(days, return_inverse=True)
    ends = np.bincount(index, gone.astype(float))
    leaves = np.bincount(index)
    at_risk = len(days) - np.concatenate([[0], np.cumsum(leaves)[:-1]])
    share = np.cumprod(1 - ends / at_risk)
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = np.cumsum(ends / (at_risk * (at_risk - ends)))
        spread = _normal_quantile(confidence) * np.sqrt(variance) / np.abs(np.log(share))
        low, high = share ** np.exp(spread), share ** np.exp(-spread)
    # Without any end so far, or with nobody left, there is no spread to estimate.
    flat = (share == 1) | (share == 0)
    return Curve(day, share, np.where(flat, share, low), np.where(flat, share, high))


def _normal_quantile(confidence: float) -> float:
    from scipy.stats import norm

    return float(norm.ppf(1 - (1 - confidence) / 2))


# ------------------------------------------------------------------ Cox


@dataclass(frozen=True)
class Sites:
    """Columns of the lifetime table for the sites that enter the Cox model."""

    first_day: np.ndarray
    # Days after the landmark, and whether the site was gone at the end of them.
    time: np.ndarray
    gone: np.ndarray
    facts: dict[str, np.ndarray]
    ending: np.ndarray

    def __len__(self) -> int:
        return len(self.time)


def facts_of(columns: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The numeric facts of the design; counts as powers of two, so one step is a doubling."""
    names = [str(name) for name in columns["name"]]
    in_scope = np.asarray(columns["requests_in_scope"], dtype=float)
    ru = np.asarray(columns["requests_ru"], dtype=float)
    return {
        "log_requests_any_owner": np.log2(np.asarray(columns["requests_any_owner"], dtype=float)),
        "active_weeks": np.asarray(columns["active_weeks"], dtype=float),
        "log_in_scope_requests": np.log2(1 + in_scope),
        "ru_market_share": np.divide(ru, in_scope, out=np.zeros_like(ru), where=in_scope > 0),
        "name_length": np.array([len(name) for name in names], dtype=float),
        "digit_share": np.array([len(re.findall("[0-9]", n)) / len(n) for n in names]),
        "has_hyphen": np.array(["-" in name for name in names], dtype=float),
        "on_platform": np.asarray(columns["on_platform"], dtype=float),
    }


def common_endings(endings: Sequence[str], count: int) -> tuple[str, ...]:
    """The most common endings; ties in alphabetical order."""
    ranked = sorted(Counter(str(e) for e in endings).items(), key=lambda item: (-item[1], item[0]))
    return tuple(ending for ending, _ in ranked[:count])


def design_matrix(sites: Sites, endings: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """One column per fact and per common ending; all other endings are the reference."""
    columns, labels = [], []
    for name in COVARIATES:
        if name == "ending":
            columns += [(sites.ending == ending).astype(float) for ending in endings]
            labels += [f"ending .{ending}" for ending in endings]
        else:
            columns.append(sites.facts[name])
            labels.append(name)
    return np.stack(columns, axis=1), labels


def fit_cox(time_: np.ndarray, gone: np.ndarray, x: np.ndarray, confidence: float) -> np.ndarray:
    """Rows of (coefficient, low, high) of an unpenalized Cox model with Efron's ties."""
    from statsmodels.duration.hazard_regression import PHReg

    centre, scale = x.mean(axis=0), x.std(axis=0)
    if (scale == 0).any():
        raise TablesError("a fact has the same value for every site, so it cannot be fitted")
    x = (x - centre) / scale
    # Facts that repeat each other have no effects of their own, whatever the fit returns.
    if np.linalg.eigvalsh(x.T @ x / len(x))[0] < 1e-6:
        raise TablesError("some facts repeat each other, so their effects cannot be separated")
    result = PHReg(time_, x, status=gone.astype(int), ties="efron").fit(disp=0)
    if not np.isfinite(result.bse).all():
        raise TablesError("the Cox model could not be fitted")
    spread = _normal_quantile(confidence) * result.bse
    rows = np.stack([result.params, result.params - spread, result.params + spread], axis=1)
    return rows / scale[:, None]


def concordance(
    time_: np.ndarray, gone: np.ndarray, risk: np.ndarray, weight: np.ndarray | None = None
) -> float:
    """Harrell's index. The order of two sites is known if one was gone while the other was
    still active, or was censored on that very day. Equal risks count as half."""
    weight = np.ones(len(time_)) if weight is None else np.asarray(weight, dtype=float)
    _, rank = np.unique(risk, return_inverse=True)
    ranks = int(rank.max()) + 1
    # Latest day first. On one day, censored sites are still active when others are gone.
    order = np.lexsort((gone, -time_))
    t, g, r, w = time_[order], gone[order].astype(bool), rank[order], weight[order]
    edges = np.flatnonzero(np.diff(t)) + 1
    active = np.zeros(ranks)
    right = known = 0.0
    for start, end in zip([0, *edges], [*edges, len(t)], strict=True):
        censored = start + np.flatnonzero(~g[start:end])
        ended = start + np.flatnonzero(g[start:end])
        active += np.bincount(r[censored], w[censored], ranks)
        if len(ended):
            below = np.cumsum(active)
            tied = active[r[ended]]
            right += np.dot(w[ended], below[r[ended]] - tied / 2)
            known += w[ended].sum() * below[-1]
            active += np.bincount(r[ended], w[ended], ranks)
    if known == 0:
        raise TablesError("no two sites have a known order")
    return float(right / known)


def concordance_interval(
    time_: np.ndarray,
    gone: np.ndarray,
    risk: np.ndarray,
    bootstrap: Bootstrap,
    confidence: float,
    workers: int = 6,
) -> list[float]:
    """The index with its interval from resampled sites; the workers do not change it."""
    n = len(time_)

    def one(seed: np.random.SeedSequence) -> float:
        drawn = np.random.default_rng(seed).integers(0, n, n)
        return concordance(time_, gone, risk, np.bincount(drawn, minlength=n))

    seeds = np.random.SeedSequence(bootstrap.seed).spawn(bootstrap.resamples)
    with ThreadPoolExecutor(workers) as pool:
        values = list(pool.map(one, seeds))
    tail = 100 * (1 - confidence) / 2
    low, high = np.percentile(values, [tail, 100 - tail])
    return [concordance(time_, gone, risk), float(low), float(high)]


def _ratios(rows: np.ndarray, labels: list[str]) -> dict[str, list[float]]:
    return {label: [float(v) for v in np.exp(row)] for label, row in zip(labels, rows, strict=True)}


def run_cox(design: Preregistration, train: Sites, test: Sites) -> dict:
    """Fit on the earlier arrivals, test on the later ones."""
    endings = common_endings(train.ending, design.cox.common_endings)
    x, labels = design_matrix(train, endings)
    rows = fit_cox(train.time, train.gone, x, design.confidence)
    x_test, _ = design_matrix(test, endings)
    b, level = design.cox.bootstrap, design.confidence

    alone = train.facts[ALONE][:, None]
    slope = fit_cox(train.time, train.gone, alone, level)[0, 0]
    split = SPLIT_DAY - design.cox.landmark_days
    early = fit_cox(np.minimum(train.time, split), train.gone & (train.time <= split), x, level)
    late = train.time > split
    return {
        "train": {"sites": len(train), "gone": int(train.gone.sum())},
        "test": {"sites": len(test), "gone": int(test.gone.sum())},
        "hazard_ratios": _ratios(rows, labels),
        "concordance_train": concordance(train.time, train.gone, x @ rows[:, 0]),
        "concordance_test": concordance_interval(
            test.time, test.gone, x_test @ rows[:, 0], b, level
        ),
        "requests_alone_test": concordance_interval(
            test.time, test.gone, slope * test.facts[ALONE], b, level
        ),
        "split_day": SPLIT_DAY,
        "hazard_ratios_early": _ratios(early, labels),
        "hazard_ratios_late": _ratios(
            fit_cox(train.time[late], train.gone[late], x[late], level), labels
        ),
    }


# ------------------------------------------------------------------ table, figure, command


def load_lifetimes(design_path: Path, folder: Path) -> dict[str, np.ndarray]:
    """The lifetime table as columns, after checking it against its record."""
    path = folder / "lifetimes.json"
    if not path.is_file():
        raise TablesError(f"{path} not found: build the lifetime table first")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["design_sha256"] != sha256(design_path):
        raise TablesError("the lifetime table was built under another design file")
    table = folder / "lifetimes.parquet"
    if not table.is_file() or sha256(table) != record["files"][table.name]:
        raise TablesError(f"{table} is missing or differs from its record")
    return duckdb.execute(
        "SELECT name, ending, on_platform, first_day, coalesce(days, 0) AS days, "
        "coalesce(gone, false) AS gone, days_short, gone_short, requests_any_owner, "
        f"active_weeks, requests_in_scope, requests_ru FROM read_parquet('{table}') ORDER BY site"
    ).fetchnumpy()


def cox_sites(columns: dict[str, np.ndarray], arrivals: Days, landmark: int) -> Sites:
    """Sites of these arrivals that were still being reported after the landmark."""
    first = columns["first_day"].astype("datetime64[D]")
    chosen = (
        (columns["days"] > landmark)
        & (first >= np.datetime64(arrivals.start))
        & (first <= np.datetime64(arrivals.end))
    )
    part = {name: np.asarray(values)[chosen] for name, values in columns.items()}
    return Sites(
        first_day=first[chosen],
        time=part["days"].astype(np.int64) - landmark,
        gone=part["gone"].astype(bool),
        facts=facts_of(part),
        ending=part["ending"].astype(str),
    )


def curves(columns: dict[str, np.ndarray], suffix: str, confidence: float) -> dict[str, Curve]:
    """The curve of all sites and one per arrival year."""
    days, gone = np.asarray(columns[f"days{suffix}"]), np.asarray(columns[f"gone{suffix}"])
    years = columns["first_day"].astype("datetime64[Y]").astype(int) + 1970
    used = days > 0
    out = {"all": kaplan_meier(days[used], gone[used].astype(bool), confidence)}
    for year in np.unique(years[used]):
        part = used & (years == year)
        out[str(year)] = kaplan_meier(days[part], gone[part].astype(bool), confidence)
    return out


def _summary(found: dict[str, Curve]) -> dict:
    return {
        name: {
            "median_days": curve.median(),
            "last_day": int(curve.day[-1]),
            "share_after": {str(day): curve.at(day) for day in MARKS},
        }
        for name, curve in found.items()
    }


def draw(found: dict[str, Curve], path: Path) -> None:
    """All sites on the left, arrival years on the right."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, layout="constrained")
    years = [name for name in found if name != "all"]
    # The latest years are the darkest; more than five years would need more steps.
    colors = dict(zip(years, _BLUES[-len(years) :], strict=True))
    for axis, names in ((axes[0], ["all"]), (axes[1], years)):
        for name in names:
            curve = found[name]
            x = np.concatenate([[0], curve.day])
            y = np.concatenate([[1], curve.share])
            axis.step(
                x,
                100 * y,
                where="post",
                linewidth=2,
                label=name,
                color=colors.get(name, _BLUES[2]),
            )
        axis.set_xlabel("Days since the first report", color=_SECOND)
        axis.set_xlim(left=0)
        axis.set_ylim(0, 100)
        axis.grid(axis="y", color=_GRID, linewidth=1)
        axis.set_axisbelow(True)
        axis.tick_params(colors=_SECOND, length=0)
        for side, spine in axis.spines.items():
            spine.set_visible(side == "bottom")
            spine.set_color(_GRID)
    axes[0].set_ylabel("Sites still being reported (%)", color=_SECOND)
    axes[0].set_title("All sites", loc="left", color=_INK)
    axes[1].set_title("By year of the first report", loc="left", color=_INK)
    axes[1].legend(frameon=False, labelcolor=_SECOND)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def build(
    design: Preregistration, design_path: Path = DEFAULT_PATH, folder: Path = DEFAULT_FOLDER
) -> dict:
    """Compute, save and print the curves and the Cox model."""
    t0 = time.perf_counter()
    columns = load_lifetimes(design_path, folder)
    main, short = (curves(columns, suffix, design.confidence) for suffix in ("", "_short"))
    draw(main, folder / "survival.png")
    _print_curves(main, short, design)
    train, test = (
        cox_sites(columns, arrivals, design.cox.landmark_days)
        for arrivals in (design.cox.train_arrivals, design.cox.test_arrivals)
    )
    result = {
        "design_sha256": sha256(design_path),
        "lifetimes_sha256": sha256(folder / "lifetimes.parquet"),
        "curves": _summary(main),
        "curves_short_silence": _summary(short),
        "cox": run_cox(design, train, test),
    }
    text = json.dumps(result, indent=2) + "\n"
    (folder / "survival.json").write_text(text, encoding="utf-8")
    _print_cox(result["cox"])
    print(f"written to {folder} ({time.perf_counter() - t0:.0f}s)")
    return result


def _print_curves(main: dict[str, Curve], short: dict[str, Curve], design: Preregistration) -> None:
    for found, silence in ((main, design.silence), (short, design.sensitivity_silence)):
        print(f"share still reported after N days (gone = silent for {silence.days} days)")
        print("arrivals | median days | " + " | ".join(str(day) for day in MARKS))
        for name, curve in found.items():
            cells = [curve.at(day) for day in MARKS]
            print(
                f"{name} | {curve.median() or '-'} | "
                + " | ".join(f"{100 * c[0]:.1f}%" if c else "-" for c in cells)
            )


def _print_cox(c: dict) -> None:
    print(
        f"Cox: {c['train']['sites']:,} sites to fit ({c['train']['gone']:,} gone), "
        f"{c['test']['sites']:,} to test ({c['test']['gone']:,} gone)"
    )
    print(f"fact | hazard ratio [interval] | up to day {c['split_day']} | later")
    for label, (ratio, low, high) in c["hazard_ratios"].items():
        early, late = c["hazard_ratios_early"][label][0], c["hazard_ratios_late"][label][0]
        print(f"{label} | {ratio:.3f} [{low:.3f}, {high:.3f}] | {early:.3f} | {late:.3f}")
    print(f"concordance on the fitted sites {c['concordance_train']:.3f}")
    for key, label in (
        ("concordance_test", "test"),
        ("requests_alone_test", "test, requests alone"),
    ):
        point, low, high = c[key]
        print(f"concordance, {label}: {point:.3f} [{low:.3f}, {high:.3f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lifetime curves and Cox model of the sites.")
    parser.add_argument("--design", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    args = parser.parse_args()
    try:
        build(load_preregistration(args.design), args.design, args.folder)
    except TablesError as exc:
        raise SystemExit(f"STOP: {exc}") from exc


if __name__ == "__main__":
    main()
