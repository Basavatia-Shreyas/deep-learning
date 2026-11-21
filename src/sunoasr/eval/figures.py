"""The figures. Six of them, each answering one question.

    fig1_error_rates     Which arm wins, and on which category?
    fig2_lambda_sweep    What does lambda trade away?
    fig3_catalog_size    Does the method survive a realistic catalog size?
    fig4_staleness       Does it survive a realistic (imperfect) record?
    fig5_attention       Is it attending to the right entry, or just averaging?
    fig6_training        Did Stage 2 train, and did the sentinel behave?

Every function takes plain dicts/lists so you can call it from a notebook with
hand-typed numbers while the real runs are still going.

Two rules enforced here, both from the chart-design checklist:
  * ONE axis per chart. No dual-axis plots. Where two measures have different
    scales (ASR loss and bias loss) they get stacked panels sharing x, not two
    y-scales -- a dual axis lets you place the crossover anywhere you like,
    which makes the chart an argument rather than evidence.
  * Every bar carries its value as text, because two of the four series colors
    sit below 3:1 contrast on white and because the figure has to survive a
    greyscale printout.

Usage
    python -m sunoasr.eval.figures --results results/table.json --out figures/
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

from .style import (SEQUENTIAL, SERIES, TEXT_MUTED, TEXT_SECONDARY, apply_style,
                    color_for, grid_y_only, label_bars, label_for, save,
                    sequential_cmap)

CATEGORY_ORDER = ["medication_er", "dosage_er", "negation_er",
                  "laterality_er", "temporal_er", "wer"]
CATEGORY_LABELS = {
    "medication_er": "Medication", "dosage_er": "Dosage",
    "negation_er": "Negation", "laterality_er": "Laterality",
    "temporal_er": "Temporal", "wer": "WER (overall)",
    "over_correction_rate": "Over-correction",
}


def _pct(x) -> float:
    return float("nan") if x is None or (isinstance(x, float) and math.isnan(x)) \
        else 100.0 * float(x)


# --------------------------------------------------------------------------

def fig1_error_rates(reports: Mapping[str, Mapping[str, float]],
                     cis: Mapping[str, Mapping[str, tuple]] | None = None,
                     *, out: Path = Path("figures/fig1_error_rates"),
                     categories: Sequence[str] = tuple(CATEGORY_ORDER)):
    """Grouped bars: one group per error category, one bar per arm.

    Bars, not lines: the job is comparing magnitudes across unordered
    categories. Error bars are the clustered bootstrap CI -- if they overlap,
    say so in the caption instead of claiming the difference.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    apply_style()

    arms = list(reports)
    if len(arms) > 4:
        raise ValueError(
            f"{len(arms)} arms: the palette has four slots and a fifth hue "
            "would not pass the separation gate. Use small multiples or move "
            "the extra arms to the table.")

    x = np.arange(len(categories))
    width = min(0.8 / max(len(arms), 1), 0.26)
    fig, ax = plt.subplots(figsize=(7.0, 3.2))

    rows = [["category"] + [label_for(a) for a in arms]]
    for i, arm in enumerate(arms):
        vals = [_pct(reports[arm].get(c)) for c in categories]
        err = None
        if cis and arm in cis:
            lo = [_pct(cis[arm].get(c, (None, None, None))[1]) for c in categories]
            hi = [_pct(cis[arm].get(c, (None, None, None))[2]) for c in categories]
            err = np.array([
                [max(0.0, v - l) if not math.isnan(l) else 0.0 for v, l in zip(vals, lo)],
                [max(0.0, h - v) if not math.isnan(h) else 0.0 for v, h in zip(vals, hi)],
            ])
        # 2px surface gap between adjacent bars: width*0.92 with the offset.
        bars = ax.bar(x + (i - (len(arms) - 1) / 2) * width, vals,
                      width * 0.92, label=label_for(arm),
                      color=color_for(arm, i), edgecolor="none", zorder=3)
        if err is not None:
            ax.errorbar(x + (i - (len(arms) - 1) / 2) * width, vals, yerr=err,
                        fmt="none", ecolor=TEXT_MUTED, elinewidth=1.0,
                        capsize=2.5, zorder=4)
        tops = [v + e for v, e in zip(vals, err[1])] if err is not None else None
        label_bars(ax, bars, vals, tops=tops)

    for j, c in enumerate(categories):
        rows.append([CATEGORY_LABELS.get(c, c)]
                    + [f"{_pct(reports[a].get(c)):.2f}" for a in arms])

    ax.set_xticks(x)
    ax.set_xticklabels([CATEGORY_LABELS.get(c, c) for c in categories])
    ax.set_ylabel("Error rate (%)")
    ax.set_title("Error rate by clinical category (lower is better)")
    ax.margins(y=0.14)                       # headroom for the value labels
    grid_y_only(ax)
    # Legend BELOW the plot: anchored above the axes it collides with the
    # left-aligned title, and a legend that overlaps the title is a defect
    # whatever the numbers say.
    ax.legend(ncol=len(arms), loc="upper center", bbox_to_anchor=(0.5, -0.16))
    save(fig, out, also_csv=rows)
    plt.close(fig)


def fig2_lambda_sweep(lams: Sequence[float], medication_er: Sequence[float],
                      over_correction: Sequence[float], wer: Sequence[float] | None = None,
                      *, out: Path = Path("figures/fig2_lambda_sweep")):
    """The trade-off figure, and the most important one in the paper.

    All three series are percentages, so they share one axis honestly. The
    point of the chart is the crossing: medication error falls with lambda while
    over-correction rises, and the useful operating range is wherever both are
    acceptable -- not wherever the medication error is lowest.
    """
    import matplotlib.pyplot as plt
    apply_style()

    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    series = [("Medication error", [_pct(v) for v in medication_er], SERIES[0], "o"),
              ("Over-correction", [_pct(v) for v in over_correction], SERIES[1], "s")]
    if wer is not None:
        series.append(("WER", [_pct(v) for v in wer], SERIES[2], "^"))

    for name, vals, color, marker in series:
        ax.plot(lams, vals, marker=marker, color=color, label=name,
                markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        # Direct-label the endpoint only. A number on every point is noise.
        ax.annotate(f"{vals[-1]:.1f}", xy=(lams[-1], vals[-1]),
                    xytext=(4, 0), textcoords="offset points",
                    color=TEXT_SECONDARY, fontsize=7.5, va="center")

    ax.set_xscale("log")
    ax.set_xticks(list(lams))
    ax.set_xticklabels([str(l) for l in lams])
    ax.set_xlabel(r"$\lambda$ (bias loss weight)")
    ax.set_ylabel("Rate (%)")
    ax.set_title("What $\\lambda$ trades away")
    ax.legend(loc="best")
    rows = [["lambda", "medication_er", "over_correction_rate"]
            + (["wer"] if wer is not None else [])]
    for i, l in enumerate(lams):
        r = [l, f"{_pct(medication_er[i]):.3f}", f"{_pct(over_correction[i]):.3f}"]
        if wer is not None:
            r.append(f"{_pct(wer[i]):.3f}")
        rows.append(r)
    save(fig, out, also_csv=rows)
    plt.close(fig)


def fig3_catalog_size(sizes: Sequence[int],
                      by_arm: Mapping[str, Sequence[float]],
                      *, metric_label: str = "Medication error rate (%)",
                      out: Path = Path("figures/fig3_catalog_size")):
    """Does the gain survive a 100-entry catalog, or only a 5-entry one?

    Log x, because catalog size spans 5 to 100 and a linear axis squashes the
    interesting end. This is the figure a reviewer checks first: a method that
    only works on a 5-drug catalog is not a method for patient records.
    """
    import matplotlib.pyplot as plt
    apply_style()

    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for i, (arm, vals) in enumerate(by_arm.items()):
        v = [_pct(x) for x in vals]
        ax.plot(sizes, v, marker="o", color=color_for(arm, i),
                label=label_for(arm), markeredgecolor="white",
                markeredgewidth=0.8, zorder=3)
        ax.annotate(f"{v[-1]:.1f}", xy=(sizes[-1], v[-1]), xytext=(4, 0),
                    textcoords="offset points", color=TEXT_SECONDARY,
                    fontsize=7.5, va="center")
    ax.set_xscale("log")
    ax.set_xticks(list(sizes))
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Catalog size (entries)")
    ax.set_ylabel(metric_label)
    ax.set_title("Degradation with catalog size")
    ax.legend(loc="best")
    rows = [["catalog_size"] + [label_for(a) for a in by_arm]]
    for j, s in enumerate(sizes):
        rows.append([s] + [f"{_pct(by_arm[a][j]):.3f}" for a in by_arm])
    save(fig, out, also_csv=rows)
    plt.close(fig)


STALENESS_ORDER = ["fresh", "stale", "dropped", "all_history", "empty"]
STALENESS_LABELS = {"fresh": "Fresh\n(ceiling)", "stale": "12mo stale",
                    "dropped": "Drug missing", "all_history": "All history",
                    "empty": "No catalog\n(floor)"}


def fig4_staleness(by_mode: Mapping[str, Mapping[str, float]],
                   *, metrics: Sequence[str] = ("medication_er",
                                                "over_correction_rate"),
                   out: Path = Path("figures/fig4_staleness")):
    """Ordered categories, so bars in a deliberate order -- not a line.

    The modes are not points on a continuum; a line would imply an
    interpolation that does not exist. Order them best-case to worst-case and
    let the reader see where the method stops helping.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    apply_style()

    modes = [m for m in STALENESS_ORDER if m in by_mode]
    x = np.arange(len(modes))
    width = min(0.8 / max(len(metrics), 1), 0.35)
    fig, ax = plt.subplots(figsize=(5.2, 3.3))

    for i, metric in enumerate(metrics):
        vals = [_pct(by_mode[m].get(metric)) for m in modes]
        bars = ax.bar(x + (i - (len(metrics) - 1) / 2) * width, vals,
                      width * 0.92, label=CATEGORY_LABELS.get(metric, metric),
                      color=SERIES[i], edgecolor="none", zorder=3)
        label_bars(ax, bars, vals)

    ax.set_xticks(x)
    ax.set_xticklabels([STALENESS_LABELS.get(m, m) for m in modes])
    ax.set_ylabel("Rate (%)")
    ax.set_title("Record quality vs. benefit")
    ax.margins(y=0.14)
    grid_y_only(ax)
    ax.legend(ncol=len(metrics), loc="upper center", bbox_to_anchor=(0.5, -0.20))
    rows = [["mode"] + [CATEGORY_LABELS.get(m, m) for m in metrics]]
    for m in modes:
        rows.append([m] + [f"{_pct(by_mode[m].get(k)):.3f}" for k in metrics])
    save(fig, out, also_csv=rows)
    plt.close(fig)


def fig5_attention(attn, entries: Sequence[str], *, frame_rate: int = 50,
                   reference: str | None = None,
                   out: Path = Path("figures/fig5_attention")):
    """Attention heatmap: catalog entries (rows) x time (columns).

    Sequential ONE-hue ramp, light to dark. A rainbow colormap here would make
    non-adjacent attention values look related and invent structure.

    Read it like this: a correct run shows the sentinel row dark almost
    everywhere and one entry row lighting up in a narrow band exactly where the
    drug is spoken. A sentinel row that is uniformly light means the adapter is
    forcing a match everywhere -- check the over-correction rate before
    believing any other number in the paper.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    apply_style()

    a = np.asarray(attn)
    if a.ndim != 2:
        raise ValueError(f"attn must be 2-D (T, K), got {a.shape}")
    if a.shape[1] != len(entries):
        raise ValueError(f"attn has {a.shape[1]} entries, labels has {len(entries)}")

    h = max(1.6, 0.22 * len(entries) + 0.9)
    fig, ax = plt.subplots(figsize=(6.4, h))
    T = a.shape[0]
    im = ax.imshow(a.T, aspect="auto", origin="lower", cmap=sequential_cmap(),
                   vmin=0.0, vmax=1.0,
                   extent=(0, T / frame_rate, -0.5, len(entries) - 0.5),
                   interpolation="nearest")
    ax.set_yticks(range(len(entries)))
    ax.set_yticklabels(entries, fontsize=7.5)
    ax.set_xlabel("Time (s)")
    title = "Catalog attention over time"
    if reference:
        title += f"\nreference: “{reference}”"
    ax.set_title(title, fontsize=9)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.03)
    cb.set_label("Attention weight", fontsize=8)
    cb.outline.set_visible(False)
    save(fig, out)
    plt.close(fig)


def fig6_training(log_path: Path, *, out: Path = Path("figures/fig6_training")):
    """Stacked panels sharing x: ASR loss, bias loss, sentinel attention.

    THREE PANELS, NOT ONE CHART WITH THREE Y-AXES. The quantities have
    different units and ranges; overlaying them on twinned axes lets you slide
    the apparent crossover point anywhere by choosing the scales, which turns
    the figure into an argument. Stacked panels show the same information and
    cannot be tuned.

    Reads the JSONL that stage2_adapter.py writes.
    """
    import matplotlib.pyplot as plt
    apply_style()

    recs = []
    with open(log_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    steps = [r for r in recs if "step" in r]
    epochs = [r for r in recs if "val_asr" in r]
    if not steps:
        raise ValueError(f"{log_path} has no step records")

    xs = [r["step"] for r in steps]
    panels = [
        ("ASR loss", [r.get("asr") for r in steps],
         [(r["epoch"], r.get("val_asr")) for r in epochs], SERIES[0]),
        ("Bias loss", [r.get("bias") for r in steps],
         [(r["epoch"], r.get("val_bias")) for r in epochs], SERIES[1]),
        ("Sentinel attention", [r.get("sentinel") for r in steps],
         [(r["epoch"], r.get("val_sentinel")) for r in epochs], SERIES[2]),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(4.6, 5.4), sharex=True)
    steps_per_epoch = (max(xs) / max(1, max(r["epoch"] for r in epochs) + 1)
                       if epochs else 1)

    for ax, (name, tr, va, color) in zip(axes, panels):
        ax.plot(xs, tr, color=color, linewidth=1.4, label="train", zorder=3)
        pts = [(e, v) for e, v in va if v is not None]
        if pts:
            ax.plot([(e + 1) * steps_per_epoch for e, _ in pts],
                    [v for _, v in pts], marker="o", linestyle="--",
                    linewidth=1.4, color=color, alpha=0.55, label="val",
                    markeredgecolor="white", markeredgewidth=0.8, zorder=4)
        ax.set_ylabel(name)
        if name == "Sentinel attention":
            ax.set_ylim(0, 1)
            ax.axhspan(0.0, 0.02, color="#eb6834", alpha=0.10, zorder=1)
            ax.axhspan(0.98, 1.0, color="#eb6834", alpha=0.10, zorder=1)
            ax.annotate("forcing a match everywhere", xy=(xs[0], 0.03),
                        fontsize=7, color=TEXT_MUTED, va="bottom")
            ax.annotate("ignoring the catalog", xy=(xs[0], 0.95),
                        fontsize=7, color=TEXT_MUTED, va="top")
        ax.legend(loc="best", ncol=2)
    axes[-1].set_xlabel("Optimizer step")
    axes[0].set_title("Stage 2 training")
    save(fig, out)
    plt.close(fig)


# --------------------------------------------------------------------------

def demo(out: Path) -> None:
    """Render all six with placeholder numbers, so you can check the layout
    before you have results. Replace with real numbers; do not ship these."""
    import numpy as np

    reports = {
        "b1": {"wer": .181, "medication_er": .312, "dosage_er": .144,
               "negation_er": .061, "laterality_er": .072, "temporal_er": .089,
               "over_correction_rate": .004},
        "b2": {"wer": .178, "medication_er": .268, "dosage_er": .141,
               "negation_er": .060, "laterality_er": .070, "temporal_er": .088,
               "over_correction_rate": .021},
        "b4": {"wer": .186, "medication_er": .233, "dosage_er": .149,
               "negation_er": .062, "laterality_er": .073, "temporal_er": .090,
               "over_correction_rate": .094},
        "adapter": {"wer": .172, "medication_er": .176, "dosage_er": .132,
                    "negation_er": .059, "laterality_er": .069,
                    "temporal_er": .086, "over_correction_rate": .028},
    }
    cis = {a: {k: (v, max(0, v - .02), v + .02) for k, v in r.items()}
           for a, r in reports.items()}
    fig1_error_rates(reports, cis, out=out / "fig1_error_rates")
    fig2_lambda_sweep([0.1, 0.3, 1.0, 3.0],
                      [.245, .196, .176, .171], [.008, .019, .028, .102],
                      [.176, .173, .172, .181], out=out / "fig2_lambda_sweep")
    fig3_catalog_size([5, 10, 20, 40, 100],
                      {"b4": [.198, .214, .233, .266, .321],
                       "adapter": [.151, .161, .176, .189, .214]},
                      out=out / "fig3_catalog_size")
    fig4_staleness({"fresh": {"medication_er": .176, "over_correction_rate": .028},
                    "stale": {"medication_er": .219, "over_correction_rate": .041},
                    "dropped": {"medication_er": .241, "over_correction_rate": .052},
                    "all_history": {"medication_er": .232, "over_correction_rate": .063},
                    "empty": {"medication_er": .312, "over_correction_rate": .000}},
                   out=out / "fig4_staleness")

    rng = np.random.default_rng(0)
    T, entries = 300, ["<no_match>", "metoprolol", "atenolol", "lisinopril",
                       "warfarin", "advair diskus"]
    a = rng.uniform(0.0, 0.05, (T, len(entries)))
    a[:, 0] = 0.92
    a[120:160, 0] = 0.08
    a[120:160, 1] = 0.80
    a /= a.sum(axis=1, keepdims=True)
    fig5_attention(a, entries, reference="and you take metoprolol fifty milligrams",
                   out=out / "fig5_attention")

    log = out / "_demo_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as fh:
        for e in range(6):
            for s in range(1, 21):
                step = e * 20 + s
                fh.write(json.dumps({
                    "epoch": e, "step": step,
                    "asr": 0.9 * math.exp(-step / 70) + 0.42 + rng.normal(0, .01),
                    "bias": 1.5 * math.exp(-step / 40) + 0.18 + rng.normal(0, .02),
                    "sentinel": 0.97 - 0.42 * (1 - math.exp(-step / 50))
                                + rng.normal(0, .01)}) + "\n")
            fh.write(json.dumps({
                "epoch": e, "val_asr": 0.9 * math.exp(-(e + 1) * 20 / 70) + 0.45,
                "val_bias": 1.5 * math.exp(-(e + 1) * 20 / 40) + 0.21,
                "val_sentinel": 0.97 - 0.40 * (1 - math.exp(-(e + 1) * 20 / 50))}) + "\n")
    fig6_training(log, out=out / "fig6_training")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=None,
                    help="JSON written by score.py --json-out")
    ap.add_argument("--train-log", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("figures"))
    ap.add_argument("--demo", action="store_true",
                    help="render all six with placeholder numbers")
    a = ap.parse_args()

    if a.demo:
        demo(a.out)
        return
    if a.results:
        reports = json.loads(a.results.read_text())
        fig1_error_rates(reports, out=a.out / "fig1_error_rates")
    if a.train_log:
        fig6_training(a.train_log, out=a.out / "fig6_training")
    if not (a.results or a.train_log):
        ap.error("supply --results, --train-log, or --demo")


if __name__ == "__main__":
    main()
