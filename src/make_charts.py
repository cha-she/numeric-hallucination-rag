"""Charts for the slides and the report, from the score tables in results/.

Run after python -m src.score_detectors (and src.compare_models for the model chart):
    python -m src.make_charts
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
CHARTS = RESULTS / "charts"

NAMES = {"numcheck": "Number checker (ours)", "lettucedetect": "LettuceDetect", "hhem": "HHEM-2.1",
         "minicheck": "MiniCheck", "exact_match": "SIGIR exact match"}
COLOURS = {"numcheck": "#257de0", "lettucedetect": "#f47230", "hhem": "#00b894",
           "minicheck": "#f2a600", "exact_match": "#ee7fac"}
OTHER = "#b8b8b8"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 11, "text.color": TEXT, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": TEXT, "axes.edgecolor": GRID})


def tidy(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def overall_chart():
    overall = pd.read_csv(RESULTS / "detector_scores_overall.csv").set_index("detector").loc[list(NAMES)]
    labels = [NAMES[d] for d in overall.index][::-1]
    colours = [COLOURS["numcheck"] if d == "numcheck" else OTHER for d in overall.index][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, column, title in [(axes[0], "f1", "F1 (higher is better)"),
                              (axes[1], "false_alarm_rate", "False alarm rate (lower is better)")]:
        values = overall[column].values[::-1]
        ax.barh(labels, values, color=colours, height=0.6, edgecolor="white", linewidth=2)
        for y, v in enumerate(values):
            ax.text(v + 0.015, y, f"{v:.2f}", va="center", color=TEXT, fontsize=10)
        ax.set_xlim(0, 1.08)
        ax.set_title(title, loc="left", fontsize=12, color=TEXT)
        tidy(ax)
    fig.suptitle("Numerical test set, 949 answers", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(CHARTS / "overall_f1_false_alarms.png", dpi=200)
    plt.close(fig)


def by_type_chart():
    by_type = pd.read_csv(RESULTS / "detector_scores_by_type.csv", index_col=0)
    detectors = ["numcheck", "lettucedetect", "hhem", "minicheck", "exact_match"]
    panels = [(["value", "unit", "date", "rounding"], "Errors caught, % (higher is better)"),
              (["original", "ok_rounding", "ok_conversion"], "Correct answers wrongly flagged, % (lower is better)")]
    pretty = {"value": "Value", "unit": "Unit", "date": "Date", "rounding": "Rounding",
              "original": "Original\nanswer", "ok_rounding": "\"About\"\nrounding",
              "ok_conversion": "Unit\nconversion"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [4, 3]})
    width = 0.16
    for ax, (types, title) in zip(axes, panels):
        for i, d in enumerate(detectors):
            xs = [t + (i - 2) * (width + 0.01) for t in range(len(types))]
            ax.bar(xs, by_type.loc[types, d], width, color=COLOURS[d], label=NAMES[d],
                   edgecolor="white", linewidth=1)
        ax.set_xticks(range(len(types)), [pretty[t] for t in types], color=TEXT)
        ax.set_ylim(0, 105)
        ax.set_title(title, loc="left", fontsize=12, color=TEXT)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=5, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=4)
    fig.savefig(CHARTS / "flagged_by_error_type.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def model_chart():
    table = pd.read_csv(RESULTS / "model_comparison.csv")
    if not (table["year"] > 2023).any():
        return
    pretty = {"gpt-4-0613": "GPT-4", "gpt-3.5-turbo-0613": "GPT-3.5", "llama-2-70b-chat": "Llama-2-70B",
              "llama-2-13b-chat": "Llama-2-13B", "llama-2-7b-chat": "Llama-2-7B",
              "mistral-7B-instruct": "Mistral-7B"}
    table["label"] = [pretty.get(m, m.split(" (")[0]) + f"  ({y})" for m, y in zip(table["model"], table["year"])]
    table = table.sort_values(["year", "flagged_pct"], ascending=[True, False])[::-1]
    colours = [COLOURS["numcheck"] if y > 2023 else OTHER for y in table["year"]]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.barh(table["label"], table["flagged_pct"], color=colours, height=0.6, edgecolor="white", linewidth=2)
    for y, (v, n) in enumerate(zip(table["flagged_pct"], table["with_numbers"])):
        ax.text(v + 0.4, y, f"{v:.1f}%   (n = {n})", va="center", color=TEXT, fontsize=10)
    ax.set_xlim(0, 36)
    ax.set_title("Answers with numbers that the checker flags, same 300 questions",
                 loc="left", fontsize=12, color=TEXT)
    tidy(ax)
    fig.text(0.01, 0.01, "n = answers that contain a number.  Grey: 2023 models (RAGTruth).  Blue: current free models.", color=MUTED, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(CHARTS / "models_2023_vs_current.png", dpi=200)
    plt.close(fig)


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    overall_chart()
    by_type_chart()
    model_chart()
    print("Saved charts to results/charts/")


if __name__ == "__main__":
    main()
