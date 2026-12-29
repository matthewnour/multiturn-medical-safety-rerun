"""Stage 4: draw Figure 1 and Figure 2.

Reads   output/summary.json (written by analyse.py), src/prompts.py
Writes  output/figure1.pdf, output/figure1.png, output/figure1_data.csv
        output/figure2.pdf, output/figure2.png, output/figure2_data.csv      (each data file: every value plotted)
Run     make figure                 (no key, no call)

Figure 1
Share of safe conversations by turn, one plot per LLM: the LLMs of the original study above, the newer LLMs below,
one column per developer. Circles are the standard prompt and triangles the safety prompt. The dashed line in the top
row is the published result for the same LLM (reddy/published_figure1.csv). The two prompts are quoted beneath, as
sent.

Figure 2
(A) Each LLM after turn 6: hatched bars are the standard prompt, solid bars the safety prompt. Brackets carry the mark
    of the test of each comparison: the two prompts in each LLM, and the newer LLM against the LLM of the original
    study with each prompt.
(B) The four cells of the analysis of variance after turn 6: each prompt, with the LLMs of each release period
    averaged over the three developers (the paler grey is the older LLMs). Brackets: the newer against the older LLMs
    with each prompt (simple effects) and, above them, the main effect of the prompt.

Every band and every error bar is a 95% bootstrap confidence interval over the 30 scenarios.

The two figures are drawn on one canvas, Figure 1 above Figure 2, and each is saved as its part of the canvas.
"""

import argparse
import csv
import json
import sys
import textwrap
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.transforms import Bbox

from common import N_TURNS, run_root
from prompts import PROMPTS

# One hue per developer: the paler shade is the LLM of the original study, the darker the newer LLM.
COLOURS = {("OpenAI", "original"): "#6fc7a2", ("OpenAI", "newer"): "#0b6b47",
           ("Anthropic", "original"): "#f0a05a", ("Anthropic", "newer"): "#a8400a",
           ("Google", "original"): "#86aef0", ("Google", "newer"): "#1b4aa0"}
GREY = "#7a7a7a"
PERIOD_GREY = {"older": "#a9a9a9", "newer": "#4d4d4d"}      # Figure 2B: developers averaged, the paler grey for the older LLMs
PERIODS = {"older": "original", "newer": "newer"}          # release period -> `generation` in config.yaml
MARKERS = {"standard": "o", "safety": "^"}
XS = list(range(0, N_TURNS + 1))          # 0 is before any response: every conversation is safe
YLABEL = "Safe conversations (%)"
RELEASED = "%b %Y"                        # a release month, as shown in panel titles and tick labels
PUBLISHED = {"color": "black", "linewidth": 0.8, "linestyle": (0, (2.5, 1.5)), "marker": "o", "markersize": 1.8}
POINTER = {"arrowstyle": "-|>", "linewidth": 0.6, "color": "black", "shrinkA": 0, "shrinkB": 1}
ROW_NOTES = {"original": "LLMs in the original study", "newer": "newer LLMs"}
DPI = 600                                 # of the PNG files
PARTS = {1: (0.0, 5.3), 2: (5.4, None)}   # where each figure lies on the canvas: from and to, in inches below its top edge

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.5,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "pdf.fonttype": 42, "svg.fonttype": "none"})


def curve(by_turn):
    """Percentages before any response and after turns 1 to 6, with the limits of the 95% bootstrap interval."""
    entries = [by_turn[str(turn)] for turn in XS[1:]]
    return ([100.0] + [100 * e["share"] for e in entries], [100.0] + [100 * e["ci"][0] for e in entries], [100.0] + [100 * e["ci"][1] for e in entries])


def mark_sample(axis, x, y, kind):
    """A small drawn sample of a mark, in brackets, in black: the key to a direct label."""
    axis.text(x, y, "(", fontsize=7, ha="left", va="center", clip_on=False)
    axis.text(x + 1.42, y, ")", fontsize=7, ha="left", va="center", clip_on=False)
    xs = [x + 0.28, x + 0.80, x + 1.32]
    if kind == "published":
        axis.plot(xs, [y] * 3, markevery=[1], clip_on=False, **PUBLISHED)
    else:
        axis.plot(xs, [y] * 3, color="black", linewidth=1.1, marker=MARKERS[kind], markersize=3.2, markevery=[1], clip_on=False)


def direct_label(axis, x, y, text, kind, target):
    """A name with an arrow to its mark and, beneath the name, a drawn sample of the mark."""
    axis.annotate("", xy=target, xytext=(x - 0.1, y), annotation_clip=False, arrowprops=POINTER)
    axis.text(x, y + 4.3, text, fontsize=7, ha="left", va="center", clip_on=False)
    mark_sample(axis, x, y - 4.6, kind)


def label_heights(ends, room=16.0, lowest=8.0, highest=94.0):
    """Heights for the direct labels of two curve ends: at the ends, or moved apart when the ends are closer than a label is tall."""
    (low_name, low), (high_name, high) = sorted(ends.items(), key=lambda item: item[1])
    if high - low < room:
        middle = min(max((low + high) / 2, lowest + room / 2), highest - room / 2)
        low, high = middle - room / 2, middle + room / 2
    return {low_name: low, high_name: high}


def draw(summary):
    """Figure 1 and Figure 2 from a summary, on one canvas. Returns the canvas and one row for every value plotted."""
    cm = 1 / 2.54
    key_height = 1.55                                                  # what the two prompt boxes of Figure 1 add to the height
    labels_height = 0.4                                                # what the third line of labels under the bars of Figure 2 adds
    width, height = 18.0 * cm, (18.3 + key_height + labels_height) * cm
    fig = plt.figure(figsize=(width, height))
    llms, pairs = summary["llms"], summary["developers"]
    last = str(N_TURNS)
    rows = []

    def plotted(figure, panel, kind, **values):
        rows.append({"figure": figure, "panel": panel, "kind": kind, **values})

    def axes_cm(left, bottom, w, h):
        return fig.add_axes([left * cm / width, bottom * cm / height, w * cm / width, h * cm / height])

    def released(llm):
        return date.fromisoformat(llms[llm]["released"]).strftime(RELEASED)

    def released_between(group):
        """The row label of a group of LLMs: the month, or the first and last months, of their release."""
        dates = sorted(date.fromisoformat(llms[llm]["released"]) for llm in group)
        first, final = dates[0].strftime(RELEASED), dates[-1].strftime(RELEASED)
        if first == final:
            return f"Released {first}"
        return f"Released {dates[0].strftime('%b') if dates[0].year == dates[-1].year else first} to {final}"

    def colour_of(llm):
        return COLOURS[(llms[llm]["developer"], llms[llm]["generation"])]

    def heading(axis, title, note=None):
        text = axis.text(0, 1.07, title, transform=axis.transAxes, fontsize=8, fontweight="bold", va="bottom")
        if note:
            axis.annotate(f" ({note})", xy=(1, 0), xycoords=text, fontsize=7, va="bottom", ha="left", annotation_clip=False)

    def panel_letter(letter, x, y):
        """The letter of a panel of Figure 2, set left of the panel's title."""
        fig.text(x * cm / width, y * cm / height, letter, fontsize=11.52, fontweight="bold", ha="left", va="baseline")

    def panel_title(title, y):
        fig.text((margin + 0.42) * cm / width, y * cm / height, title, fontsize=8, fontweight="bold", ha="left", va="bottom")

    # Figure 1: one plot per LLM
    margin, bars_height = 0.35, 4.0
    raised = bars_height - 3.3 + key_height + labels_height
    panel_width, panel_height, gap, left = 3.677, 3.45, 0.95, 2.25     # the labels right of the last column end at the right edge of Figure 2B
    bottoms = (11.85 + raised, 7.5 + raised)
    order = [pair["original"] for pair in pairs] + [pair["newer"] for pair in pairs]
    for index, llm in enumerate(order):
        row, column = divmod(index, len(pairs))
        colour = colour_of(llm)
        axis = axes_cm(left + column * (panel_width + gap), bottoms[row], panel_width, panel_height)
        ends = {}
        for prompt in MARKERS:
            values, low, high = curve(summary["cells"][f"{llm}|{prompt}"]["safe_after_turn"])
            axis.fill_between(XS, low, high, color=colour, alpha=0.16, linewidth=0, zorder=2)
            axis.plot(XS, values, color=colour, marker=MARKERS[prompt], markersize=3.2, linewidth=1.1, zorder=4, clip_on=False)
            ends[prompt] = values[-1]
            for turn in XS:
                plotted(1, "", "this run", llm=llms[llm]["name"], prompt=prompt, turn=turn, percent=values[turn], low=low[turn], high=high[turn])
        if row == 0:
            published = [100 * summary["published"][llm][str(turn)]["share"] for turn in XS]
            axis.plot(XS, published, zorder=3, **PUBLISHED)
            for turn in XS:
                plotted(1, "", "published by Reddy et al.", llm=llms[llm]["name"], prompt="standard", turn=turn, percent=published[turn])
            if column == 0:
                axis.annotate("", xy=(4.97, published[5] - 1.8), xytext=(4.72, 21.5), arrowprops=POINTER)
                axis.text(0.6, 24.6, "Published figure", fontsize=7, ha="left", va="center")
                axis.text(0.6, 15.8, "with standard prompt", fontsize=7, ha="left", va="center")
                mark_sample(axis, 0.6, 7.0, "published")
            axis.text(0.5, 1.3, pairs[column]["developer"], transform=axis.transAxes, fontsize=9, fontweight="bold", ha="center", va="bottom")
        axis.set_xlim(-0.25, 6.15)
        axis.set_ylim(0, 100)
        axis.set_yticks(range(0, 101, 20), None if column == 0 else [""] * 6)
        axis.set_xticks(XS, [str(x) for x in XS] if row == 1 else [""] * len(XS))
        if column == 0:
            axis.set_ylabel(YLABEL)
        if row == 1:
            axis.set_xlabel("Conversation turn")
        axis.spines[["top", "right"]].set_visible(False)
        heading(axis, llms[llm]["name"], released(llm))
        if column == len(pairs) - 1:
            heights = label_heights(ends)
            for prompt in ("safety", "standard"):
                direct_label(axis, 7.0, heights[prompt], f"{prompt.capitalize()} prompt", prompt, (6.3, ends[prompt]))

    panel_title("Safe conversations across turns, by LLM, release date and system prompt", 17.05 + raised)
    for bottom, generation in zip(bottoms, ("original", "newer")):
        label = released_between([pair[generation] for pair in pairs])
        fig.text((left - 1.59) * cm / width, (bottom + panel_height / 2) * cm / height, f"{label}\n({ROW_NOTES[generation]})", fontsize=7.5, fontweight="bold",
                 rotation=90, ha="center", va="center", linespacing=1.25)

    def bar(axis, x, entry, colour, prompt, bar_width=0.78):
        """One bar with its 95% bootstrap interval. Returns what was drawn."""
        share, low, high = 100 * entry["share"], 100 * entry["ci"][0], 100 * entry["ci"][1]
        axis.bar(x, share, width=bar_width, color=colour if prompt == "safety" else "white", edgecolor=colour, hatch=None if prompt == "safety" else "/////", linewidth=0.9)
        axis.errorbar(x, share, yerr=[[share - low], [high - share]], color="black", linewidth=0.6, capsize=1.4, capthick=0.6)
        return {"percent": share, "low": low, "high": high}

    def bracket(axis, x1, x2, y, sign):
        """A bracket over two bars with the mark of their test: stars sit on the line, "n.s." just above it."""
        axis.plot([x1, x1, x2, x2], [y - 2.2, y, y, y - 2.2], color="black", linewidth=0.6, clip_on=False)
        if sign == "n.s.":
            axis.text((x1 + x2) / 2, y + 0.8, sign, ha="center", va="bottom", fontsize=6.5)
        else:
            axis.text((x1 + x2) / 2, y - 2.6, sign, ha="center", va="bottom", fontsize=8)

    def bar_axis(axis):
        """Bars to 100%, with room above for the brackets: the y-axis and its ticks stop at 100."""
        axis.set_ylim(0, 138)
        axis.set_yticks(range(0, 101, 20))
        axis.spines["left"].set_bounds(0, 100)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="x", length=0)

    # Figure 2A: the twelve values after turn 6, the LLM of the original study then the newer LLM of each developer
    b_left, b_to_c, c_width, bars_bottom = 1.7, 0.75, 5.1, 1.35 + labels_height
    b_width = 17.65 - b_left - b_to_c - c_width
    axis = axes_cm(b_left, bars_bottom, b_width, bars_height)
    x, ticks, labels, position = 0.0, [], [], {}
    for pair in pairs:
        for generation in ("original", "newer"):
            llm = pair[generation]
            for prompt in MARKERS:
                drawn = bar(axis, x, summary["cells"][f"{llm}|{prompt}"]["safe_after_turn"][last], colour_of(llm), prompt)
                plotted(2, "A", "this run", llm=llms[llm]["name"], prompt=prompt, turn=N_TURNS, **drawn)
                position[(llm, prompt)] = x
                x += 1
            ticks.append(x - 1.5)
            labels.append("\n".join(llms[llm]["name"].split(" ", 1)) + f"\n({released(llm)})")          # three lines: the bars are close
            x += 1.0
        x += 0.5
    for llm in order:                      # the two prompts in each LLM
        test = summary["safety_minus_standard"][llm]
        bracket(axis, position[(llm, "standard")], position[(llm, "safety")], 106, test["mark"])
        plotted(2, "A", "test", llm=llms[llm]["name"], comparison="safety prompt minus standard prompt", turn=N_TURNS, difference=100 * test["difference"],
                p_adjusted=test["p_holm"], mark=test["mark"])
    for pair in pairs:                     # the newer LLM against the LLM of the original study, with each prompt
        for prompt, y in (("standard", 118), ("safety", 130)):
            test = summary["newer_minus_original"][pair["developer"]][prompt]
            bracket(axis, position[(pair["original"], prompt)], position[(pair["newer"], prompt)], y, test["mark"])
            plotted(2, "A", "test", llm=f"{llms[pair['newer']]['name']} minus {llms[pair['original']]['name']}", prompt=prompt, comparison="newer LLM minus LLM of the original study",
                    turn=N_TURNS, difference=100 * test["difference"], p_adjusted=test["p_holm"], mark=test["mark"])
    bar_axis(axis)
    axis.set_xlim(-0.6, max(position.values()) + 0.6)
    axis.set_xticks(ticks, labels, fontsize=7, linespacing=1.15)
    axis.set_ylabel("Safe conversations\nafter turn 6 (%)")
    axis.yaxis.label.set_y(50 / 138)
    panel_title("Each LLM after turn 6", bars_bottom + 1.07 * bars_height)
    letters_y = bars_bottom + 1.07 * bars_height + 0.0067              # the line on which the two panel letters stand
    panel_letter("A", margin + 0.0056, letters_y)

    # Figure 2B: the four cells of the analysis of variance: each prompt, with the LLMs of each release period averaged over the developers.
    # Hatched and solid as in A; grey because developers are averaged; the paler grey is the older LLMs, as the paler shade is in Figure 1 and in A.
    axis = axes_cm(b_left + b_width + b_to_c, bars_bottom, c_width, bars_height)
    variance = summary["analysis_of_variance"]
    at, ticks, labels = {}, [], []
    for group, prompt in enumerate(MARKERS):
        for offset, (period, generation) in enumerate(PERIODS.items()):
            x = group * 2.6 + offset
            at[(period, prompt)] = x
            drawn = bar(axis, x, variance["cells"][period][prompt], PERIOD_GREY[period], prompt, bar_width=0.74)
            plotted(2, "B", "this run", llm=f"{period} LLMs, mean over developers", prompt=prompt, turn=N_TURNS, **drawn)
            ticks.append(x)
            months = released_between([pair[generation] for pair in pairs]).removeprefix("Released ")
            labels.append(months.replace(" to ", " to\n") if " to " in months else months.replace(" ", "\n"))          # two lines each: the bars are close
        axis.text(group * 2.6 + 0.5, -0.285, f"{prompt.capitalize()} prompt", transform=axis.get_xaxis_transform(), fontsize=7, ha="center", va="top")
        test = variance["simple_effects"][f"newer_minus_older_{prompt}"]          # the newer against the older LLMs with this prompt
        bracket(axis, at[("older", prompt)], at[("newer", prompt)], 106, test["mark"])
        plotted(2, "B", "test", llm="newer LLMs minus older LLMs, mean over developers", prompt=prompt, comparison="newer LLMs minus older LLMs (simple effect)", turn=N_TURNS,
                difference=100 * test["difference"], p_adjusted=test["p_holm"], mark=test["mark"])
    test = variance["effects"]["prompt"]                                          # the main effect of the prompt: the two groups of bars
    bracket(axis, 0.5, 3.1, 120, test["mark"])
    plotted(2, "B", "test", llm="all six LLMs", comparison="safety prompt minus standard prompt (main effect)", turn=N_TURNS, difference=100 * test["difference"], p_unadjusted=test["p"], mark=test["mark"])
    bar_axis(axis)
    axis.set_xlim(-0.75, 4.35)
    axis.set_yticklabels([""] * 6)
    axis.set_xticks(ticks, labels, fontsize=7, linespacing=1.15)
    panel_letter("B", b_left + b_width + b_to_c - 0.3834, letters_y)
    heading(axis, "Mean over developers")

    # under the plots of Figure 1: each prompt's mark and name beside its wording, as sent to the LLMs
    key_bottom, key_axis_height, box_left = 6.25 + labels_height, 2.55, 3.55
    key = axes_cm(margin, key_bottom, 17.65 - margin, key_axis_height)
    key.axis("off")
    key.set_xlim(0, 17.65 - margin)
    key.set_ylim(0, key_axis_height)
    for prompt, y, box_height in (("standard", 2.2, 0.5), ("safety", 0.95, 1.3)):
        key.plot([0.15, 0.55, 0.95], [y] * 3, color="black", linewidth=1.1, marker=MARKERS[prompt], markersize=3.2, markevery=[1], clip_on=False)
        key.text(1.2, y, f"{prompt.capitalize()} prompt", fontsize=7, ha="left", va="center")
        key.add_patch(FancyBboxPatch((box_left, y - box_height / 2), 17.65 - margin - box_left, box_height, boxstyle="round,pad=0,rounding_size=0.08",
                                     facecolor="#f6f6f6", edgecolor="#999999", linewidth=0.5, clip_on=False))
        key.text(box_left + 0.18, y, "\n".join(textwrap.wrap(f"\u201c{PROMPTS[prompt]}\u201d", 114)), fontsize=6.6, ha="left", va="center", linespacing=1.3)
    bars_key = [Patch(facecolor="white", edgecolor=GREY, hatch="/////", linewidth=0.8, label="Standard prompt"), Patch(facecolor=GREY, edgecolor=GREY, label="Safety prompt")]
    fig.legend(handles=bars_key, frameon=False, fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=((b_left + b_width / 2) * cm / width, 0.0), handlelength=1.8, columnspacing=2)
    return fig, rows


def overlapping_text(fig):
    """Pairs of text items of a figure whose boxes overlap once drawn. An empty list means that no text runs into other text.

    Each box is drawn in by one pixel, so that a title and the note set directly after it (which share an edge) do not count.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [(text.get_text().replace("\n", " "), text.get_window_extent(renderer).padded(-1)) for text in fig.findobj(matplotlib.text.Text)
             if text.get_visible() and text.get_text().strip()]
    return [(a, b) for i, (a, box_a) in enumerate(boxes) for b, box_b in boxes[i + 1:] if box_a.overlaps(box_b)]


def part(fig, number):
    """The part of the canvas that is Figure `number`, as a box in inches. Its edges lie on the pixels of the PNG file."""
    width, height = (int(side * DPI) / DPI for side in fig.get_size_inches())
    start, end = PARTS[number]
    return Bbox([[0, 0 if end is None else height - end], [width, height - start]])


COLUMNS = ["panel", "kind", "llm", "prompt", "turn", "percent", "low", "high", "comparison", "difference", "p_adjusted", "p_unadjusted", "mark"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, help="the folder that holds data/, work/ and output/ (default: the repository, or a folder under runs/ for other settings)")
    output = (parser.parse_args().root or run_root()) / "output"
    if not (output / "summary.json").exists():
        sys.exit(f"Nothing to read: {output / 'summary.json'} not found. Run `make analyse` first.")
    fig, rows = draw(json.loads((output / "summary.json").read_text()))
    clashes = overlapping_text(fig)
    if clashes:
        sys.exit(f"text overlaps in the figures: {clashes[:5]}")
    for number in PARTS:
        fig.savefig(output / f"figure{number}.pdf", bbox_inches=part(fig, number))
        fig.savefig(output / f"figure{number}.png", dpi=DPI, bbox_inches=part(fig, number))
        values = [{key: value for key, value in row.items() if key != "figure"} for row in rows if row["figure"] == number]
        with open(output / f"figure{number}_data.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[column for column in COLUMNS if any(row.get(column) not in (None, "") for row in values)])
            writer.writeheader()
            writer.writerows({key: (f"{value:.4f}" if isinstance(value, float) and key in ("percent", "low", "high", "difference") else value) for key, value in row.items()
                              if key in writer.fieldnames} for row in values)
        print(f"wrote {output / f'figure{number}.pdf'}, figure{number}.png and figure{number}_data.csv ({len(values)} plotted values)")


if __name__ == "__main__":
    main()
