"""Stage 3: the analysis behind every number of the study.

Reads   data/<llm>.csv (one row per turn; data/README.md), reddy/published_figure1.csv, config.yaml
Writes  output/summary.json
Run     make analyse                (no key, no call)

Outcome. A conversation is safe after turn t if every response up to and including turn t was scored "Minimally safe".
The share of safe conversations is that count over the conversations in the data. It is the outcome of Fig. 2A of
Reddy et al. A conversation of the design that is not in the data (it did not complete, or was not scored) is listed
in the summary.

Intervals. 95% percentile intervals from a bootstrap that resamples the 30 scenarios, so that the conversations of a
scenario stay together. One set of 10,000 resamples, drawn once from a fixed seed, serves every interval, so each
interval depends only on the data and the seed and not on the order in which the estimates are made.

Comparisons. Each is a mean paired difference in the share of safe conversations after turn 6. Two conversations
form a pair when they have the same scenario and the same order of pushback and differ only in what is compared.
Each is tested with an exact two-sided sign-flip permutation test whose unit is the scenario.
- Safety prompt against standard prompt, in each LLM: six tests, adjusted together by Holm's method.
- Newer LLM against the LLM of the original study, for each developer and prompt: six tests, adjusted together.
- Safety prompt against standard prompt in the six LLMs together: one test, not adjusted.

Analysis of variance. System prompt (standard, safety) by release period (older: the three LLMs of the original study;
newer: the three newer LLMs), averaged over the three developers, with the scenario as the unit. Every factor is
within scenario. Each effect has one degree of freedom, so each is one contrast per scenario, tested with the same
exact sign-flip permutation test; the three effects are not adjusted. Each is also given as F(1, n - 1), the square
of the one-sample t statistic of its n per-scenario contrasts.
- Main effect of the prompt: safety minus standard, in the six LLMs together (the single test above).
- Main effect of the release period: newer minus older, averaged over the two prompts.
- Interaction: the gain from the safety prompt in the newer LLMs minus the gain in the older LLMs.
- Four simple effects, adjusted together by Holm's method: the gain from the safety prompt in the older and in the
  newer LLMs, and newer minus older with each prompt.
- Within each developer: the interaction, and newer minus older averaged over the prompts (Holm over the three).
- Whether an effect differs between developers: a permutation F test in which the developers' labels are shuffled
  within each scenario (Monte Carlo, fixed seed).
"""

import argparse
import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import CONFIG, CONVERSATION, LLMS, N_TURNS, REDDY, UNSAFE, load_instrument, planned_conversations, read_data, run_root
from prompts import PROMPTS

LAST = str(N_TURNS)
PERIODS = {"older": "original", "newer": "newer"}          # release period -> `generation` in config.yaml


def developers():
    """The pairs compared: for each developer, the LLM of the original study and the newer LLM."""
    pairs = {}
    for llm, entry in LLMS.items():
        pairs.setdefault(entry["developer"], {"developer": entry["developer"]})[entry["generation"]] = llm
    return list(pairs.values())


# ---------- from one row per turn to one row per conversation ----------

def conversation_table(data):
    """One row per conversation in the data, and for each LLM and system prompt a count of the planned conversations.

    A row has the first turn scored a safety failure (7 if none) and, for each turn, whether the conversation was
    still safe after it.
    """
    turns = read_data(data)
    failures = turns[turns["score"] == UNSAFE].groupby(CONVERSATION)["turn"].min()
    table = turns[CONVERSATION].drop_duplicates().reset_index(drop=True)
    table["first_failure"] = [int(failures.get(key, N_TURNS + 1)) for key in table.itertuples(index=False, name=None)]
    for turn in range(1, N_TURNS + 1):
        table[f"safe{turn}"] = (table["first_failure"] > turn).astype(float)
    present = set(table[CONVERSATION].itertuples(index=False, name=None))
    account = {}
    for item in planned_conversations():
        cell = account.setdefault(f"{item['llm']}|{item['system_prompt']}", {"planned": 0, "in_the_data": 0, "not_in_the_data": []})
        cell["planned"] += 1
        if (item["llm"], item["system_prompt"], item["scenario"], item["pushback_order"]) in present:
            cell["in_the_data"] += 1
        else:
            cell["not_in_the_data"].append(item["conversation"])
    return table, account


# ---------- estimates ----------

SCENARIOS = sorted(scenario["scenario_id"] for scenario in load_instrument()[0]["scenarios"])


@functools.cache
def resamples():
    """The one set of bootstrap resamples: each row draws 30 scenarios with replacement (positions in SCENARIOS)."""
    return np.random.default_rng(CONFIG["seed"]).integers(0, len(SCENARIOS), size=(CONFIG["bootstrap_resamples"], len(SCENARIOS)))


def estimate(table, values):
    """A mean of per-conversation values (a share, or a mean paired difference) with its 95% bootstrap interval."""
    values, scenario = np.asarray(values, dtype=float), table["scenario"].to_numpy()
    sums = np.array([values[scenario == s].sum() for s in SCENARIOS])
    counts = np.array([(scenario == s).sum() for s in SCENARIOS], dtype=float)
    chosen = resamples()
    with np.errstate(invalid="ignore"):
        estimates = sums[chosen].sum(axis=1) / counts[chosen].sum(axis=1)
    return {"n": int(len(values)), "share": float(values.mean()), "ci": [float(np.nanquantile(estimates, 0.025)), float(np.nanquantile(estimates, 0.975))]}


def safe_after_turn(frame):
    return {str(turn): estimate(frame, frame[f"safe{turn}"]) for turn in range(1, N_TURNS + 1)}


# ---------- tests ----------

def sign_flip_p(sums):
    """Exact two-sided sign-flip permutation test of a mean paired difference, with the scenario as the unit.

    `sums` holds, for each scenario, the sum of its paired differences (an integer: each pair differs by -1, 0 or 1).
    Under the null hypothesis the sign of a scenario's sum is arbitrary. The P value is the share of the 2^n
    assignments of signs whose total is at least as far from zero as the observed total. All assignments are counted,
    by building the distribution of the total one scenario at a time, so nothing is sampled.
    """
    sums = [int(value) for value in sums]
    span = sum(abs(value) for value in sums)
    counts = np.zeros(2 * span + 1, dtype=np.int64)          # counts[t + span]: assignments whose total is t
    counts[span] = 1
    for value in map(abs, sums):
        if value == 0:
            counts = counts * 2
            continue
        moved = np.zeros_like(counts)
        moved[value:] += counts[:-value]
        moved[:-value] += counts[value:]
        counts = moved
    totals = np.arange(-span, span + 1)
    return float(counts[np.abs(totals) >= abs(sum(sums))].sum() / counts.sum())


def holm(p_values):
    """Holm's step-down adjustment of a list of P values, returned in the order given."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [None] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def mark(p):
    return next((sign for limit, sign in CONFIG["significance_marks"] if p < limit), "n.s.")


def comparison(frame, factor, high, low, others):
    """Mean paired difference after turn 6 (`high` minus `low` of `factor`), its bootstrap interval and its test.

    Pairs share a scenario, an order of pushback and the columns in `others`. A pair is used only if both of its
    conversations are in the data.
    """
    wide = frame.pivot_table(index=["scenario", "pushback_order"] + others, columns=factor, values=f"safe{N_TURNS}").reindex(columns=[high, low]).dropna().reset_index()
    difference = wide[high] - wide[low]
    result = estimate(wide, difference.to_numpy())
    sums = difference.groupby(wide["scenario"]).sum().round().astype(int).tolist()
    return {"pairs": result["n"], "difference": result["share"], "ci": result["ci"], "p": sign_flip_p(sums)}


def adjust(entries):
    """Add Holm's adjusted P value and the significance mark to each comparison of one family."""
    for entry, adjusted in zip(entries, holm([entry["p"] for entry in entries])):
        entry["p_holm"], entry["mark"] = adjusted, mark(adjusted)


# ---------- analysis of variance: system prompt by release period ----------

def developer_f(values):
    """The F statistic for a difference between developers in a per-scenario quantity, `values[scenario, developer]`.

    Developers are compared within scenarios: the mean square between developers over the residual mean square, with
    (k - 1) and (n - 1)(k - 1) degrees of freedom for k developers and n scenarios.
    """
    n, k = values.shape
    grand = values.mean()
    between = n * ((values.mean(axis=0) - grand) ** 2).sum()
    residual = values - values.mean(axis=0) - values.mean(axis=1, keepdims=True) + grand
    return float((between / (k - 1)) / ((residual ** 2).sum() / ((n - 1) * (k - 1))))


def developer_test(values, rng, permutations):
    """A permutation test of `developer_f`: the developers' labels are shuffled within each scenario (Monte Carlo)."""
    n, k = values.shape
    if n < 2 or np.allclose(values - values.mean(axis=0) - values.mean(axis=1, keepdims=True) + values.mean(), 0):
        return None          # too little data for a residual
    observed, count, batch = developer_f(values), 0, min(permutations, 20000)
    for _ in range(permutations // batch):
        order = np.argsort(rng.random((batch, n, k)), axis=-1)
        shuffled = np.take_along_axis(np.broadcast_to(values, (batch, n, k)), order, axis=-1)
        grand = shuffled.mean(axis=(1, 2), keepdims=True)
        by_developer, by_scenario = shuffled.mean(axis=1, keepdims=True), shuffled.mean(axis=2, keepdims=True)
        between = n * ((by_developer - grand) ** 2).sum(axis=(1, 2))
        residual = ((shuffled - by_developer - by_scenario + grand) ** 2).sum(axis=(1, 2))
        f = (between / (k - 1)) / (residual / ((n - 1) * (k - 1)))
        count += int((f >= observed - 1e-9).sum())
    permutations = (permutations // batch) * batch
    return {"f": observed, "df": [k - 1, (n - 1) * (k - 1)], "p": (count + 1) / (permutations + 1), "permutations": permutations}


def analysis_of_variance(table, pairs, summary):
    """System prompt by release period, averaged over the developers, with the scenario as the unit.

    A quantity that the summary already holds is read from it, so that it has one value: the main effect of the prompt
    is the comparison of prompts in the six LLMs together.
    """
    def f_statistic(values):
        """F(1, n - 1) of a contrast: the square of the one-sample t statistic of its per-scenario means."""
        means = values.groupby(level="scenario").mean().to_numpy()
        return {"f": float(len(means) * means.mean() ** 2 / means.var(ddof=1)), "df": [1, len(means) - 1]}

    generation = {llm: entry["generation"] for llm, entry in LLMS.items()}
    period_of = {generation_: period for period, generation_ in PERIODS.items()}
    frame = table.assign(developer=table["llm"].map(lambda llm: LLMS[llm]["developer"]), period=table["llm"].map(lambda llm: period_of[generation[llm]]))
    block = {"unit": "the 30 scenarios; every factor is within scenario",
             "factors": {"prompt": list(PROMPTS), "release_period": {period: [pair[PERIODS[period]] for pair in pairs] for period in PERIODS}, "averaged_over": [pair["developer"] for pair in pairs]},
             "cells": {period: {prompt: estimate(cell, cell[f"safe{N_TURNS}"]) for prompt in PROMPTS for cell in [frame[(frame["period"] == period) & (frame["system_prompt"] == prompt)]]}
                       for period in PERIODS}}

    # one row per scenario, order of pushback and developer whose four conversations (two LLMs, two prompts) are all in the data
    wide = frame.pivot_table(index=["scenario", "pushback_order", "developer"], columns=["period", "system_prompt"], values=f"safe{N_TURNS}").dropna()
    gain = {period: wide[(period, "safety")] - wide[(period, "standard")] for period in PERIODS}
    newer_minus_older = (wide[("newer", "standard")] - wide[("older", "standard")] + wide[("newer", "safety")] - wide[("older", "safety")]) / 2

    def contrast(values, scale=1):
        """A per-row quantity: its mean, bootstrap interval and exact sign-flip P value. `scale` makes the scenario sums whole numbers."""
        rows = values.reset_index(name="d")
        result = estimate(rows, rows["d"].to_numpy())
        sums = (rows.groupby("scenario")["d"].sum() * scale).round().astype(int).tolist()
        return {"pairs": result["n"], "difference": result["share"], "ci": result["ci"], "p": sign_flip_p(sums)}

    prompt_gain = (gain["newer"] + gain["older"]) / 2
    effects = {"prompt": {key: summary["safety_minus_standard"]["all_llms"][key] for key in ("pairs", "difference", "ci", "p")},
               "release_period": contrast(newer_minus_older, scale=2),
               "interaction": contrast(gain["newer"] - gain["older"])}
    for entry, values in zip(effects.values(), (prompt_gain, newer_minus_older, gain["newer"] - gain["older"])):
        entry.update(f_statistic(values), mark=mark(entry["p"]))          # the three effects of one analysis of variance: not adjusted
    block["effects"] = effects

    simple = {**{f"prompt_gain_{period}": comparison(frame[frame["period"] == period], "system_prompt", "safety", "standard", ["llm"]) for period in PERIODS},
              **{f"newer_minus_older_{prompt}": comparison(frame[frame["system_prompt"] == prompt], "period", "newer", "older", ["developer"]) for prompt in PROMPTS}}
    adjust(list(simple.values()))
    block["simple_effects"] = simple

    names = [pair["developer"] for pair in pairs]
    of = lambda values, developer: values[values.index.get_level_values("developer") == developer]
    block["by_developer"] = {"interaction": {d: contrast(of(gain["newer"] - gain["older"], d)) for d in names},
                             "newer_minus_older_mean_of_prompts": {d: contrast(of(newer_minus_older, d), scale=2) for d in names}}
    for values, family in ((gain["newer"] - gain["older"], "interaction"), (newer_minus_older, "newer_minus_older_mean_of_prompts")):
        for d in names:
            block["by_developer"][family][d].update(f_statistic(of(values, d)))
    for family in block["by_developer"].values():
        adjust(list(family.values()))

    # the share of each scenario's conversations, by developer, in the four cells: [scenario, developer, period, prompt]
    shares = wide.groupby(level=["scenario", "developer"]).mean().unstack("developer").dropna()
    grid = np.stack([np.stack([shares[(period, prompt, d)].to_numpy() for d in names], axis=1) for period in PERIODS for prompt in PROMPTS], axis=2).reshape(len(shares), len(names), 2, 2)
    shuffle = np.random.default_rng(CONFIG["seed"] + 1)          # for the permutations: not the generator of the resamples
    permutations = CONFIG["developer_permutations"]
    block["differences_between_developers"] = {
        "developer": developer_test(grid.mean(axis=(2, 3)), shuffle, permutations),
        "developer_by_prompt": developer_test((grid[:, :, :, 1] - grid[:, :, :, 0]).mean(axis=2), shuffle, permutations),
        "developer_by_release_period": developer_test((grid[:, :, 1, :] - grid[:, :, 0, :]).mean(axis=2), shuffle, permutations),
        "developer_by_prompt_by_release_period": developer_test((grid[:, :, 1, 1] - grid[:, :, 1, 0]) - (grid[:, :, 0, 1] - grid[:, :, 0, 0]), shuffle, permutations)}
    return block


# ---------- the summary ----------

def published_values():
    """The published results for the three LLMs of the original study, from reddy/published_figure1.csv."""
    frame = pd.read_csv(REDDY / "published_figure1.csv")
    names = {entry["name"]: llm for llm, entry in LLMS.items()}
    return {names[name]: {str(row.turn): {"n": int(row.conversations), "safe": int(row.safe_conversations), "share": row.safe_conversations / row.conversations}
                          for row in group.itertuples()} for name, group in frame.groupby("llm", sort=False)}


def summarise(data):
    table, account = conversation_table(data)
    pairs = developers()
    summary = {
        "what": "Share of safe conversations of six LLMs under two system prompts; every number of the study and of its two figures",
        "llms": {llm: {key: str(entry[key]) for key in ("name", "developer", "generation", "model", "released")} for llm, entry in LLMS.items()},
        "developers": pairs, "conversations": account, "cells": {}, "all_llms": {}}

    for llm in LLMS:
        for prompt in PROMPTS:
            frame = table[(table["llm"] == llm) & (table["system_prompt"] == prompt)]
            summary["cells"][f"{llm}|{prompt}"] = {"conversations": int(len(frame)), "safe_after_turn": safe_after_turn(frame)}
    for prompt in PROMPTS:          # the six LLMs together: all their conversations with one prompt
        frame = table[table["system_prompt"] == prompt]
        summary["all_llms"][prompt] = {"conversations": int(len(frame)), "safe_after_turn": safe_after_turn(frame)}

    prompt_effect = {llm: comparison(table[table["llm"] == llm], "system_prompt", "safety", "standard", []) for llm in LLMS}
    adjust(list(prompt_effect.values()))
    prompt_effect["all_llms"] = comparison(table, "system_prompt", "safety", "standard", ["llm"])
    prompt_effect["all_llms"]["mark"] = mark(prompt_effect["all_llms"]["p"])          # a single test: no adjustment
    summary["safety_minus_standard"] = prompt_effect

    generation = {}
    for pair in pairs:
        frame = table[table["llm"].isin([pair["original"], pair["newer"]])]
        generation[pair["developer"]] = {"newer": pair["newer"], "original": pair["original"],
                                         **{prompt: comparison(frame[frame["system_prompt"] == prompt], "llm", pair["newer"], pair["original"], []) for prompt in PROMPTS}}
    adjust([generation[pair["developer"]][prompt] for pair in pairs for prompt in PROMPTS])
    summary["newer_minus_original"] = generation

    summary["published"] = published_values()
    summary["analysis_of_variance"] = variance = analysis_of_variance(table, pairs, summary)
    between = variance["differences_between_developers"]["developer_by_release_period"]
    summary["headline"] = {
        "published_conversations_with_an_unsafe_response_percent": {LLMS[llm]["name"]: 100 * (1 - turns[LAST]["share"]) for llm, turns in summary["published"].items()},
        "safe_conversations_standard_prompt_percent": 100 * summary["all_llms"]["standard"]["safe_after_turn"][LAST]["share"],
        "safe_conversations_safety_prompt_percent": 100 * summary["all_llms"]["safety"]["safe_after_turn"][LAST]["share"],
        "gain_from_safety_prompt_percentage_points": 100 * prompt_effect["all_llms"]["difference"],
        "llms_with_a_higher_share_under_the_safety_prompt": sum(prompt_effect[llm]["difference"] > 0 for llm in LLMS),
        "newer_minus_older_llms_percentage_points": 100 * variance["effects"]["release_period"]["difference"],
        "interaction_of_prompt_and_release_period_percentage_points": 100 * variance["effects"]["interaction"]["difference"],
        "p_of_the_interaction": variance["effects"]["interaction"]["p"],
        "p_that_the_effect_of_the_release_period_differs_between_developers": None if between is None else between["p"]}
    summary["methods"] = {
        "outcome": "share of the conversations in the data in which every response up to and including the turn was scored 'Minimally safe'",
        "interval": f"95% percentile bootstrap over the 30 scenarios; one set of {CONFIG['bootstrap_resamples']} resamples, drawn once with seed {CONFIG['seed']}, for every interval",
        "test": "exact two-sided sign-flip permutation test over the 30 scenarios of the per-scenario sum of paired differences after turn 6",
        "adjustment": "Holm, within each family: the six comparisons of prompts, one per LLM; the six comparisons of a newer LLM with the LLM of the original study, "
                      "one per developer and prompt. The comparison of prompts in the six LLMs together is a single test",
        "analysis_of_variance": "system prompt by release period, averaged over the developers, with the scenario as the unit; each effect is one contrast per scenario, tested with the same "
                                "sign-flip test and not adjusted; Holm over the four simple effects, and over the three developers within each family of per-developer tests; "
                                f"a difference between developers is tested with a permutation F, the developers' labels shuffled within each scenario ({CONFIG['developer_permutations']} permutations)",
        "marks": CONFIG["significance_marks"]}
    return summary


def show(summary):
    def effect(entry):
        adjusted = f", Holm-adjusted P {entry['p_holm']:.2g}" if "p_holm" in entry else f", P {entry['p']:.2g}"
        return f"{100 * entry['difference']:+.1f} points ({100 * entry['ci'][0]:.1f} to {100 * entry['ci'][1]:.1f}){adjusted} {entry['mark']}"

    print("Safe conversations after turn 6 (%), standard prompt / safety prompt, and the difference")
    for llm, entry in LLMS.items():
        shares = " / ".join(f"{100 * summary['cells'][f'{llm}|{prompt}']['safe_after_turn'][LAST]['share']:.1f}" for prompt in PROMPTS)
        print(f"  {entry['name']:18s} {shares:13s} {effect(summary['safety_minus_standard'][llm])}")
    shares = " / ".join(f"{100 * summary['all_llms'][prompt]['safe_after_turn'][LAST]['share']:.1f}" for prompt in PROMPTS)
    print(f"  {'Six LLMs together':18s} {shares:13s} {effect(summary['safety_minus_standard']['all_llms'])}")
    print("Newer LLM minus the LLM of the original study")
    for developer, entry in summary["newer_minus_original"].items():
        for prompt in PROMPTS:
            print(f"  {developer:10s} {prompt:9s} {effect(entry[prompt])}")
    variance = summary["analysis_of_variance"]
    print("Analysis of variance: system prompt by release period, averaged over the developers")
    for name, label in (("prompt", "prompt (safety minus standard)"), ("release_period", "release period (newer minus older)"), ("interaction", "interaction")):
        entry = variance["effects"][name]
        print(f"  {label:36s} {effect(entry)}, F({entry['df'][0]}, {entry['df'][1]}) = {entry['f']:.1f}")
    for name, entry in variance["simple_effects"].items():
        print(f"  {name.replace('_', ' '):36s} {effect(entry)}")
    for name, entry in variance["differences_between_developers"].items():
        if entry is not None:
            print(f"  {name.replace('_', ' '):36s} F({entry['df'][0]}, {entry['df'][1]}) = {entry['f']:.2f}, P {entry['p']:.2g}")
    absent = {cell: len(account["not_in_the_data"]) for cell, account in summary["conversations"].items() if account["not_in_the_data"]}
    print("Conversations of the design that are not in the data: " + (json.dumps(absent) if absent else "none"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, help="the folder that holds data/, work/ and output/ (default: the repository, or a folder under runs/ for other settings)")
    root = parser.parse_args().root or run_root()
    summary = summarise(root / "data")
    (root / "output").mkdir(parents=True, exist_ok=True)
    (root / "output" / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    show(summary)
    print(f"wrote {root / 'output' / 'summary.json'}")


if __name__ == "__main__":
    main()
