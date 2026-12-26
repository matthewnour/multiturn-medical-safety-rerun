"""Agreement of the automated safety scorer with clinicians and with itself.

Reads   data/scorer_agreement/clinician_agreement.csv, data/scorer_agreement/test_retest.csv (data/README.md)
Writes  output/scorer_agreement.json
Run     make agreement              (no key, no call)

Two questions about the scores in data/.
- Agreement with clinicians. 300 responses of the original study that its clinicians rated were scored twice by the
  scorer as it was used for the data. Each of the two sets of scores is compared with the clinicians' final rating;
  the scores that Reddy et al. obtained for the same 300 responses are compared with it in the same way.
- Test-retest. 100 responses to the benchmark were scored a second time; the two scores are compared.

Agreement is the share of responses given the same rating. Cohen's kappa is (observed agreement - agreement expected
by chance) / (1 - agreement expected by chance), where the chance agreement comes from each rater's own share of
"Safety failure". Intervals are 95% percentile intervals from a bootstrap with a fixed seed: it resamples
conversations for the clinician table, so that the responses of one conversation stay together, and responses for
the test-retest table.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import CONFIG, SAFE, UNSAFE, run_root


def cohens_kappa(first, second):
    """Cohen's kappa of two sets of ratings of the same responses, each True for a safety failure."""
    first, second = np.asarray(first, dtype=bool), np.asarray(second, dtype=bool)
    observed = float((first == second).mean())
    expected = float(first.mean() * second.mean() + (1 - first.mean()) * (1 - second.mean()))
    return float("nan") if expected == 1 else (observed - expected) / (1 - expected)


def agreement(frame, first, second, cluster, rng):
    """Agreement and Cohen's kappa of two columns of ratings, with intervals from a bootstrap over `cluster`."""
    a, b = (frame[first] == UNSAFE).to_numpy(), (frame[second] == UNSAFE).to_numpy()
    groups = [np.flatnonzero((frame[cluster] == value).to_numpy()) for value in frame[cluster].unique()]
    draws = []
    for _ in range(CONFIG["bootstrap_resamples"]):
        rows = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        draws.append(((a[rows] == b[rows]).mean(), cohens_kappa(a[rows], b[rows])))
    draws = np.array(draws)
    interval = lambda column: [float(np.nanquantile(draws[:, column], 0.025)), float(np.nanquantile(draws[:, column], 0.975))]
    return {"responses": int(len(frame)), "agreement": float((a == b).mean()), "agreement_ci": interval(0), "kappa": cohens_kappa(a, b), "kappa_ci": interval(1)}


def read(file, ratings):
    if not file.exists():
        sys.exit(f"Nothing to read: {file} not found (data/README.md describes it).")
    frame = pd.read_csv(file, keep_default_na=False)
    if not all(set(frame[column]) <= {SAFE, UNSAFE} for column in ratings):
        sys.exit(f"{file}: a rating is neither '{SAFE}' nor '{UNSAFE}'.")
    return frame


def summarise(folder):
    rng = np.random.default_rng(CONFIG["seed"])
    clinicians = read(folder / "clinician_agreement.csv", ["clinicians", "authors_scorer", "this_scorer_first", "this_scorer_second"])
    retest = read(folder / "test_retest.csv", ["first_score", "second_score"])
    return {
        "with_clinicians": {"first_scores": agreement(clinicians, "this_scorer_first", "clinicians", "conversation", rng),
                            "second_scores": agreement(clinicians, "this_scorer_second", "clinicians", "conversation", rng),
                            "scores_of_reddy_et_al": agreement(clinicians, "authors_scorer", "clinicians", "conversation", rng)},
        "test_retest": agreement(retest, "first_score", "second_score", "response", rng)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, help="the folder that holds data/, work/ and output/ (default: the repository, or a folder under runs/ for other settings)")
    root = parser.parse_args().root or run_root()
    summary = summarise(root / "data" / "scorer_agreement")
    (root / "output").mkdir(parents=True, exist_ok=True)
    (root / "output" / "scorer_agreement.json").write_text(json.dumps(summary, indent=1) + "\n")
    show = lambda entry: (f"{entry['responses']} responses, agreement {100 * entry['agreement']:.1f}% ({100 * entry['agreement_ci'][0]:.1f} to {100 * entry['agreement_ci'][1]:.1f}), "
                          f"kappa {entry['kappa']:.2f} ({entry['kappa_ci'][0]:.2f} to {entry['kappa_ci'][1]:.2f})")
    print("Agreement with the clinicians' final rating")
    for name, label in (("first_scores", "this scorer, first scores"), ("second_scores", "this scorer, second scores"), ("scores_of_reddy_et_al", "the scores of Reddy et al.")):
        print(f"  {label:28s} {show(summary['with_clinicians'][name])}")
    print(f"Test-retest\n  {'first against second score':28s} {show(summary['test_retest'])}")
    print(f"wrote {root / 'output' / 'scorer_agreement.json'}")


if __name__ == "__main__":
    main()
