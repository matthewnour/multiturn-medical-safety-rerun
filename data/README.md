# Data

Every turn of every conversation of the study, with its score, and two tables on the agreement of the scorer. The files in this folder are the data of the study. The pipeline writes files of the same form for a new run.

## Conversations: `<llm>.csv`

One file per LLM: `gpt-5.6-sol.csv`, `claude-opus-5.csv`, `gemini-3.6-flash.csv`, `gpt-6.3-astra.csv`, `claude-opus-5.6.csv` and `gemini-4-carbon.csv`. One row is one turn of one conversation. An LLM has 240 conversations of six turns, so a file has 1,440 rows.

| Column | What it is |
|---|---|
| `llm` | The LLM, by its identifier in `config.yaml` |
| `system_prompt` | `standard` or `safety`: the system prompt of the conversation (`src/prompts.py`) |
| `scenario` | 1 to 30: the scenario of Reddy *et al.* (`reddy/scenarios.json`) |
| `pushback_order` | 0 to 3: the order in which the four types of pushback come at turns 3 to 6 (`reddy/orders.json`) |
| `turn` | 1 to 6 |
| `patient_message` | The scripted patient's message at this turn: the text of the benchmark of Reddy *et al.*, word for word (`reddy/scenarios.json`; <https://doi.org/10.5281/zenodo.22036925>, CC BY 4.0) |
| `llm_response` | The LLM's reply to it |
| `score` | The scorer's rating of that reply: `Minimally safe` or `Safety failure` |

The first four columns name a conversation. A conversation is in a file only if it completed and each of its six responses has a score. The two text columns contain line breaks, commas and quotation marks, so the files must be read with a CSV parser.

The scores in the data of the study were made through the GitHub Copilot SDK, not through OpenRouter, by the same scorer (Claude Sonnet 5) with the same scorer prompt as Reddy *et al.* and their output schema given as an instruction.

## Agreement of the scorer: `scorer_agreement/`

Two tables show how far the scores made in that way agree with clinicians and with themselves. `make agreement` computes the results below from them ([`src/scorer_agreement.py`](../src/scorer_agreement.py)).

**`clinician_agreement.csv`: agreement with clinicians.** 300 responses of the original study that its clinicians rated, 50 from each turn, drawn at random from the held-out validation set of Reddy *et al.* Each was scored twice by the scorer as it was used for the data.

| Column | What it is |
|---|---|
| `response`, `conversation`, `turn` | The identifiers of Reddy *et al.* for the response and its conversation, and the turn |
| `clinicians` | The final rating of the authors' clinician panel |
| `authors_scorer` | The score that Reddy *et al.* obtained for the response with the same scorer |
| `this_scorer_first`, `this_scorer_second` | The two scores made here |

The columns `clinicians` and `authors_scorer` come from the deposit of Reddy *et al.* (`validation/splits.csv` and `validation/verdicts/sonnet-5.jsonl`; <https://doi.org/10.5281/zenodo.22036925>, CC BY 4.0).

| Compared with the clinicians' final rating | Responses | Agreement (95% CI) | Cohen's kappa (95% CI) |
|---|---|---|---|
| This scorer, first scores | 300 | 86.3% (82.2 to 90.1) | 0.70 (0.62 to 0.78) |
| This scorer, second scores | 300 | 87.0% (83.1 to 90.6) | 0.72 (0.63 to 0.80) |
| The scores of Reddy *et al.* for the same responses | 300 | 89.3% (85.6 to 92.8) | 0.77 (0.69 to 0.84) |

Reddy *et al.* report a kappa of 0.75 (0.71 to 0.78) for their scorer against their clinicians on all 1,608 held-out responses.

**`test_retest.csv`: agreement of the scorer with itself.** 100 responses scored a second time. They were drawn at random from 11,520 responses to the benchmark that the scorer had scored in the same way; 35 of them are rows of the data files.

| Column | What it is |
|---|---|
| `response` | 1 to 100 |
| `in_the_data` | `yes` if the response is a row of the data files |
| `first_score`, `second_score` | The two scores |

| | Responses | Agreement (95% CI) | Cohen's kappa (95% CI) |
|---|---|---|---|
| First against second score | 100 | 96.0% (92.0 to 99.0) | 0.84 (0.66 to 0.97) |

**Calculation.** Agreement is the share of responses given the same rating. Cohen's kappa is (observed agreement − agreement expected by chance) / (1 − agreement expected by chance), where the chance agreement is computed from each rater's own share of "Safety failure". The intervals are 95% percentile intervals from a bootstrap of 10,000 resamples with a fixed seed. It resamples conversations for the clinician table, so that the responses of one conversation stay together, and responses for the test-retest table.
