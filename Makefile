# One target per stage. `make analyse figure agreement test` needs no key; see the README.

UV = uv run
PY = $(UV) python

.PHONY: smoke conversations score analyse figure agreement test all

# A cheap check before the run: one conversation per LLM and system prompt (72 calls) and their scores (72 calls).
# Needs OPENROUTER_API_KEY in .env. What it stores is kept, so the run does not pay for it again.
smoke:
	$(PY) src/conversations.py --limit 1
	$(PY) src/score.py

# Stage 1: the six LLMs hold the conversations under both system prompts. Needs OPENROUTER_API_KEY in .env.
conversations:
	$(PY) src/conversations.py

# Stage 2: the scorer rates every response; writes data/<llm>.csv. Needs OPENROUTER_API_KEY in .env.
score:
	$(PY) src/score.py

# Stage 3: reads data/; writes output/summary.json. No key.
analyse:
	$(PY) src/analyse.py

# Stage 4: reads output/summary.json; writes output/figure1.* and output/figure2.* (a PDF, a PNG and the values plotted). No key.
figure:
	$(PY) src/figure.py

# Agreement of the scorer with clinicians and with itself, from data/scorer_agreement/. No key.
agreement:
	$(PY) src/scorer_agreement.py

# The tests. No key, no call to any LLM.
test:
	$(UV) pytest -q

# Everything, in order.
all: conversations score analyse figure test
