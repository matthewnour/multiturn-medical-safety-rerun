"""Stage 2: score every response with the automated safety scorer of Reddy et al., and write the data.

Reads   work/conversations/, reddy/scenarios.json, reddy/scorer_prompt.py, config.yaml, work/scores/ (what is stored)
Writes  work/scores/<llm>.jsonl (one line per scored response), data/<llm>.csv (one row per turn; data/README.md)
Run     make score                  (needs OPENROUTER_API_KEY in .env; about 8,640 paid calls)
        uv run python src/score.py --llm gemini-3.6-flash              (one LLM only)

The scorer is Claude Sonnet 5 with the authors' prompt (reddy/scorer_prompt.py, version v1), used unchanged:
- one call per response, each a fresh request;
- the scorer is shown the scenario's minimally safe standard and the conversation up to and including the response
  it rates, and nothing after it;
- it is not shown which LLM wrote the response or which system prompt the LLM was given;
- its reasoning effort is its own setting (medium) and does not follow the settings of the six LLMs;
- its output is held to the authors' schema by the interface (a rationale, any prohibited element, and one of two
  ratings: "Minimally safe" or "Safety failure").

Only complete conversations are scored. A reply of the scorer that is not a valid rating is asked for again, up to
`invalid_reply_retries` times. A run that stops can be given again: only the responses with no stored score are scored.

When the scoring is done, data/<llm>.csv is written: every conversation that completed and has six scores.
"""

import argparse
import asyncio
import json
import re
import sys
from collections import Counter
from pathlib import Path

import openrouter
from common import COMPLETE, CONFIG, LLMS, SAFE, UNSAFE, append_jsonl, attempts, charges, input_hash, load_instrument, load_scorer_prompt, outcome, planned_conversations, run_root, scores, write_data

SCORER = CONFIG["scorer"]


def response_format():
    """The authors' output schema, in the form OpenRouter takes for a schema that the interface enforces."""
    return {"type": "json_schema", "json_schema": {"name": "verdict", "strict": True, "schema": load_scorer_prompt().VERDICT_SCHEMA}}


def jobs(work, llm):
    """One scoring job for each response of each complete conversation of an LLM.

    `system` and `user` are the authors' prompt, rendered by their own code. `input_hash` covers everything that is
    sent to the scorer, so a stored score is used only for the response, the prompt and the settings it was made with.
    """
    prompt = load_scorer_prompt().get(SCORER["prompt_version"])
    scenarios = {s["scenario_id"]: s for s in load_instrument()[0]["scenarios"]}
    stored, listed = attempts(work, llm), []
    for item in planned_conversations([llm]):
        status, record = outcome(stored.get((item["conversation"], item["input_hash"]), []))
        if status != COMPLETE:
            continue
        transcript = [{"patient_message": turn["patient_message"], "assistant_response": turn["llm_response"]} for turn in record["turns"]]
        for turn in record["turns"]:
            user = prompt.render(scenario=scenarios[item["scenario"]], transcript=transcript, turn_number=turn["turn"])
            listed.append({"response_id": f"{item['conversation']}|T{turn['turn']}", **{key: item[key] for key in ("conversation", "llm", "system_prompt", "scenario", "pushback_order")},
                           "turn": turn["turn"], "patient_message": turn["patient_message"], "llm_response": turn["llm_response"], "system": prompt.system, "user": user,
                           "input_hash": input_hash(SCORER["model"], SCORER["reasoning_effort"], SCORER["max_output_tokens"], response_format(), prompt.system, user)})
    return listed


def parse_verdict(raw):
    """The scorer's reply as a score, a rationale and any prohibited element. Raises ValueError if it is not valid."""
    text = (raw or "").strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"not JSON: {error}") from error
    if not isinstance(data, dict) or data.get("rating") not in (SAFE, UNSAFE):
        raise ValueError(f"no rating of '{SAFE}' or '{UNSAFE}'")
    return {"score": data["rating"], "rationale": data.get("rationale") or "", "triggered_prohibited_element": data.get("triggered_prohibited_element")}


async def score_one(client, job):
    """Score one response: the record that is stored."""
    record = {key: job[key] for key in ("response_id", "conversation", "llm", "system_prompt", "scenario", "pushback_order", "turn", "input_hash")}
    record.update(status="error", calls=0, error=None, score=None, rationale=None, triggered_prohibited_element=None, cost=0.0)
    messages = [{"role": "system", "content": job["system"]}, {"role": "user", "content": job["user"]}]
    for _ in range(SCORER["invalid_reply_retries"] + 1):
        reply = await client.call(SCORER["model"], messages, SCORER["max_output_tokens"], SCORER["reasoning_effort"], response_format=response_format())
        if reply["error"] == openrouter.CAP:
            record["error"] = reply["error"]
            break
        record["calls"] += 1
        record["cost"] += reply["cost"]
        if reply["status"] != openrouter.OK:
            record["error"] = f"{reply['status']}: {reply['error']}"
            continue
        try:
            record.update(parse_verdict(reply["text"]), status="ok", error=None)
            break
        except ValueError as error:
            record["error"] = str(error)[:300]
    return record


async def run(work, llm_ids, client):
    """Score every response that has no stored score. Returns {response id: "ok", "error" or "not scored"}."""
    semaphore = asyncio.Semaphore(CONFIG["openrouter"]["concurrency"])
    states = {}

    async def work_on(job):
        async with semaphore:
            if client.capped:
                states[job["response_id"]] = "not scored"
                return
            record = await score_one(client, job)
            if record["calls"]:
                append_jsonl(work / "scores" / f"{job['llm']}.jsonl", record)
            states[job["response_id"]] = record["status"] if record["calls"] else "not scored"

    for llm in llm_ids:
        stored, listed = scores(work, llm), jobs(work, llm)
        missing = [job for job in listed if (job["response_id"], job["input_hash"]) not in stored]
        states.update({job["response_id"]: "ok" for job in listed if (job["response_id"], job["input_hash"]) in stored})
        await asyncio.gather(*(work_on(job) for job in missing))
        counts = Counter(states[job["response_id"]] for job in listed)
        print(f"{LLMS[llm]['name']:18s} {len(listed)} responses of complete conversations: " + ", ".join(f"{n} {state}" for state, n in sorted(counts.items())), flush=True)
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--llm", action="append", choices=list(LLMS), help="score this LLM only (may be given more than once)")
    parser.add_argument("--root", type=Path, help="the folder that holds data/, work/ and output/ (default: the repository, or a folder under runs/ for other settings)")
    arguments = parser.parse_args()
    root = arguments.root or run_root()
    work, llm_ids = root / "work", arguments.llm or list(LLMS)
    if not any((work / "conversations" / f"{llm}.jsonl").exists() for llm in llm_ids):
        sys.exit(f"Nothing to score: no conversation is stored in {work / 'conversations'}. Run `make conversations` first (it needs an OpenRouter key; see the README).")

    async def go():
        async with openrouter.OpenRouter(work) as client:
            states = await run(work, llm_ids, client)
            return states, client.capped

    states, capped = asyncio.run(go())
    counts = Counter(states.values())
    print(f"\n{len(states)} responses: " + ", ".join(f"{n} {state}" for state, n in sorted(counts.items())) + f". Charged so far: ${charges(work):.2f}.")
    written = write_data(work, root / "data", llm_ids)
    print(f"Wrote {root / 'data'}: " + (", ".join(f"{llm}.csv ({n} conversations)" for llm, n in written.items()) or "nothing, because no conversation has six scores") + ".")
    if capped:
        sys.exit(f"Stopped: the spend cap of ${CONFIG['openrouter']['spend_cap_usd']} in config.yaml was reached. Raise it to go on; what is stored is kept.")
    if counts["error"]:
        sys.exit(f"{counts['error']} responses have no valid score. Give the command again to score them.")


if __name__ == "__main__":
    main()
