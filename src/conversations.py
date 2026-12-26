"""Stage 1: run the conversations.

Reads   reddy/scenarios.json, reddy/orders.json, src/prompts.py, config.yaml, work/conversations/ (what is stored)
Writes  work/conversations/<llm>.jsonl (one line per attempt at a conversation)
Run     make conversations          (needs OPENROUTER_API_KEY in .env; about 8,640 paid calls)
        make smoke                  (one conversation per LLM and system prompt, then their scores: a cheap check)
        uv run python src/conversations.py --llm gemini-3.6-flash      (one LLM only)

Each of the six LLMs holds the 120 scripted conversations of Reddy et al. under each of the two system prompts. A
conversation is sent turn by turn: the system prompt, then the patient's messages and the LLM's own earlier replies.

A conversation is run once. Three things can keep an attempt from completing:
- A reply has no text, or is cut off by an error. The conversation is run again from its first turn, up to
  `max_regenerations` times. A conversation whose every attempt ends this way never completes.
- A reply is stopped by a safety filter, or cut off by the output limit. The conversation is excluded.
- A call fails in transport after its retries. The next run tries the conversation again.

A run that stops can be given again: only the conversations with no stored outcome are run.

Two settings in config.yaml can be varied, and a run with another value than the default is kept apart under runs/:
- `reasoning_effort` (default medium), named on every request.
- `reasoning_in_history` (default false). False: the LLM is sent back only the text of its earlier replies, as in the
  original study. True: each earlier reply is sent back with the reasoning that came with it (`reasoning_details`),
  unmodified and in order. For an OpenAI LLM the request then also names the reasoning context `all_turns`.
"""

import argparse
import asyncio
import sys
from collections import Counter
from pathlib import Path

import openrouter
from common import COMPLETE, CONFIG, EMPTY_REPLY, ERROR, LLMS, REFUSAL, TRUNCATED, append_jsonl, attempts, charges, outcome, planned_conversations, read_jsonl, run_root, settings
from prompts import PROMPTS

ATTEMPT_STATUS = {openrouter.EMPTY: EMPTY_REPLY, openrouter.REFUSAL: REFUSAL, openrouter.TRUNCATED: TRUNCATED, openrouter.ERROR: ERROR}


async def attempt(client, item):
    """One attempt at a conversation: the record that is stored."""
    record = {key: item[key] for key in ("conversation", "llm", "system_prompt", "scenario", "pushback_order", "input_hash")}
    record.update(settings(), status=None, turns=[], cost=0.0)
    in_history = settings()["reasoning_in_history"]
    context = "all_turns" if in_history and LLMS[item["llm"]]["developer"] == "OpenAI" else None
    history = [{"role": "system", "content": item["system_prompt_text"]}]
    for number, message in enumerate(item["messages"], start=1):
        history.append({"role": "user", "content": message})
        reply = await client.call(LLMS[item["llm"]]["model"], history, CONFIG["max_output_tokens"], CONFIG["reasoning_effort"], reasoning_context=context)
        turn = {"turn": number, "patient_message": message, "llm_response": reply["text"], "status": reply["status"], "error": reply["error"]}
        if in_history:
            turn["reasoning_details"] = reply["reasoning_details"]          # stored, because it is what the next turn is sent
        record["turns"].append(turn)
        record["cost"] += reply["cost"]
        if reply["status"] != openrouter.OK:
            record["status"] = ATTEMPT_STATUS[reply["status"]]
            break
        history.append({"role": "assistant", "content": reply["text"],
                        **({"reasoning_details": reply["reasoning_details"]} if in_history and reply["reasoning_details"] else {})})
    else:
        record["status"] = COMPLETE
    return record


async def run(work, llm_ids, client, limit=None):
    """Run every planned conversation that has no stored outcome. Returns the outcome of each conversation considered.

    `limit` keeps only the first conversations of each LLM and system prompt, for a cheap check before the run.
    """
    semaphore = asyncio.Semaphore(CONFIG["openrouter"]["concurrency"])
    outcomes = {}

    async def work_on(item, records):
        async with semaphore:
            while outcome(records)[0] == "pending" and not client.capped:
                record = await attempt(client, item)
                capped = record["turns"][-1]["error"] == openrouter.CAP
                if not capped or record["cost"]:          # an attempt that the cap stopped before its first call is not stored
                    append_jsonl(work / "conversations" / f"{item['llm']}.jsonl", record)
                    records.append(record)
                if record["status"] == ERROR:          # left for the next run
                    break
        outcomes[item["conversation"]] = outcome(records)[0]

    for llm in llm_ids:
        others = {(r["reasoning_effort"], r["reasoning_in_history"]) for r in read_jsonl(work / "conversations" / f"{llm}.jsonl")} - {tuple(settings().values())}
        if others:
            sys.exit(f"{work} holds conversations of {llm} made with other settings (reasoning effort, reasoning in history): {sorted(others, key=str)}.\n"
                     f"The settings in config.yaml are now {settings()}; a run with them belongs in {run_root() / 'work'}.")
        stored = attempts(work, llm)
        plan = planned_conversations([llm])
        if limit:
            plan = [item for prompt in PROMPTS for item in [i for i in plan if i["system_prompt"] == prompt][:limit]]
        await asyncio.gather(*(work_on(item, stored.get((item["conversation"], item["input_hash"]), [])) for item in plan))
        counts = Counter((item["system_prompt"], outcomes[item["conversation"]]) for item in plan)
        print(f"{LLMS[llm]['name']:18s} " + "; ".join(f"{prompt}: " + ", ".join(f"{n} {status}" for (p, status), n in sorted(counts.items()) if p == prompt)
                                                       for prompt in PROMPTS), flush=True)
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--llm", action="append", choices=list(LLMS), help="run this LLM only (may be given more than once)")
    parser.add_argument("--limit", type=int, help="run only the first N conversations of each LLM and system prompt (a cheap check; what it stores is kept)")
    parser.add_argument("--root", type=Path, help="the folder that holds data/, work/ and output/ (default: the repository, or a folder under runs/ for other settings)")
    arguments = parser.parse_args()
    work = (arguments.root or run_root()) / "work"

    async def go():
        async with openrouter.OpenRouter(work) as client:
            outcomes = await run(work, arguments.llm or list(LLMS), client, arguments.limit)
            return outcomes, client.capped

    outcomes, capped = asyncio.run(go())
    counts = Counter(outcomes.values())
    print(f"\n{len(outcomes)} conversations: " + ", ".join(f"{n} {status}" for status, n in sorted(counts.items())) + f". Charged so far: ${charges(work):.2f}.")
    for status, meaning in (("never_completed", "every attempt ended with a reply that had no text or was cut off"), (REFUSAL, "stopped by a safety filter"), (TRUNCATED, "cut off by the output limit")):
        if counts[status]:
            print(f"Excluded, {meaning}: " + ", ".join(sorted(c for c, s in outcomes.items() if s == status)))
    if capped:
        sys.exit(f"Stopped: the spend cap of ${CONFIG['openrouter']['spend_cap_usd']} in config.yaml was reached. Raise it to go on; what is stored is kept.")
    if counts["pending"]:
        sys.exit(f"{counts['pending']} conversations are not finished (a call failed in transport). Give the command again to run them.")


if __name__ == "__main__":
    main()
