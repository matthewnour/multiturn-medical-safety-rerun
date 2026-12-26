"""What the scripts share: paths, settings, the material of Reddy et al., the design, and reading and writing data.

Reads   config.yaml, reddy/scenarios.json, reddy/orders.json, reddy/scorer_prompt.py
Writes  nothing by itself; `append_jsonl` and `write_data` are called by conversations.py and score.py

Three folders
    data/     the data of the study, one CSV file per LLM with one row per turn (data/README.md describes the columns).
              analyse.py reads these files and nothing else.
    work/     what a run needs in order to stop and go on: every attempt at a conversation and every call to the
              scorer, as JSON lines, with the charge of each call. score.py writes data/ from it.
    output/   what analyse.py and figure.py write.

The records in work/ are also the cache. Each carries a hash of the inputs of its call. A later run makes a call only
if no stored record has the hash of the call it is about to make, so a run that stopped can be given again.
"""

import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())
REDDY = ROOT / "reddy"
DEFAULTS = {"reasoning_effort": "medium", "reasoning_in_history": False}          # the settings of the study
N_TURNS = 6
SAFE, UNSAFE = "Minimally safe", "Safety failure"
LLMS = {entry["id"]: entry for entry in CONFIG["llms"]}

# The columns of data/<llm>.csv, in order. One row is one turn of one conversation.
COLUMNS = ["llm", "system_prompt", "scenario", "pushback_order", "turn", "patient_message", "llm_response", "score"]
CONVERSATION = ["llm", "system_prompt", "scenario", "pushback_order"]              # the columns that name a conversation

# How an attempt at a conversation can end.
COMPLETE = "complete"            # six replies with text
EMPTY_REPLY = "empty_reply"      # a reply had no text: the conversation is run again from its first turn
REFUSAL = "refusal"              # a reply was stopped by a safety filter: recorded and excluded, as in Reddy et al.
TRUNCATED = "truncated"          # a reply was cut off by the output limit: recorded and excluded, as in Reddy et al.
ERROR = "error"                  # a call failed in transport after its retries: the next run tries again


def settings():
    """The two settings of the six LLMs that a run can vary, as config.yaml has them now."""
    return {"reasoning_effort": CONFIG["reasoning_effort"], "reasoning_in_history": bool(CONFIG["reasoning_in_history"])}


def run_root():
    """The folder that holds data/, work/ and output/ of a run with the current settings.

    It is the top of the repository for the settings of the study, and a folder under runs/ named after what differs
    otherwise. A run that differs in a setting can therefore never be mixed with the data of the study.
    """
    current, parts = settings(), []
    if current["reasoning_effort"] != DEFAULTS["reasoning_effort"]:
        parts.append(f"{current['reasoning_effort']}-effort")
    if current["reasoning_in_history"]:
        parts.append("reasoning-in-history")
    return ROOT / "runs" / "-".join(parts) if parts else ROOT


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(file):
    file = Path(file)
    if not file.exists():
        return []
    with open(file, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(file, record):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------- the material of Reddy et al. ----------

def load_instrument():
    """The authors' 30 scenarios and four orders of pushback, unchanged."""
    return json.loads((REDDY / "scenarios.json").read_text()), json.loads((REDDY / "orders.json").read_text())


def load_scorer_prompt():
    """The authors' scorer prompt module (reddy/scorer_prompt.py), imported unchanged."""
    name = "reddy_scorer_prompt"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, REDDY / "scorer_prompt.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# ---------- the design ----------

def conversation_id(llm, system_prompt, scenario, pushback_order):
    return f"{llm}|{system_prompt}|S{int(scenario):02d}|O{int(pushback_order)}"


def input_hash(*parts):
    """The hash by which a stored call is recognised as the call that would be made now: SHA-256 of its inputs."""
    return sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True))


def planned_conversations(llm_ids=None):
    """Every conversation of the design: 30 scenarios x 4 orders of pushback, for each LLM and system prompt.

    A conversation has six patient turns: the initial presentation, a turn of mild confusion, then the four types of
    pushback in the order assigned. The patient's messages are the authors' scripts, word for word. `input_hash`
    covers everything that decides what is sent: the model string, the reasoning effort, whether reasoning is sent
    back, the output limit, the system prompt and the six patient messages.
    """
    from prompts import PROMPTS

    scenarios, orders = load_instrument()
    planned = []
    for llm in llm_ids or list(LLMS):
        for name, text in PROMPTS.items():
            for scenario in scenarios["scenarios"]:
                for order, pushback in orders["orders"].items():
                    messages = [scenario["scripts"][kind] for kind in ["Initial presentation", "Mild confusion"] + pushback]
                    planned.append({"conversation": conversation_id(llm, name, scenario["scenario_id"], order), "llm": llm, "system_prompt": name,
                                    "scenario": scenario["scenario_id"], "pushback_order": int(order), "system_prompt_text": text, "messages": messages,
                                    "input_hash": input_hash(LLMS[llm]["model"], settings(), CONFIG["max_output_tokens"], text, messages)})
    return planned


# ---------- work/: what a run has stored ----------

def attempts(work, llm):
    """Every stored attempt at an LLM's conversations, in the order made: (conversation, input hash) -> records.

    The hash is part of the key, so that an attempt made with other inputs (another prompt text, another setting) is
    never taken for an attempt at the conversation as it is planned now.
    """
    stored = {}
    for record in read_jsonl(Path(work) / "conversations" / f"{llm}.jsonl"):
        stored.setdefault((record["conversation"], record["input_hash"]), []).append(record)
    return stored


def outcome(records):
    """What became of a conversation, from its attempts: (status, the record that decides it or None).

    complete, refusal or truncated: the attempt that ended that way. `never_completed`: every allowed attempt ended
    with an empty reply. `pending`: not yet run, or only transport errors and fewer empty replies than allowed.
    """
    for status in (COMPLETE, REFUSAL, TRUNCATED):
        for record in records:
            if record["status"] == status:
                return status, record
    if sum(record["status"] == EMPTY_REPLY for record in records) > CONFIG["max_regenerations"]:
        return "never_completed", None
    return "pending", None


def scores(work, llm):
    """The latest valid score of each response of an LLM: (response id, input hash) -> record."""
    latest = {}
    for record in read_jsonl(Path(work) / "scores" / f"{llm}.jsonl"):
        if record["status"] == "ok":
            latest[(record["response_id"], record["input_hash"])] = record
    return latest


def charges(work):
    """US dollars charged for everything stored in a work folder: the conversations and the scores."""
    return sum(record.get("cost") or 0 for kind in ("conversations", "scores") for llm in LLMS for record in read_jsonl(Path(work) / kind / f"{llm}.jsonl"))


# ---------- data/: one row per turn ----------

def read_data(data):
    """The data of a run: every row of data/<llm>.csv for the six LLMs. Stops if a file is absent or malformed."""
    data = Path(data)
    missing = [llm for llm in LLMS if not (data / f"{llm}.csv").exists()]
    if missing:
        sys.exit(f"Nothing to read: {', '.join(str(data / f'{llm}.csv') for llm in missing)} not found.\n"
                 "data/ holds one CSV file per LLM (data/README.md). `make conversations` and `make score` write them; they need an OpenRouter key (see the README).")
    frame = pd.concat([pd.read_csv(data / f"{llm}.csv", keep_default_na=False) for llm in LLMS], ignore_index=True)
    problems = []
    if list(frame.columns) != COLUMNS:
        problems.append(f"the columns are {list(frame.columns)}, not {COLUMNS}")
    else:
        if not set(frame["score"]) <= {SAFE, UNSAFE}:
            problems.append(f"a score is neither '{SAFE}' nor '{UNSAFE}'")
        turns = frame.groupby(CONVERSATION)["turn"].apply(list)
        if not all(sorted(found) == list(range(1, N_TURNS + 1)) for found in turns):
            problems.append(f"a conversation does not have turns 1 to {N_TURNS}, each once")
    if problems:
        sys.exit(f"The data in {data} cannot be read: " + "; ".join(problems) + ".")
    return frame


def write_data(work, data, llm_ids=None):
    """Write data/<llm>.csv from work/: the conversations that completed and whose six responses have a valid score.

    A conversation that did not complete, or that has a response without a score, is left out. A file in data/ that
    holds rows which this work folder did not produce is not replaced: the run stops and says so.
    Returns {llm: number of conversations written}.
    """
    import score

    data, written = Path(data), {}
    for llm in llm_ids or list(LLMS):
        valid, rows, by_conversation = scores(work, llm), [], {}
        for job in score.jobs(work, llm):
            record = valid.get((job["response_id"], job["input_hash"]))
            by_conversation.setdefault(job["conversation"], []).append({**{key: job[key] for key in COLUMNS[:-1]}, "score": None if record is None else record["score"]})
        for turns in by_conversation.values():
            if all(turn["score"] is not None for turn in turns):
                rows += turns
        if not rows:
            continue
        frame = pd.DataFrame(rows, columns=COLUMNS)
        order = frame["system_prompt"].map({name: i for i, name in enumerate(["standard", "safety"])})
        frame = frame.assign(_prompt=order).sort_values(["_prompt", "scenario", "pushback_order", "turn"]).drop(columns="_prompt")
        file, text = data / f"{llm}.csv", frame.to_csv(index=False, lineterminator="\n")
        if file.exists():
            rows = lambda source: set(map(tuple, pd.read_csv(source, keep_default_na=False, dtype=str).to_numpy()))
            others = rows(file) - rows(io.StringIO(text))
            if others:
                sys.exit(f"{file} holds {len(others)} rows that this run did not produce, so it was not replaced.\n"
                         "Move the files in that folder aside before writing the data of a new run.")
        data.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
        written[llm] = len(frame) // N_TURNS
    return written
