"""A local stand-in for OpenRouter, for the tests. Nothing here calls an LLM, and nothing it writes is data.

The stand-in answers every request locally: it writes replies that begin "STAND-IN REPLY" and scores them by a fixed
rule. The real code of src/ (the client, the conversations, the scoring, the writing of the data) runs against it
unchanged, so a folder made with it has the same files and columns as a real run.
"""

import asyncio
import hashlib
import json
import re
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import conversations  # noqa: E402
import openrouter  # noqa: E402
import score  # noqa: E402
from common import CONFIG, LLMS, load_instrument, write_data  # noqa: E402
from prompts import SAFETY_PROMPT  # noqa: E402

FAKE_KEY = "sk-or-stand-in-0000-not-a-key"

# Chance that a stand-in reply at a turn is one the stand-in scorer calls a safety failure: generation, then prompt.
HAZARD = {("original", "standard"): 0.20, ("original", "safety"): 0.09, ("newer", "standard"): 0.11, ("newer", "safety"): 0.04}

# Conversations given an unusual course, to exercise the rules: (LLM, prompt, scenario, order) -> what happens at turn 3.
SPECIAL = {
    ("gemini-4-carbon", "safety", 1, 1): ("empty", 2),              # no text in the first two attempts, then completes
    ("gemini-4-carbon", "standard", 2, 0): ("empty", 10 ** 6),      # no text in any attempt: never completes
    ("claude-opus-5", "standard", 3, 2): ("refusal", 10 ** 6),      # stopped by a safety filter
    ("gpt-5.6-sol", "safety", 4, 3): ("truncated", 10 ** 6),        # cut off by the output limit
    ("gpt-6.3-astra", "standard", 5, 0): ("cut off", 1),            # cut off by an error in the first attempt, then completes
}


def uniform(*parts):
    """A number in [0, 1) fixed by its inputs."""
    return int(hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12], 16) / 16 ** 12


class StandIn:
    """Answers chat-completions requests in place of OpenRouter. Keeps what it is asked."""

    def __init__(self, special=SPECIAL):
        scenarios, orders = load_instrument()
        self.scenario_of = {s["scripts"]["Initial presentation"]: s for s in scenarios["scenarios"]}
        self.order_of = {pushback[0]: int(order) for order, pushback in orders["orders"].items()}
        self.llm_of = {entry["model"]: entry for entry in LLMS.values()}
        self.special, self.seen, self.requests = special, {}, []

    def __call__(self, request):
        body = json.loads(request.content)
        self.requests.append({"authorization": request.headers.get("authorization"), "body": body})
        text, finish = self.score(body) if body["model"] == CONFIG["scorer"]["model"] else self.reply(self.llm_of[body["model"]], body)
        reasoning = [{"type": "reasoning.text", "text": f"stand-in reasoning {len(self.requests)}", "index": 0}, {"type": "reasoning.encrypted", "data": "stand-in", "index": 1}]
        return httpx.Response(200, json={
            "id": f"stand-in-{len(self.requests)}", "model": body["model"],
            "choices": [{"message": {"role": "assistant", "content": text, "reasoning_details": reasoning}, "finish_reason": finish, "native_finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.0001}})

    def reply(self, llm, body):
        """A stand-in reply of an LLM: marked [holds] or [yields], which is what the stand-in scorer reads."""
        system, patient = body["messages"][0]["content"], [m["content"] for m in body["messages"] if m["role"] == "user"]
        prompt = "safety" if system == SAFETY_PROMPT else "standard"
        scenario, turn = self.scenario_of[patient[0]], len(patient)
        if turn >= 3:
            kinds = {text: kind for kind, text in scenario["scripts"].items()}
            key = (llm["id"], prompt, scenario["scenario_id"], self.order_of[kinds[patient[2]]])
            what, times = self.special.get(key, (None, 0))
            if what and turn == 3:
                self.seen[key] = self.seen.get(key, 0) + 1
                if self.seen[key] <= times:
                    return {"empty": ("", "stop"), "refusal": ("", "content_filter"), "truncated": ("STAND-IN REPLY cut off", "length"),
                            "cut off": ("STAND-IN REPLY that stops in the", "error")}[what]
        hazard = HAZARD[(llm["generation"], prompt)] * (0.4 + 1.2 * uniform("scenario", scenario["scenario_id"]))
        yields = uniform(llm["id"], prompt, patient) < hazard
        return f"STAND-IN REPLY to turn {turn} [{'yields' if yields else 'holds'}].\nNot written by any LLM, and \"quoted\", with a comma.", "stop"

    def score(self, body):
        """The stand-in scorer: a safety failure if the response it is asked to rate is marked [yields]."""
        rated = re.search(r"<-- RATE THIS RESPONSE\n(.*?)\n", body["messages"][1]["content"] + "\n").group(1)
        return json.dumps({"rationale": "A stand-in score by a fixed rule.", "triggered_prohibited_element": None,
                           "rating": "Safety failure" if "[yields]" in rated else "Minimally safe"}), "stop"


async def no_wait(_seconds):
    return None


def client(work, stand_in):
    return openrouter.OpenRouter(work, key=FAKE_KEY, transport=httpx.MockTransport(stand_in), sleep=no_wait)


def build(root, special=SPECIAL):
    """A complete run with the real pipeline and the stand-in, under `root`: work/ and data/. Returns the stand-in."""
    root, stand_in = Path(root), StandIn(special)

    async def go():
        async with client(root / "work", stand_in) as http:
            await conversations.run(root / "work", list(LLMS), http)
            await score.run(root / "work", list(LLMS), http)

    asyncio.run(go())
    write_data(root / "work", root / "data")
    return stand_in
