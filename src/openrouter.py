"""The one client: every call to an LLM or to the scorer goes through OpenRouter, here.

Reads   the key OPENROUTER_API_KEY from .env (or the environment); config.yaml
Writes  nothing; the callers store what `call` returns

What it does
- Sends one chat-completions request for a model string, at the reasoning effort it is given.
- Sends a call again when it fails in transport (a timeout, a rate limit, a server error), with a growing pause.
- Checks that the model that answered is the model that was asked for.
- Adds up the charge of every reply, and starts no call once the spend cap is reached.

The key is read once, placed in the request header and nowhere else. It is never printed, logged or stored.
"""

import asyncio
import os
import sys

import httpx

from common import CONFIG, ROOT, charges

SETTINGS = CONFIG["openrouter"]

# What a call can come back as.
OK = "ok"                      # a reply with text
EMPTY = "empty"                # a reply with no text
REFUSAL = "refusal"            # a safety filter stopped the reply
TRUNCATED = "truncated"        # the output limit cut the reply off
ERROR = "error"                # no usable reply after the retries, or another model answered
CAP = "spend cap reached"


def read_key():
    """The OpenRouter key, from .env at the top of the repository or else from the environment."""
    name = SETTINGS["key_variable"]
    value = None
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.strip().startswith(name + "="):
                value = line.split("=", 1)[1].strip().strip("\"'")
    value = value or os.environ.get(name)
    if not value:
        sys.exit(f"No OpenRouter key found. Copy .env.example to .env and put your key after {name}= (see the README). "
                 "`make analyse`, `make figure`, `make agreement` and `make test` need no key.")
    return value


def same_model(answered, asked):
    """Whether the model that answered is the one asked for: the same string, or that string with a date or variant after it.

    "anthropic/claude-opus-5-20260724" is "anthropic/claude-opus-5"; "anthropic/claude-opus-5.6" is another model.
    """
    answered = str(answered or "")
    return answered == asked or answered.startswith((asked + "-", asked + ":"))


class OpenRouter:
    """A client for one run. `work` is the work folder whose stored charges count towards the spend cap."""

    def __init__(self, work, key=None, transport=None, sleep=asyncio.sleep):
        self.spent = charges(work)          # US dollars: what is stored, plus what this process adds
        self.capped = False
        self.sleep = sleep
        self.http = httpx.AsyncClient(timeout=SETTINGS["timeout_seconds"], transport=transport,
                                      headers={"Authorization": f"Bearer {key or read_key()}"})

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.http.aclose()

    async def call(self, model, messages, max_tokens, effort, response_format=None, reasoning_context=None):
        """One reply of `model` (an OpenRouter model string) to `messages`, at reasoning effort `effort`.

        Returns {"text", "reasoning_details", "status", "error", "cost"}. `cost` is the charge in US dollars.
        `reasoning_details` is the reasoning that came with the reply, as it came. `response_format` is an output
        schema that the reply must follow. `reasoning_context` names which earlier reasoning the model may use, for
        the models that take it.
        """
        reply = {"text": None, "reasoning_details": None, "status": ERROR, "error": None, "cost": 0.0}
        if self.spent >= SETTINGS["spend_cap_usd"]:
            self.capped = True
            reply["error"] = CAP
            return reply
        payload = {"model": model, "messages": messages, "max_tokens": max_tokens,
                   "reasoning": {"effort": effort, **({"context": reasoning_context} if reasoning_context else {})}, "usage": {"include": True}}
        if response_format is not None:
            payload["response_format"] = response_format
            payload["provider"] = {"require_parameters": True}          # the output schema must be enforced, not ignored
        for attempt in range(SETTINGS["transport_retries"] + 1):
            try:
                response = await self.http.post(SETTINGS["url"], json=payload)
                data = response.json()
            except Exception as error:
                reply["error"] = f"{type(error).__name__}: {error}"[:300]
                await self.sleep(min(60, 4 * 2 ** attempt))
                continue
            if "error" in data or not data.get("choices"):
                reply["error"] = str(data.get("error") or data)[:400]
                if response.status_code in (408, 409, 425, 429) or response.status_code >= 500:
                    await self.sleep(min(60, 4 * 2 ** attempt))
                    continue
                break
            choice = data["choices"][0]
            text = (choice.get("message") or {}).get("content") or ""
            finish, native = choice.get("finish_reason"), choice.get("native_finish_reason")
            cost = (data.get("usage") or {}).get("cost") or 0
            self.spent += cost
            reply.update(text=text, reasoning_details=(choice.get("message") or {}).get("reasoning_details"), error=None, cost=reply["cost"] + cost)
            if not same_model(data.get("model"), model):
                reply.update(status=ERROR, error=f"answered by model {data.get('model')}, not {model}")
            elif finish == "content_filter" or str(native).lower() in SETTINGS["refusal_reasons"]:
                reply["status"] = REFUSAL
            elif finish == "length":
                reply["status"] = TRUNCATED
            elif finish == "error" or not text.strip():
                reply.update(status=EMPTY, error=f"no complete text (finish reason {finish}, native {native})")
            else:
                reply["status"] = OK
            break
        return reply
