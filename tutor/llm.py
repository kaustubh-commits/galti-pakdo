"""One small wrapper around the vision LLM, so the provider can be swapped with an env var.

Every response is cached on disk (keyed by prompt + image). That saves free-tier quota
while developing and lets the demo replay reliably (DEMO_MODE=1 never calls the API
for anything it has already seen).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()  # gemini | openai | anthropic
MODELS = {
    "gemini": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    "openai": os.getenv("OPENAI_MODEL", "gpt-4o"),
    "anthropic": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
}
CACHE_DIR = Path(os.getenv("CACHE_DIR", Path(__file__).resolve().parent.parent / "cache"))
DEMO_MODE = os.getenv("DEMO_MODE", "0") == "1"


class LLMError(RuntimeError):
    pass


def _key(prompt: str, image: bytes | None, temperature: float) -> str:
    h = hashlib.sha256()
    h.update(f"{PROVIDER}|{MODELS[PROVIDER]}|{temperature}|{prompt}".encode())
    if image:
        h.update(image)
    return h.hexdigest()[:24]


def _call(prompt: str, image: bytes | None, temperature: float) -> str:
    model = MODELS[PROVIDER]
    if PROVIDER == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        parts = [types.Part.from_bytes(data=image, mime_type="image/jpeg")] if image else []
        resp = client.models.generate_content(
            model=model,
            contents=parts + [prompt],
            config=types.GenerateContentConfig(
                temperature=temperature, response_mime_type="application/json"
            ),
        )
        return resp.text

    if PROVIDER == "openai":
        from openai import OpenAI

        content = [{"type": "text", "text": prompt}]
        if image:
            b64 = base64.b64encode(image).decode()
            content.insert(0, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        resp = OpenAI().chat.completions.create(
            model=model,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": content}],
        )
        return resp.choices[0].message.content

    if PROVIDER == "anthropic":
        import anthropic

        content = [{"type": "text", "text": prompt + "\n\nReply with JSON only."}]
        if image:
            b64 = base64.b64encode(image).decode()
            content.insert(0, {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}})
        resp = anthropic.Anthropic().messages.create(
            model=model, max_tokens=4000, temperature=temperature,
            messages=[{"role": "user", "content": content}],
        )
        return resp.content[0].text

    raise LLMError(f"Unknown LLM_PROVIDER: {PROVIDER}")


def _parse_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)  # tolerate ```json fences
    if not m:
        raise LLMError(f"Model did not return JSON: {text[:200]}")
    return json.loads(m.group(0))


def ask_json(prompt: str, image: bytes | None = None, temperature: float = 0.2) -> dict:
    """Send a prompt (+ optional JPEG) and get a JSON object back, with disk caching."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{_key(prompt, image, temperature)}.json"
    if path.exists():
        return json.loads(path.read_text())
    if DEMO_MODE:
        raise LLMError("DEMO_MODE is on and this request is not cached. Turn DEMO_MODE off to call the API.")
    last_err = None
    for _ in range(2):  # one retry for malformed JSON
        try:
            data = _parse_json(_call(prompt, image, temperature))
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
            return data
        except (json.JSONDecodeError, LLMError) as e:
            last_err = e
    raise LLMError(str(last_err))
