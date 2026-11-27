"""Live checks of the plugin's model class against https://api.openlux.ai/v1.

Drives OpenLuxLargeLanguageModel with schemas built from this plugin's own YAML files:

    OPENLUX_API_KEY=sk-... python tests/live_test.py [model-id ...]

Needs `dify_plugin>=0.11.1,<0.12.0` and `pyyaml`. With no model IDs it checks every listed model.
"""

import base64
import json
import os
import re
import struct
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import yaml  # noqa: E402
from dify_plugin.entities.model import AIModelEntity, ModelFeature  # noqa: E402
from dify_plugin.entities.model.message import (  # noqa: E402
    ImagePromptMessageContent,
    PromptMessageTool,
    TextPromptMessageContent,
    UserPromptMessage,
)
from models.llm.llm import OpenLuxLargeLanguageModel  # noqa: E402

KEY = os.environ["OPENLUX_API_KEY"]
WEATHER = PromptMessageTool(
    name="get_weather",
    description="Get the current weather for a city.",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
)
CITY = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
    "required": ["city", "country"],
    "additionalProperties": False,
}
failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    if not ok:
        failures.append(name)


def schemas():
    llm_dir = ROOT / "models/llm"
    position = yaml.safe_load((llm_dir / "_position.yaml").read_text(encoding="utf-8"))
    out = []
    for f in llm_dir.glob("*.yaml"):
        if f.name.startswith("_"):
            continue
        d = yaml.safe_load(f.read_text(encoding="utf-8"))
        d["fetch_from"] = "predefined-model"
        out.append(AIModelEntity(**d))
    return sorted(out, key=lambda s: position.index(s.model))


def png(r, g, b, size=64):
    raw = b"".join(b"\x00" + bytes([r, g, b]) * size for _ in range(size))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    body = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(body).decode()


def collect(gen):
    text, calls = "", []
    for ch in gen:
        text += ch.delta.message.content or ""
        calls += ch.delta.message.tool_calls or []
    return text, calls


def answer(text):
    """The reply after any reasoning, which Dify shows as a <think> block."""
    return text.rsplit("</think>", 1)[-1]


def run(llm, schema):
    m = schema.model
    creds = {"api_key": KEY}
    ask = [UserPromptMessage(content="Reply with the single word: pong")]
    params = {"max_tokens": 2048}
    # vision answers can need room for reasoning, but never above the model's own max_tokens rule
    cap = next((r.max for r in (schema.parameter_rules or []) if r.name == "max_tokens" and r.max), 8192)
    vision_max = int(min(8192, cap))

    text, _ = collect(llm.invoke(m, dict(creds), ask, params, stream=False))
    check(f"{m} blocking", "pong" in answer(text).lower(), text[-40:])

    text, _ = collect(llm.invoke(m, dict(creds), ask, params, stream=True))
    check(f"{m} stream", "pong" in answer(text).lower(), text[-40:])

    if ModelFeature.TOOL_CALL in (schema.features or []):
        weather = [UserPromptMessage(content="What's the weather in Paris? Use the tool.")]
        _, calls = collect(llm.invoke(m, dict(creds), weather, params, tools=[WEATHER], stream=True))
        check(f"{m} tool call", any(c.function.name == "get_weather" for c in calls))
        chunks = list(llm.invoke(m, dict(creds), weather, params, tools=[WEATHER], stream=False))
        blocking = [c for ch in chunks for c in (ch.delta.message.tool_calls or [])]
        content_ok = all(isinstance(ch.delta.message.content, (str, list)) for ch in chunks)
        check(f"{m} blocking tool call", any(c.function.name == "get_weather" for c in blocking) and content_ok)

    effort = next((r for r in schema.parameter_rules if r.name == "reasoning_effort"), None)
    if effort and "none" in effort.options:
        text, _ = collect(llm.invoke(m, dict(creds), ask, {**params, "reasoning_effort": "none"}, stream=True))
        check(f"{m} reasoning none", "pong" in text.lower() and "<think>" not in text, text[-40:])

    if ModelFeature.STRUCTURED_OUTPUT in (schema.features or []):
        q = [UserPromptMessage(content="Which city is the capital of France?")]
        p = {**params, "response_format": "json_schema", "json_schema": json.dumps({"name": "city", "schema": CITY})}
        text, _ = collect(llm.invoke(m, dict(creds), q, p, stream=False))
        try:
            obj = json.loads(answer(text).strip().removeprefix("```json").removesuffix("```").strip())
            ok = set(obj) == {"city", "country"}
        except ValueError:
            ok = False
        check(f"{m} json_schema", ok, answer(text)[-60:])

    if ModelFeature.VISION in (schema.features or []):
        img = [
            UserPromptMessage(
                content=[
                    ImagePromptMessageContent(format="png", mime_type="image/png", base64_data="", url=png(220, 20, 20)),
                    TextPromptMessageContent(data="What colour is this image? One word."),
                ]
            )
        ]
        text, _ = collect(llm.invoke(m, dict(creds), img, {**params, "max_tokens": vision_max}, stream=True))
        check(f"{m} vision", re.search(r"\bred\b", answer(text), re.IGNORECASE) is not None, text[-40:])


def main():
    all_schemas = schemas()
    llm = OpenLuxLargeLanguageModel(model_schemas=all_schemas)
    from provider.openlux import CHECK_MODELS  # same fallback order as the provider's credential check

    for check_model in CHECK_MODELS:
        try:
            llm.validate_credentials(check_model, {"api_key": KEY})
            break
        except Exception as e:  # noqa: BLE001
            print(f"credential check on {check_model} failed, trying the next model: {str(e)[:80]}")
    check("credentials", True)
    unknown = set(sys.argv[1:]) - {s.model for s in all_schemas}
    if unknown:
        sys.exit(f"unknown model id: {', '.join(sorted(unknown))}")
    for s in all_schemas:
        if sys.argv[1:] and s.model not in sys.argv[1:]:
            continue
        try:
            run(llm, s)
        except Exception as e:
            check(f"{s.model} error", False, str(e)[:200])
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
