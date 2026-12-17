"""Opt-in Bedrock integration check. Each run makes one billable request."""

from __future__ import annotations

import asyncio
import os
import re


async def main() -> None:
    surface = os.environ["BEDROCK_TEST_SURFACE"]
    endpoint, api = surface.split("-", 1)
    mode = os.environ.get("BEDROCK_TEST_MODE", "text")
    stream = os.environ.get("BEDROCK_TEST_STREAM") == "1"
    # Reasoning can count against the completion budget before a tool call.
    budget = 512 if mode == "tool" and api in {"chat", "responses"} else 128
    key = os.getenv("AWS_BEARER_TOKEN_BEDROCK")
    if endpoint not in {"runtime", "mantle"} or api not in {
        "chat",
        "responses",
        "messages",
        "invoke",
        "converse",
    }:
        raise ValueError("Select one Bedrock API")
    tools = []
    content = "Reply only OK."
    if mode == "tool":
        content = "Call locate now with city Paris. Return only the tool call."
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "locate",
                    "description": "Locate a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]
    if mode == "image":
        # A synthetic 48 by 48 blue PNG.
        png = "iVBORw0KGgoAAAANSUhEUgAAADAAAAAwCAIAAADYYG7QAAAAQUlEQVR4nO3OQQ0AMBAEofNvupWx8yBBAHf3YvYDISEhoZj9QEhISChmPxASEhKK2Q+EhISEYvYDISEhoZj9oB368AX3eWaj93YAAAAASUVORK5CYII="
        content = [
            {"type": "text", "text": "Reply in one word with the main color shown."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}},
        ]
    messages = [{"role": "user", "content": content}]
    if not key:
        os.environ["DEEPTUTOR_BEDROCK_IAM"] = "1"

    from deeptutor.services.llm.config import LLMConfig
    from deeptutor.services.llm.provider_factory import build_isolated_provider

    binding = "bedrock" if endpoint == "runtime" else "bedrock_mantle"
    base = (
        "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1"
        if endpoint == "runtime"
        else "https://bedrock-mantle.us-east-1.api.aws/v1"
    )
    model = f"{api}/{os.environ['BEDROCK_TEST_MODEL']}"
    config = LLMConfig(
        binding=binding,
        provider_name=binding,
        model=model,
        api_key=key or "",
        base_url=base,
        wire_api="chat_completions",
    )
    provider = build_isolated_provider(config)
    try:
        complete = provider.chat_stream if stream else provider.chat
        result = await complete(messages=messages, tools=tools or None, max_tokens=budget)
        if result.finish_reason == "error":
            status = re.search(r"\b[45]\d\d\b", result.content or "")
            raise RuntimeError(f"Provider failed ({status[0] if status else 'no HTTP code'})")
        if mode == "tool":
            if not any(
                c.name == "locate" and c.arguments.get("city") == "Paris"
                for c in (result.tool_calls or [])
            ):
                raise ValueError("Unexpected tool call")
        else:
            text = (result.content or "").lower()
            if ("blue" if mode == "image" else "ok") not in text or "<reasoning>" in text:
                raise ValueError(f"No expected text ({result.finish_reason})")
        print("Bedrock check passed")
    finally:
        await provider.aclose()


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(main(), timeout=60))
