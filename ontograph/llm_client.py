"""LLM client with multiple backends.

Modes:
  - "anthropic": Direct Anthropic API (requires ANTHROPIC_API_KEY)
  - "openai": OpenAI-compatible API (works with Ollama at localhost:11434)
  - "ollama": Shortcut for OpenAI mode pointing at Ollama
  - "mock": Returns predefined responses (for testing)
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any


@dataclass
class LLMResponse:
    content: str
    model: str = ""
    usage: dict[str, int] | None = None


def _extract_json(text: str) -> dict | list:
    """Extract JSON from LLM response, handling markdown code blocks and braces inside strings."""
    text = text.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, (dict, list)):
            return parsed
    except json.JSONDecodeError:
        pass

    # Try extracting from ```json ... ``` blocks
    for match in re.finditer(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL):
        try:
            parsed = json.loads(match.group(1).strip())
            if isinstance(parsed, (dict, list)):
                return parsed
        except json.JSONDecodeError:
            pass

    # String-literal-aware scan using JSONDecoder.raw_decode from earliest { or [
    decoder = json.JSONDecoder()
    pos = 0
    while pos < len(text):
        next_obj = text.find("{", pos)
        next_arr = text.find("[", pos)
        candidates = [idx for idx in (next_obj, next_arr) if idx >= 0]
        if not candidates:
            break
        start = min(candidates)
        try:
            parsed, _ = decoder.raw_decode(text, start)
            if isinstance(parsed, (dict, list)):
                return parsed
        except json.JSONDecodeError:
            pass
        pos = start + 1

    raise ValueError(f"Could not extract JSON from response: {text[:200]}...")


class LLMClient:
    """Multi-backend LLM client for structured extraction."""

    def __init__(
        self,
        mode: str = "anthropic",
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
    ):
        self.mode = mode
        self.timeout = timeout
        self._mock_responses: list[str] = []
        self._mock_index = 0

        if mode == "ollama":
            self.mode = "openai"
            self.base_url = base_url or "http://localhost:11434/v1"
            self.api_key = "ollama"
            self.model = model or "llama3.1:8b"
        elif mode == "openai":
            self.base_url = base_url or "https://api.openai.com/v1"
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
            self.model = model or "gpt-4o-mini"
        elif mode == "anthropic":
            self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
            self.model = model or "claude-sonnet-4-20250514"
            self.base_url = None
        elif mode == "claude-code":
            self.model = model  # None → let `claude` CLI use its configured default
            self.base_url = None
            self.api_key = ""
        elif mode == "mock":
            self.model = "mock"
            self.base_url = None
            self.api_key = ""
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def set_mock_responses(self, responses: list[str]) -> None:
        """Set predefined responses for mock mode."""
        self._mock_responses = responses
        self._mock_index = 0

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.0) -> LLMResponse:
        """Send a chat completion request."""
        if self.mode == "mock":
            return self._mock_chat()
        elif self.mode == "claude-code":
            return self._claude_code_chat(messages, temperature)
        elif self.mode == "anthropic":
            return self._anthropic_chat(messages, temperature)
        else:
            return self._openai_chat(messages, temperature)

    def chat_json(self, messages: list[dict[str, str]], temperature: float = 0.0) -> dict | list:
        """Send a chat request and parse the response as JSON."""
        response = self.chat(messages, temperature)
        return _extract_json(response.content)

    def _mock_chat(self) -> LLMResponse:
        if self._mock_index < len(self._mock_responses):
            content = self._mock_responses[self._mock_index]
            self._mock_index += 1
        else:
            content = '{"entities": [], "relations": []}'
        return LLMResponse(content=content, model="mock")

    def _claude_code_chat(self, messages: list[dict[str, str]], temperature: float) -> LLMResponse:
        """Use Claude Code CLI in print mode — routes through the authenticated
        subscription (no API credits). If ``ANTHROPIC_API_KEY`` / ``ANTHROPIC_AUTH_TOKEN``
        are present in the environment the CLI silently switches to API billing,
        so they are stripped from the subprocess env."""
        import subprocess
        import sys

        # Combine system + user messages into a single prompt
        prompt_parts = []
        for m in messages:
            if m["role"] == "system":
                prompt_parts.append(m["content"])
            else:
                prompt_parts.append(m["content"])
        prompt = "\n\n".join(prompt_parts)

        cmd = ["claude", "-p", "--output-format", "text", "--tools", ""]
        if self.model:
            cmd.extend(["--model", self.model])

        env = {
            k: v for k, v in os.environ.items()
            if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
        }

        try:
            # Pass bytes explicitly so Windows never wraps stdin in a
            # cp1252 TextIOWrapper — `text=True` + `encoding="utf-8"`
            # does not reliably propagate on Python 3.13/Windows when
            # the prompt contains arrows, bullets, or minus signs.
            result = subprocess.run(
                cmd,
                input=prompt.encode("utf-8"),
                capture_output=True,
                timeout=self.timeout,
                env=env,
            )
            content = result.stdout.decode("utf-8", errors="replace").strip()
            if result.returncode != 0:
                stderr_text = result.stderr.decode("utf-8", errors="replace")
                stdout_text = result.stdout.decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"[claude-code] CLI exited with code {result.returncode}: "
                    f"stderr={stderr_text[:200]!r} stdout={stdout_text[:200]!r}"
                )
            if not content:
                raise RuntimeError("[claude-code] CLI returned empty output")
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"[claude-code] CLI timed out after {self.timeout}s"
            ) from exc
        except FileNotFoundError as exc:
            raise RuntimeError("[claude-code] 'claude' CLI not found on PATH") from exc

        return LLMResponse(content=content, model=f"claude-code/{self.model or 'default'}")

    def _anthropic_chat(self, messages: list[dict[str, str]], temperature: float) -> LLMResponse:
        try:
            import anthropic
        except ImportError:
            raise ImportError("Anthropic SDK required. Install with: uv sync --extra llm")

        client = anthropic.Anthropic(api_key=self.api_key, timeout=self.timeout)

        # Convert to Anthropic format (separate system from user/assistant)
        system = ""
        api_messages = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                api_messages.append({"role": m["role"], "content": m["content"]})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 4096,
            "temperature": temperature,
            "messages": api_messages,
        }
        if system:
            kwargs["system"] = system

        response = client.messages.create(**kwargs)
        text_parts = [
            block.text
            for block in response.content
            if getattr(block, "type", "text") == "text"
            and isinstance(getattr(block, "text", None), str)
        ]
        if not text_parts:
            raise RuntimeError("Anthropic response contained no text blocks")

        return LLMResponse(
            content="\n".join(text_parts),
            model=self.model,
            usage={"input": response.usage.input_tokens, "output": response.usage.output_tokens},
        )

    def _openai_chat(self, messages: list[dict[str, str]], temperature: float) -> LLMResponse:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("OpenAI SDK required. Install with: uv sync --extra llm")

        client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout)

        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )

        if not response.choices:
            raise RuntimeError("OpenAI-compatible response contained no choices")
        choice = response.choices[0]
        usage = {}
        if response.usage:
            usage = {"input": response.usage.prompt_tokens, "output": response.usage.completion_tokens}

        return LLMResponse(
            content=choice.message.content or "",
            model=self.model,
            usage=usage,
        )
