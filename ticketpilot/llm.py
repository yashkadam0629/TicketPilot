"""LLM providers: OpenAI, Azure OpenAI, or none (offline mode).

The provider is picked from environment variables so the same code runs on a
laptop with no API key, against OpenAI, or inside a Microsoft Azure tenant.

    TICKETPILOT_LLM = auto | openai | azure | offline     (default: auto)
    OPENAI_API_KEY, OPENAI_MODEL                           (OpenAI)
    AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_DEPLOYMENT, AZURE_OPENAI_API_VERSION      (Azure OpenAI)
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMReply:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


class OpenAIChatProvider:
    """Works with both the OpenAI and the Azure OpenAI clients (same chat API)."""

    def __init__(self, client, model: str, label: str):
        self.client, self.model, self.name = client, model, label

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, tools=tools, tool_choice="auto", temperature=0.2,
        )
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(tc.id, tc.function.name, args))
        return LLMReply(msg.content, calls)


def get_provider(mode: str | None = None):
    """Returns a chat provider, or None for offline mode."""
    mode = (mode or os.getenv("TICKETPILOT_LLM", "auto")).lower()
    if mode == "offline":
        return None
    if mode in ("azure", "auto") and os.getenv("AZURE_OPENAI_ENDPOINT"):
        from openai import AzureOpenAI

        client = AzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        )
        return OpenAIChatProvider(client, os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini"),
                                  "azure-openai")
    if mode in ("openai", "auto") and os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI

        return OpenAIChatProvider(OpenAI(), os.getenv("OPENAI_MODEL", "gpt-4o-mini"), "openai")
    if mode in ("openai", "azure"):
        raise RuntimeError(f"TICKETPILOT_LLM={mode} but its credentials are not set")
    return None
