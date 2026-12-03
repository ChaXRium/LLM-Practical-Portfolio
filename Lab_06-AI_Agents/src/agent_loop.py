"""
Generic tool-calling agent loop used by every part of Lab 6.

    user message -> LLM decides: answer OR call tool(s) -> tool result fed back -> LLM decides again ... -> final answer

Safeguards: a maximum number of reasoning steps, detection of repeated identical tool calls, unknown-tool handling,
and tool exceptions returned to the model as text (so one failing tool never crashes the conversation).
"""
from __future__ import annotations

import json

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

MAX_STEPS = 5
MAX_HISTORY = 12      # short-term memory: number of most recent messages kept


def run_turn(llm_with_tools, tools_by_name: dict, messages: list[BaseMessage], on_tool_result=None, verbose: bool = True) -> str:
    """Run one user turn to completion and return the final assistant text. `messages` is mutated (appended to)."""
    seen_calls: set[str] = set()
    for _ in range(MAX_STEPS):
        ai: AIMessage = llm_with_tools.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            return ai.content.strip()

        for call in ai.tool_calls:
            signature = f"{call['name']}:{json.dumps(call['args'], sort_keys=True)}"
            if verbose:
                print(f"\n[TOOL SELECTED] {call['name']}\n[TOOL ARGUMENTS] {call['args']}")
            if signature in seen_calls:                      # small models sometimes loop on the same call
                result = "You already called this tool with the same arguments. Use the earlier result to answer."
            elif call["name"] not in tools_by_name:
                result = f"Unknown tool '{call['name']}'. Available tools: {', '.join(tools_by_name)}."
            else:
                try:
                    result = str(tools_by_name[call["name"]].invoke(call["args"]))
                except Exception as e:  # noqa: BLE001
                    result = f"Tool error: {e}"
            seen_calls.add(signature)
            if verbose:
                print(f"[TOOL RESULT] {result[:600]}{'...' if len(result) > 600 else ''}")
            if on_tool_result:
                on_tool_result(call["name"], result)
            messages.append(ToolMessage(content=result, tool_call_id=call["id"], name=call["name"]))
    return "I could not finish this request within the step limit. Please try rephrasing."


def trim_history(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Keep the system prompt plus the last MAX_HISTORY messages, never starting on an orphaned tool result."""
    system, rest = messages[0], messages[1:]
    rest = rest[-MAX_HISTORY:]
    while rest and isinstance(rest[0], ToolMessage):
        rest = rest[1:]
    return [system] + rest


__all__ = ["run_turn", "trim_history", "HumanMessage", "SystemMessage"]
