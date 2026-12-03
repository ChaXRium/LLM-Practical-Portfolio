"""
Run the Lab 6 agent with a chosen set of capabilities.

    python src/run_agent.py --profile a        # Part A : calculator only
    python src/run_agent.py --profile a2       # Part A exercise : calculator + datetime + notepad + file search + file creation + system info
    python src/run_agent.py --profile b        # Part B : calculator + SQLite long-term memory (+ short-term + working memory)
    python src/run_agent.py --profile c        # Part C : calculator + memory + RAG search over the university knowledge base
    python src/run_agent.py --profile d        # Part D : everything above + Google Calendar
    python src/run_agent.py --profile b --forget   # wipe long-term memory first

Requires Ollama running with llama3.1:8b (and qwen3-embedding:0.6b for profiles c/d).
"""
import argparse
import sys
from datetime import datetime

from langchain_ollama import ChatOllama

import memory
import tools_basic
from agent_loop import HumanMessage, SystemMessage, run_turn, trim_history

MODEL = "llama3.1:8b"


def build_tools(profile: str) -> list:
    if profile == "a":
        return list(tools_basic.CALCULATOR_ONLY)
    if profile == "a2":
        return list(tools_basic.BASIC_TOOLS)
    tools = [tools_basic.calculator, memory.search_student_memory]
    if profile in {"c", "d"}:
        from tools_rag import search_university_knowledge
        tools.append(search_university_knowledge)
    if profile == "d":
        from tools_calendar import check_todays_schedule, create_calendar_event
        tools += [check_todays_schedule, create_calendar_event, tools_basic.get_current_datetime]
    return tools


def system_prompt(tool_names: list[str]) -> str:
    return (
        "You are an intelligent student assistant that can use tools.\n"
        f"Current date/time: {datetime.now().astimezone():%A %d %B %Y %H:%M %Z}.\n"
        f"Available tools: {', '.join(tool_names)}.\n\n"
        "RULES\n"
        "1. For ANY arithmetic you MUST call the calculator tool - never calculate yourself.\n"
        "2. Questions about the user (name, course, preferences) -> call search_student_memory.\n"
        "3. Questions about university courses, modules or policies -> call search_university_knowledge and answer ONLY from its result; "
        "if it has no answer say you could not find it.\n"
        "4. Calendar: if the date, time or title is missing ask the user instead of guessing; creating events needs the user's approval.\n"
        "5. For greetings, chat, or general questions answer directly without tools.\n"
        "6. After a tool returns, give a short, clear answer based on the result."
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=["a", "a2", "b", "c", "d"], default="a2")
    ap.add_argument("--forget", action="store_true", help="clear long-term memory first")
    args = ap.parse_args()

    tools = build_tools(args.profile)
    by_name = {t.name: t for t in tools}
    try:
        llm = ChatOllama(model=MODEL, temperature=0)
        llm_with_tools = llm.bind_tools(tools)
        llm_json = ChatOllama(model=MODEL, temperature=0, format="json")
    except Exception as e:  # noqa: BLE001
        print("Could not initialise Ollama:", e)
        return 1

    use_memory = args.profile in {"b", "c", "d"}
    if args.forget:
        memory.clear_memories()
        print("Long-term memory cleared.")

    working = memory.WorkingMemory()
    messages = [SystemMessage(system_prompt(list(by_name)))]
    print("=" * 60)
    print(f" STUDENT AI AGENT  |  profile={args.profile}  |  tools: {', '.join(by_name)}")
    if use_memory:
        print(f" SHORT-TERM + LONG-TERM (SQLite, {len(memory.all_memories())} facts stored) + WORKING MEMORY")
    print(" type 'exit' to quit")
    print("=" * 60)

    while True:
        try:
            user = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user.lower() in {"exit", "quit"}:
            break
        if not user:
            continue

        if use_memory:
            memory.extract_and_store(llm_json, user)      # long-term memory write
        working.clear()
        messages.append(HumanMessage(user))
        try:
            reply = run_turn(llm_with_tools, by_name, messages, on_tool_result=working.add)
        except Exception as e:  # noqa: BLE001 - e.g. Ollama stopped mid-chat
            print(f"\nAgent error: {e}")
            messages.pop()
            continue
        print(f"\nAgent: {reply}")
        if use_memory:
            print(f"[WORKING MEMORY] {working.summary()}")
        messages[:] = trim_history(messages)              # short-term memory window
        print(f"[SHORT-TERM MEMORY] {len(messages) - 1} messages kept")
    return 0


if __name__ == "__main__":
    sys.exit(main())
