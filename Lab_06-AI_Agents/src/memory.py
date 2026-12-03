"""
Part B - agent memory.

Three layers (matching the lab sheet's banner):
  SHORT-TERM  : the rolling list of recent chat messages kept in RAM by the agent loop.
  LONG-TERM   : facts about the user persisted in SQLite (survives restarts) - this module.
  WORKING     : scratch-pad of tool results gathered during the *current* turn (class WorkingMemory).

Facts are extracted automatically from each user message by the LLM (JSON mode), de-duplicated
and stored; the `search_student_memory` tool lets the agent look them up later.
"""
from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool

DB_PATH = Path(__file__).resolve().parent.parent / "student_memory.db"   # git-ignored
STOPWORDS = {"the", "a", "an", "is", "are", "was", "what", "whats", "my", "me", "i", "do", "you", "know", "about",
             "of", "to", "in", "on", "and", "or", "for", "tell", "please", "can", "who", "which", "how", "does"}


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS memories (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        fact TEXT NOT NULL UNIQUE,
                        created_at TEXT NOT NULL)""")
    return conn


def _keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1}


def save_memory(fact: str) -> bool:
    """Store a fact. Returns False if it already exists."""
    fact = fact.strip()
    if not fact:
        return False
    with closing(_conn()) as conn, conn:
        try:
            conn.execute("INSERT INTO memories (fact, created_at) VALUES (?, ?)", (fact, datetime.now().isoformat(timespec="seconds")))
            return True
        except sqlite3.IntegrityError:
            return False


def all_memories() -> list[str]:
    with closing(_conn()) as conn:
        return [r[0] for r in conn.execute("SELECT fact FROM memories ORDER BY id")]


def clear_memories() -> None:
    with closing(_conn()) as conn, conn:
        conn.execute("DELETE FROM memories")


def search_memories(query: str, limit: int = 5) -> list[str]:
    """Rank stored facts by keyword overlap with the query."""
    q = _keywords(query)
    scored = [(len(q & _keywords(f)), f) for f in all_memories()]
    return [f for s, f in sorted(scored, key=lambda t: -t[0]) if s > 0][:limit]


@tool
def search_student_memory(query: str) -> str:
    """Search what is already known about the user (name, course, preferences, schedule, goals).
    Use this when the user asks about themselves or refers to something they told you earlier."""
    hits = search_memories(query)
    return "\n".join(f"- {h}" for h in hits) if hits else "No matching memories found."


EXTRACTION_PROMPT = """Extract durable personal facts the USER states about THEMSELVES in the message below
(name, degree/course, year, interests, preferences, goals, deadlines, location, skills).
Rules:
- Return ONLY JSON: {{"facts": ["User's name is Alex", ...]}}
- Each fact is a short third-person sentence starting with "User".
- Ignore questions, small talk, and facts about other people.
- NEVER store passwords, card numbers, ID numbers or other secrets.
- If there is nothing worth remembering return {{"facts": []}}.

Message: {message}"""


def extract_and_store(llm_json, message: str, verbose: bool = True) -> list[str]:
    """Ask the LLM (configured with format='json') for new facts and persist them."""
    try:
        raw = llm_json.invoke(EXTRACTION_PROMPT.format(message=message)).content
        facts = json.loads(raw).get("facts", [])
    except Exception as e:  # noqa: BLE001 - extraction is best-effort and must never crash the chat
        if verbose:
            print(f"[MEMORY] extraction skipped ({e.__class__.__name__}).")
        return []
    saved = [f for f in facts if isinstance(f, str) and save_memory(f)]
    if verbose:
        print("[MEMORY] Saved: " + "; ".join(saved) if saved else "[MEMORY] No new information to save.")
    return saved


class WorkingMemory:
    """Scratch-pad for the current turn: remembers which tools were called and what they returned."""
    def __init__(self):
        self.steps: list[tuple[str, str]] = []

    def add(self, tool_name: str, result: str) -> None:
        self.steps.append((tool_name, result[:300]))

    def summary(self) -> str:
        return "; ".join(f"{n} -> {r}" for n, r in self.steps) or "(empty)"

    def clear(self) -> None:
        self.steps.clear()
