"""
Part D tools: Google Calendar - check today's schedule and create events (with human approval).

Setup (once):
  1. Google Cloud Console -> new project -> enable "Google Calendar API".
  2. OAuth consent screen -> add yourself under *Test users*.
  3. Credentials -> OAuth client ID -> Desktop app -> download JSON -> save as credentials.json
     in Lab-06-AI-Agents/ (this folder is git-ignored for it - NEVER commit credentials.json or token.json).
  4. pip install google-api-python-client google-auth-httplib2 google-auth-oauthlib
First run opens a browser for consent and stores token.json.
"""
from __future__ import annotations

import os
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from langchain_core.tools import tool

BASE = Path(__file__).resolve().parent.parent
CREDENTIALS_FILE = Path(os.getenv("GOOGLE_CREDENTIALS_FILE", BASE / "credentials.json"))
TOKEN_FILE = BASE / "token.json"
SCOPES = ["https://www.googleapis.com/auth/calendar"]
TIMEZONE = os.getenv("AGENT_TIMEZONE", "Asia/Colombo")
REQUIRE_APPROVAL = os.getenv("AGENT_REQUIRE_APPROVAL", "1") == "1"


def _service():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES) if TOKEN_FILE.exists() else None
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not CREDENTIALS_FILE.exists():
                raise FileNotFoundError(f"{CREDENTIALS_FILE} not found - see the setup steps in tools_calendar.py")
            creds = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_FILE), SCOPES).run_local_server(port=0)
        TOKEN_FILE.write_text(creds.to_json())
    return build("calendar", "v3", credentials=creds)


@tool
def check_todays_schedule() -> str:
    """List all events on the user's primary Google Calendar for today."""
    try:
        tz = ZoneInfo(TIMEZONE)
        today = datetime.now(tz).date()
        start = datetime.combine(today, time.min, tz)
        end = start + timedelta(days=1)
        events = _service().events().list(calendarId="primary", timeMin=start.isoformat(), timeMax=end.isoformat(),
                                          singleEvents=True, orderBy="startTime").execute().get("items", [])
    except Exception as e:  # noqa: BLE001
        return f"Could not read the calendar: {e}"
    if not events:
        return f"No events scheduled for today ({today.isoformat()})."
    lines = []
    for ev in events:
        s = ev["start"].get("dateTime", ev["start"].get("date"))
        e_ = ev["end"].get("dateTime", ev["end"].get("date"))
        lines.append(f"- {ev.get('summary', '(no title)')}: {s} -> {e_}")
    return f"Schedule for {today.isoformat()}:\n" + "\n".join(lines)


@tool
def create_calendar_event(summary: str, start_iso: str, end_iso: str, description: str = "") -> str:
    """Create an event on the user's Google Calendar. start_iso and end_iso must be ISO-8601 local times,
    e.g. '2026-11-09T22:30:00'. Ask the user for missing details instead of guessing. The user is asked to approve before it is created."""
    try:
        tz = ZoneInfo(TIMEZONE)
        start, end = datetime.fromisoformat(start_iso), datetime.fromisoformat(end_iso)
        start = start if start.tzinfo else start.replace(tzinfo=tz)   # assume local timezone if none given
        end = end if end.tzinfo else end.replace(tzinfo=tz)
    except ValueError:
        return "Error: start and end must be ISO-8601 like 2026-11-09T22:30:00. Ask the user to clarify the date/time."
    if end <= start:
        return "Error: the end time must be after the start time. Ask the user to clarify."

    if REQUIRE_APPROVAL:  # human-in-the-loop safeguard: the LLM must not change the calendar unsupervised
        print(f"\n[APPROVAL NEEDED] Create event '{summary}' from {start:%a %d %b %H:%M} to {end:%H:%M} ({TIMEZONE})?")
        if input("Approve? [y/N]: ").strip().lower() not in {"y", "yes"}:
            return "The user declined, so the event was NOT created."
    try:
        body = {"summary": summary, "description": description,
                "start": {"dateTime": start.isoformat(), "timeZone": TIMEZONE},
                "end": {"dateTime": end.isoformat(), "timeZone": TIMEZONE}}
        ev = _service().events().insert(calendarId="primary", body=body).execute()
    except Exception as e:  # noqa: BLE001
        return f"Could not create the event: {e}"
    return f"Event created: '{summary}' {start:%Y-%m-%d %H:%M} -> {end:%H:%M}. Link: {ev.get('htmlLink')}"
