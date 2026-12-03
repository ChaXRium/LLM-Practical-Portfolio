"""
Part A tools: calculator, date/time, notepad, file search, file creation, system information.

Design notes
  * The calculator evaluates expressions with a restricted AST walker - NOT eval() - so a prompt-injected
    string such as "__import__('os').system(...)" cannot execute code.
  * GUI automation (pyautogui) is optional and Windows-only; every GUI tool degrades gracefully to a
    plain-text result if automation is unavailable, so the agent logic can be tested anywhere.
  * File tools refuse system directories and never overwrite existing files.

Based on the LangChain tool-calling documentation and the Lab 6 sheet; written with AI assistance
(Claude, Anthropic), then tested and adapted by me.
"""
from __future__ import annotations

import ast
import operator as op
import os
import platform
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool

IS_WINDOWS = platform.system() == "Windows"
PROTECTED_DIRS = ("c:\\windows", "c:\\program files", "/etc", "/usr", "/bin", "/sys", "/proc", "/boot")

# --------------------------------------------------------------------------- safe maths
_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.Pow: op.pow, ast.Mod: op.mod, ast.FloorDiv: op.floordiv}
_UN = {ast.UAdd: op.pos, ast.USub: op.neg}


def safe_eval(expression: str) -> float:
    """Evaluate +, -, *, /, **, %, // and parentheses only."""
    expr = expression.replace("×", "*").replace("÷", "/").replace("^", "**").replace("x", "*") \
        if all(c in "0123456789+-*/().x×÷^% " for c in expression) else expression

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _BIN[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
            return _UN[type(node.op)](walk(node.operand))
        raise ValueError("unsupported element in expression")

    return walk(ast.parse(expr.strip(), mode="eval"))


def _type_into_windows_calculator(expression: str) -> str:
    """Open Windows Calculator and type the expression (demo of GUI automation)."""
    try:
        import pyautogui
        import pygetwindow as gw
    except ImportError:
        return "GUI automation libraries not installed (pip install pyautogui pygetwindow)."
    subprocess.Popen("calc.exe")
    time.sleep(1.5)
    wins = gw.getWindowsWithTitle("Calculator")
    if wins:
        try:
            wins[0].activate()
        except Exception:  # noqa: BLE001 - activation can fail if focus is locked; typing may still work
            pass
    pyautogui.typewrite(expression.replace(" ", "") + "=", interval=0.1)
    return "Entered expression into Windows Calculator."


@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression such as '7*4' or '(12+8)/5'. ALWAYS use this tool for any arithmetic;
    never calculate in your head. On Windows it also opens the Calculator app and types the expression."""
    try:
        result = safe_eval(expression)
    except ZeroDivisionError:
        return "Error: division by zero."
    except (ValueError, SyntaxError) as e:
        return f"Error: could not evaluate '{expression}' ({e})."
    result = int(result) if isinstance(result, float) and result.is_integer() else round(result, 10)
    gui = _type_into_windows_calculator(expression) if IS_WINDOWS and os.getenv("AGENT_GUI", "1") == "1" else ""
    return f"{expression} = {result}" + (f"  [{gui}]" if gui else "")

# --------------------------------------------------------------------------- date & time
@tool
def get_current_datetime() -> str:
    """Return the current local date, weekday and time. Use for 'what is the date/time today' questions."""
    return datetime.now().astimezone().strftime("%A, %d %B %Y, %H:%M:%S (%Z, UTC%z)")

# --------------------------------------------------------------------------- notepad
@tool
def open_notepad(text: str) -> str:
    """Open Notepad and write the given text into it."""
    if IS_WINDOWS and os.getenv("AGENT_GUI", "1") == "1":
        try:
            import pyautogui
            subprocess.Popen("notepad.exe")
            time.sleep(1.2)
            pyautogui.typewrite(text, interval=0.03)
            return f"Opened Notepad and typed: {text!r}"
        except ImportError:
            pass
    # Fallback (non-Windows / no GUI libs): write to a temp .txt file and say where it is.
    path = Path(tempfile.gettempdir()) / "agent_note.txt"
    path.write_text(text, encoding="utf-8")
    return f"Notepad is unavailable here, so the text was saved to {path}"

# --------------------------------------------------------------------------- files
def _is_protected(path: Path) -> bool:
    return str(path.resolve()).lower().startswith(PROTECTED_DIRS)


@tool
def search_files(directory: str, pattern: str, max_results: int = 25) -> str:
    """Find files by name fragment or extension inside a directory (searches sub-folders too).
    Examples: pattern='.pdf' finds all PDFs, pattern='report' finds files with 'report' in the name."""
    root = Path(directory).expanduser()
    if not root.is_dir():
        return f"Error: directory not found: {directory}"
    pat = pattern.lower().lstrip("*")
    found, scanned = [], 0
    for dirpath, _, files in os.walk(root):
        for f in files:
            scanned += 1
            if pat in f.lower():
                found.append(str(Path(dirpath) / f))
                if len(found) >= max_results:
                    return f"Found {len(found)}+ matches (showing first {max_results}):\n" + "\n".join(found)
    return (f"Found {len(found)} file(s) matching '{pattern}' ({scanned} files scanned):\n" + "\n".join(found)
            if found else f"No files matching '{pattern}' in {directory} ({scanned} files scanned).")


@tool
def create_text_file(file_path: str, content: str) -> str:
    """Create a new text file with the given content. Refuses to overwrite existing files or write into system folders."""
    path = Path(file_path).expanduser()
    if _is_protected(path):
        return "Error: refusing to write inside a protected system directory."
    if path.exists():
        return f"Error: {path} already exists - choose another name (existing files are never overwritten)."
    if len(content) > 100_000:
        return "Error: content too large (limit 100,000 characters)."
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except OSError as e:
        return f"Error: could not create file ({e})."
    return f"Created {path} ({len(content)} characters)."

# --------------------------------------------------------------------------- system info
@tool
def get_system_info() -> str:
    """Return operating system, processor and memory information about this computer."""
    info = [f"OS: {platform.system()} {platform.release()} ({platform.version()[:60]})",
            f"Machine: {platform.machine()}", f"Processor: {platform.processor() or 'n/a'}",
            f"Logical CPU cores: {os.cpu_count()}", f"Python: {platform.python_version()}"]
    try:
        import psutil
        vm = psutil.virtual_memory()
        info.append(f"RAM: {vm.total / 1e9:.1f} GB total, {vm.available / 1e9:.1f} GB available")
        info.append(f"Physical cores: {psutil.cpu_count(logical=False)}")
    except ImportError:
        info.append("RAM: install psutil for memory details (pip install psutil)")
    return "\n".join(info)


CALCULATOR_ONLY = [calculator]
BASIC_TOOLS = [calculator, get_current_datetime, open_notepad, search_files, create_text_file, get_system_info]
