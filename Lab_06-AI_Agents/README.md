# Lab 06 - Building a Tool-Using AI Agent with Ollama

## Laboratory Session
Lab 06: Tool-using agents (Parts A to D): calculator and multiple tools, memory, RAG agent and Google Calendar.

## Objective
To build an AI agent that can use tools. The LLM (a local Llama 3.1 model running in Ollama) decides when to call a tool, gets the result back and then answers. I built a calculator agent, extended it with more tools, added memory with SQLite, connected it to the knowledge base from Lab 5, and added Google Calendar tools.

Code is in [src/](src/):
| File | Purpose |
|---|---|
| `tools_basic.py` | Calculator, date/time, Notepad, file search, file creation, system information |
| `memory.py` | Short-term, long-term (SQLite) and working memory |
| `tools_rag.py` | Search tool that uses the Lab 5 knowledge base |
| `tools_calendar.py` | Check today's schedule, create an event (asks for approval first) |
| `agent_loop.py` | The loop: LLM, tool call, result, LLM |
| `run_agent.py` | Starts the agent (`--profile a`, `a2`, `b`, `c`, `d`) |

**Hardware note:** Windows 11 laptop, 16.8 GB RAM, 24 logical CPU cores (16 physical) and an NVIDIA RTX 5060 Laptop GPU. The model is `llama3.1:____` (fill in the tag from `ollama list`), running locally in Ollama. The calendar tools use the Asia/Colombo time zone.

## Tasks and Implementation

### Part A - Calculator agent
`python src/run_agent.py --profile a`. The calculator tool checks the expression safely (no `eval`). On Windows it also opens the Calculator app and types the sum.

![Calculator](screenshots/01-calculator.png)

### Part A exercise - more tools
`python src/run_agent.py --profile a2`, then the six test queries from the lab sheet.

![Six queries](screenshots/02a-six-queries1.png)
![Six queries](screenshots/02b-six-queries2.png)

### Part B - Memory
`python src/run_agent.py --profile b`. Facts the user tells the agent are saved in SQLite and found later with the memory search tool. Short-term memory is the recent chat (the last 12 messages); working memory is the tool results of the current turn. The screenshot shows three runs: telling the agent my name, restarting the agent and asking again, and then asking the same question in the profile without memory.

![Memory demo](screenshots/03-memory-demo.png)

### Part C - RAG agent
`python src/run_agent.py --profile c`. The agent uses the Lab 5 knowledge base (the NSBM handbook) for university questions.

![RAG agent](screenshots/04-rag-agent.png)

### Part D - Google Calendar
Set up in Google Cloud: a project, the Calendar API enabled, an OAuth client for a desktop app, and my account added as a test user. Then `python src/run_agent.py --profile d`. The agent asks me to approve before it creates an event.

![Google Cloud setup](screenshots/05a-google-setup.png)
![Test user](screenshots/05b-test-user.png)
![Agent creating an event](screenshots/05c-calendar-agent.png)
![Event in Google Calendar](screenshots/05d-calendar-event.png)

### How to run
```
ollama pull llama3.1
pip install -r requirements.txt
python src/run_agent.py --profile a2
```
Keep `credentials.json` and `token.json` private (they are in `.gitignore`).

## Results and Evidence

### The six test queries (profile a2)
| # | Query | Tool used | Result | Correct? |
|---|---|---|---|---|
| 1 | Calculate 25 × 4 | `calculator` | 100, and the Windows Calculator opened and typed the sum | Yes |
| 2 | What is the date today? | `get_current_datetime` | Thursday, 03 December 2026 (Sri Lanka Standard Time) | Yes |
| 3 | Open Notepad and write Hello Students | `open_notepad` | Notepad opened with "Hello Students" | Yes |
| 4 | Find all PDF files in D:\MSC AI | `search_files` | Error: directory not found. My laptop has no `D:\MSC AI` folder. | Right tool, but the folder does not exist |
| 5 | Create a file called test.txt in D:\MSC AI with Hello World | `create_text_file` | Error: the path `D:\` does not exist. | Right tool, but there is no D: drive |
| 5b | Same, but in C:\MSC AI | `create_text_file` | Created `C:\MSC AI\test.txt` (11 characters) | Yes |
| 6 | Show my computer specifications | `get_system_info` | Windows 11, 24 logical cores (16 physical), 16.8 GB RAM, Python 3.12.10 | Yes |

### Memory (Part B)
| Situation | What I asked | Agent's answer |
|---|---|---|
| With memory, first run | "My name is charith" | Saved the fact "User's name is Charith" and replied that it recorded it |
| With memory, same run | "what is my name" | "Your name is Charith." |
| With memory, after closing and restarting the agent | "what is my name" | "Your name is Charith." (the start banner said "1 facts stored") |
| Without memory tools (profile a2) | "what is my name" | Printed `{"name": "search_student_memory", "parameters": {"key": "name"}}` instead of answering |

### RAG agent (Part C)
Question: "What are the main subjects in the Computer Science degree?" The agent called `search_university_knowledge`, and the best result was handbook page 12 (the programme description). Its answer was wrong: it listed "Computer Science, Computer Networks, Multimedia".

### Google Calendar (Part D)
Request: "Create an event called Study session tomorrow from 3 PM to 4 PM". The agent called `create_calendar_event` with 2026-12-04 15:00 to 16:00 (the correct "tomorrow"), asked "Approve? [y/N]", and after I typed `y` created the event and returned the calendar link.

## Observations
**Tool selection.** The model picked the right tool for all six test queries and filled in the arguments correctly. Two queries failed only because my laptop has no `D:` drive. In both cases the tool returned an error and the agent reported it honestly instead of inventing a result, so I repeated the file creation with `C:\MSC AI`. For the file search I did not re-run it on an existing folder. The model passed the folder path with doubled backslashes (`C:\\MSC AI\\test.txt`), which Windows still accepted. It also added a `max_results` argument by itself that I had not asked for.

**Memory.** Facts were extracted automatically from my message and stored in SQLite. They survived closing and restarting the agent. After saving the name the agent also searched memory once more, which was not needed but did no harm. The short-term memory is limited to the last 12 messages.

**A mistake in my system prompt.** When I asked "what is my name" in the profile without memory tools, the agent printed a tool call as plain text instead of answering. The reason is that my system prompt mentioned the memory tool in every profile, even where it was not available. So the model tried to use a tool it did not have. A better answer would have been "I don't know your name". I changed the prompt so that each profile only lists the rules for its own tools (see the `run_agent.py` change in the git history).

**RAG agent.** This was the weakest result. The search returned the programme description page, not the module tables on page 13, and the agent answered with degree names instead of module names. This matches what I saw in Lab 5: the handbook tables are hard to retrieve, and a general question like "main subjects" does not match the table text well. The tool output in the terminal is cut at 600 characters, so I cannot see from the screenshot which other chunks the agent received, but its answer probably mixed in the list of degree names from another chunk. The model gave a confident answer from weak evidence instead of saying it could not find the modules.

**Google Calendar.** This worked well. The agent turned "tomorrow from 3 PM to 4 PM" into the correct date and time, and the approval step meant nothing was written to my calendar until I agreed. One small flaw: the event title became "Study session tomorrow", because of how I worded the request.

**Limits.** I ran each query once, with one model, and I did not test the case where the agent should refuse or ask for missing details.

## Learning Outcomes
- How an agent works: the LLM chooses a tool, the tool runs, the result goes back to the LLM.
- Writing tools with clear descriptions and safe inputs, and returning errors as text so the agent can explain them.
- The difference between short-term, long-term (SQLite) and working memory.
- Using RAG and Google Calendar as tools, and asking for approval before changing anything.
- Setting up Google OAuth for a desktop app.
- That a system prompt must match the tools the agent really has, and that an agent's answer is only as good as the evidence its search tool returns.

## References
- Yao, S. et al. (2023) 'ReAct: synergizing reasoning and acting in language models', *ICLR*.
- LangChain, Ollama and Google Calendar API documentation.
- Parts of the code were written with help from an AI assistant (Claude, Anthropic). I ran, tested and changed the code myself.
