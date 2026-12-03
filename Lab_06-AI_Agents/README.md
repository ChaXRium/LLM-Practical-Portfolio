# Lab 06 - Building a Tool-Using AI Agent with Ollama

## Laboratory Session
Lab 06: Tool-using agents (Parts A to D): calculator and multiple tools, memory, RAG agent and Google Calendar.

## Objective
To build an AI agent that can use tools. The LLM (`llama3.2:3b` through Ollama) decides when to call a tool, gets the result back and then answers. I built a calculator agent, extended it with more tools, added memory with SQLite, connected it to the knowledge base from Lab 5, and added Google Calendar tools.

Code is in [src/](src/):
| File | Purpose |
|---|---|
| `tools_basic.py` | Calculator, date/time, Notepad, file search, file creation, system information |
| `memory.py` | Short-term, long-term (SQLite) and working memory |
| `tools_rag.py` | Search tool that uses the Lab 5 knowledge base |
| `tools_calendar.py` | Check today's schedule, create an event (asks for approval first) |
| `agent_loop.py` | The loop: LLM, tool call, result, LLM |
| `run_agent.py` | Starts the agent (`--profile a`, `a2`, `b`, `c`, `d`) |

**Hardware note:** (your laptop; Ollama running locally.)

## Tasks and Implementation

### Part A - Calculator agent
`python src/run_agent.py --profile a`. The calculator tool checks the expression safely (no `eval`). On Windows it also opens the Calculator app and types the sum.

![Calculator](screenshots/01-calculator.png)

### Part A exercise - more tools
`python src/run_agent.py --profile a2`, then the six test queries from the lab sheet.

![Six queries](screenshots/02-six-queries.png)

### Part B - Memory
`python src/run_agent.py --profile b`. Facts the user tells the agent are saved in SQLite and found later with the memory search tool. Short-term memory is the recent chat; working memory is the tool results of the current turn.

![Memory demo](screenshots/03-memory-demo.png)

### Part C - RAG agent
`python src/run_agent.py --profile c`. The agent uses the Lab 5 knowledge base for university questions.

![RAG agent](screenshots/04-rag-agent.png)

### Part D - Google Calendar
Set up in Google Cloud: a project, the Calendar API enabled, an OAuth client for a desktop app, and my account added as a test user. Then `python src/run_agent.py --profile d`. The agent asks me to approve before it creates an event.

![Google Cloud setup](screenshots/05a-google-setup.png)
![Test user](screenshots/05b-test-user.png)
![Agent creating an event](screenshots/05c-calendar-agent.png)
![Event in Google Calendar](screenshots/05d-calendar-event.png)

### How to run
```
ollama pull llama3.2:3b
pip install -r requirements.txt
python src/run_agent.py --profile a2
```
Keep `credentials.json` and `token.json` private (they are in `.gitignore`).

## Results and Evidence
| # | Query | Tool used | Result | Correct? |
|---|---|---|---|---|
| 1 | Calculate 25 x 4 | | | |
| 2 | What is the date today? | | | |
| 3 | Open Notepad and write Hello Students | | | |
| 4 | Find all PDF files in D:\MSC AI | | | |
| 5 | Create a file called test.txt in D:\MSC AI with Hello World | | | |
| 6 | Show my computer specifications | | | |

| | Without memory | With memory |
|---|---|---|
| "My name is ___. What is my name?" | | |

## Observations


## Learning Outcomes
- How an agent works: the LLM chooses a tool, the tool runs, the result goes back to the LLM.
- Writing tools with clear descriptions and safe inputs.
- The difference between short-term, long-term and working memory.
- Using RAG and Google Calendar as tools, and asking for approval before changing anything.
- Setting up Google OAuth.

## References
- Yao, S. et al. (2023) 'ReAct: synergizing reasoning and acting in language models', *ICLR*.
- LangChain, Ollama and Google Calendar API documentation.
- Parts of the code were written with help from an AI assistant (Claude, Anthropic). I ran, tested and changed the code myself.
