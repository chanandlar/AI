# AI Agents from Scratch

Vanilla AI agents built without frameworks — just Python and an LLM API.

## Setup

1. Clone the repo
2. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Set your OpenRouter API key:
   ```bash
   export OPENROUTER_API_KEY="your-key-here"
   ```

## Agents

### Research Agent (`agents/vanilla-agents/research_agent.py`)

A ReAct-style agent that answers research questions using Wikipedia search and a calculator. Features context summarization to manage token usage over long conversations.

**Run:**
```bash
python agents/vanilla-agents/research_agent.py "Who was Albert Einstein?"
python agents/vanilla-agents/research_agent.py "Who lived longer — Einstein or Newton? By how many years?"
```
