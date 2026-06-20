# ⚡ FlowForge — Multi-Agent AI Studio

> Chain specialized AI agents into production pipelines. Research → Analyse → Write → Critique — in seconds.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-flowforge.streamlit.app-FACC15?style=for-the-badge&logo=streamlit&logoColor=black)](https://flowforge-qqsqo5cowrb3km4bpsutcb.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-4F46E5?style=for-the-badge)
![Groq](https://img.shields.io/badge/Groq-LLaMA%203.1-00A67E?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

---

## 🚀 Live Demo

**[flowforge-qqsqo5cowrb3km4bpsutcb.streamlit.app](https://flowforge-qqsqo5cowrb3km4bpsutcb.streamlit.app)**

---

## What is FlowForge?

FlowForge is a multi-agent AI studio that lets you run configurable agent pipelines on any task. Instead of prompting a single LLM, FlowForge chains multiple specialized agents — each with a distinct role — and passes their outputs forward through the pipeline. The result is richer, more structured, and more reliable than a single-shot prompt.

---

## Features

- **5 Agent Pipelines** — Standard, Deep Analyst, Summarizer, Domain Expert, and Full (all 6 agents)
- **6 Specialized Agents** — Researcher, Analyst, Domain Expert, Writer, Summarizer, Critic
- **Observability Dashboard** — real-time token count, latency per agent, cost estimate, bottleneck detection
- **Persistent Memory** — SQLite-backed cross-session memory; agents use past runs as context
- **Lifetime Stats** — total runs, tokens consumed, compute time, and cost tracked across all sessions
- **10 Built-in Templates** — LinkedIn strategy, competitor analysis, YouTube scripts, job applications, and more
- **Voice Input** — speak your task directly (Chrome)
- **Copy, Download, Read Aloud** — multiple output export options

---

## Agent Pipelines

| Pipeline | Agents | Best For |
|---|---|---|
| Standard | Researcher → Writer → Critic | Quick, clean output |
| Deep Analyst | + Analyst | Data-heavy or strategic tasks |
| Summarizer | + Summarizer | Condensed briefs |
| Domain Expert | + Domain Expert | Technical or specialist topics |
| Full | All 6 agents | Maximum depth and quality |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent Orchestration | LangGraph |
| LLM Inference | Groq (LLaMA 3.1 8B Instant) |
| LLM Abstractions | LangChain |
| Persistent Memory | SQLite (built-in, zero dependencies) |
| UI | Streamlit |
| Voice Input | streamlit-mic-recorder |

---

## Project Structure

```
flowforge/
├── app.py            # Main Streamlit app — UI, pipelines, agents
├── database.py       # SQLite memory layer — save, load, delete runs
├── requirements.txt  # Python dependencies
├── .env              # API keys (never committed)
└── .gitignore
```

---

## Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/kaursunainapreet-lgtm/flowforge.git
cd flowforge

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your Groq API key
echo "GROQ_API_KEY=your_key_here" > .env

# 5. Run
streamlit run app.py
```

Get a free Groq API key at [console.groq.com](https://console.groq.com)
> ⚠️ Hosted on Groq's free tier — if you hit a rate limit error,
> wait 60 seconds and try the Standard pipeline instead of Full.

---

## How the Memory System Works

Every pipeline run is saved to a local SQLite database (`flowforge_memory.db`) with:
- Full task, research, and output text
- Per-agent token counts and latency
- Pipeline type and timestamp
- Estimated cost in USD

On every new run, the 3 most recent runs are injected into the Researcher and Writer agents as context — so the system genuinely learns from what it has already done.

> 💾 Memory fully persists locally across restarts. On Streamlit Cloud, memory persists for the duration of the active session.

---

## Observability Dashboard

After every run, FlowForge shows:
- **Total wall-clock time** for the pipeline
- **Tokens in / out** per agent and in total
- **Estimated cost** per agent and total (based on Groq pricing)
- **Bottleneck** and **fastest** agent automatically flagged
- **Lifetime stats** — cumulative across all runs ever

---

## License

MIT — free to use, modify, and build on.

---

*Built with LangGraph, Groq, and Streamlit.*
