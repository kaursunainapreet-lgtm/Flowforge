from streamlit_mic_recorder import speech_to_text
import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import os
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
import operator
import json
from datetime import datetime
import time
from database import (
    save_run, load_all_runs, load_agent_steps,
    load_recent_for_context, delete_run, delete_all_runs, lifetime_stats
)

load_dotenv()

st.set_page_config(page_title="FlowForge", page_icon="⚡", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

*, *::before, *::after { box-sizing: border-box; }
html, body, .stApp {
    background-color: #09090B !important;
    color: #E4E4E7 !important;
    font-family: 'Space Grotesk', sans-serif !important;
}
.forge-logo { text-align: center; padding: 2.5rem 0 0.5rem; }
.forge-logo h1 {
    font-size: 3.8rem; font-weight: 700; letter-spacing: 0.18em;
    background: linear-gradient(100deg, #FACC15 0%, #FDE68A 50%, #FACC15 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0; animation: shimmer 3s infinite linear; background-size: 200% auto;
}
@keyframes shimmer { to { background-position: 200% center; } }
.forge-logo p {
    color: #52525B; font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem; letter-spacing: 0.25em; margin: 0.3rem 0 0;
}
.section-label {
    font-family: 'JetBrains Mono', monospace; font-size: 0.7rem;
    letter-spacing: 0.18em; color: #52525B; text-transform: uppercase;
    margin: 1.5rem 0 0.7rem;
}

/* ── OBSERVABILITY DASHBOARD ── */
.obs-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.75rem;
    margin-bottom: 1rem;
}
.obs-stat {
    background: #111113;
    border: 1px solid #1E1E24;
    border-radius: 12px;
    padding: 1rem 1.1rem;
    position: relative;
    overflow: hidden;
}
.obs-stat::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: var(--accent, #FACC15);
    opacity: 0.7;
}
.obs-stat .stat-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem; letter-spacing: 0.15em;
    color: #52525B; text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.obs-stat .stat-value {
    font-size: 1.6rem; font-weight: 700;
    color: var(--accent, #FACC15);
    line-height: 1;
    font-family: 'JetBrains Mono', monospace;
}
.obs-stat .stat-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem; color: #3F3F46;
    margin-top: 0.3rem;
}

/* Agent breakdown table */
.obs-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    font-family: 'JetBrains Mono', monospace;
    margin-top: 0.5rem;
}
.obs-table th {
    text-align: left;
    color: #3F3F46;
    font-size: 0.62rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 0.5rem 0.75rem;
    border-bottom: 1px solid #1E1E24;
}
.obs-table td {
    padding: 0.55rem 0.75rem;
    border-bottom: 1px solid #111113;
    color: #A1A1AA;
    vertical-align: middle;
}
.obs-table tr:last-child td { border-bottom: none; }
.obs-table tr:hover td { background: #111113; color: #E4E4E7; }
.obs-table .agent-name { color: #D4D4D8; font-weight: 500; }
.obs-table .time-bar-wrap {
    display: flex; align-items: center; gap: 0.6rem;
}
.obs-table .time-bar {
    height: 4px; border-radius: 2px;
    background: linear-gradient(90deg, #FACC15, #FDE68A);
    min-width: 2px;
}
.obs-table .cost-pill {
    display: inline-block;
    background: #1a1f0a;
    border: 1px solid #365314;
    border-radius: 6px;
    padding: 0.1rem 0.45rem;
    color: #84cc16;
    font-size: 0.68rem;
}
.obs-table .token-in { color: #60A5FA; }
.obs-table .token-out { color: #C084FC; }

.obs-wrap {
    background: #0D0D0F;
    border: 1px solid #1E1E24;
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    margin-top: 0.5rem;
}
.obs-section-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem; letter-spacing: 0.15em;
    color: #3F3F46; text-transform: uppercase;
    margin-bottom: 0.75rem;
}
.bottleneck-tag {
    display: inline-block;
    background: #2d1a00;
    border: 1px solid #92400e;
    border-radius: 6px;
    padding: 0.1rem 0.5rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: #F59E0B;
    margin-left: 0.5rem;
}
.fastest-tag {
    display: inline-block;
    background: #052e16;
    border: 1px solid #166534;
    border-radius: 6px;
    padding: 0.1rem 0.5rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: #4ADE80;
    margin-left: 0.5rem;
}

/* Pipeline selector */
.pipeline-card {
    background: linear-gradient(135deg, #18181B 0%, #1C1C20 100%);
    border: 1px solid #2D2D35; border-radius: 14px;
    padding: 1rem 1.1rem; cursor: pointer;
    transition: all 0.25s ease; position: relative; overflow: hidden;
}
.pipeline-card::before {
    content: ''; position: absolute; inset: 0;
    background: linear-gradient(135deg, rgba(250,204,21,0.04) 0%, transparent 60%);
    opacity: 0; transition: opacity 0.25s;
}
.pipeline-card:hover { border-color: #FACC15; transform: translateY(-2px); box-shadow: 0 4px 20px rgba(250,204,21,0.1); }
.pipeline-card:hover::before { opacity: 1; }
.pipeline-card.selected {
    border-color: #FACC15;
    background: linear-gradient(135deg, #1a1a08 0%, #1C1C10 100%);
    box-shadow: 0 0 20px rgba(250,204,21,0.15), inset 0 1px 0 rgba(250,204,21,0.1);
}
.pipeline-card .p-icon { font-size: 1.4rem; }
.pipeline-card .p-name {
    font-size: 0.85rem; font-weight: 700; color: #F4F4F5;
    margin-top: 0.4rem; letter-spacing: 0.01em;
}
.pipeline-card .p-desc {
    font-size: 0.68rem; color: #52525B; margin-top: 0.2rem;
    font-family: 'JetBrains Mono', monospace; line-height: 1.4;
}
.pipeline-card.selected .p-name { color: #FACC15; }

/* Agent flow */
.agent-row {
    display: flex; gap: 0; margin: 1.4rem 0;
    align-items: stretch; flex-wrap: nowrap;
    background: linear-gradient(90deg, #0F0F11 0%, #141418 50%, #0F0F11 100%);
    border: 1px solid #1E1E24; border-radius: 16px; padding: 1rem 1.2rem;
    overflow-x: auto;
}
.agent-card {
    background: linear-gradient(145deg, #1C1C22 0%, #18181E 100%);
    border: 1px solid #2A2A35; border-radius: 12px;
    padding: 0.85rem 1rem; flex: 1; min-width: 90px; text-align: center;
    position: relative; transition: all 0.2s;
}
.agent-card:hover { border-color: #FACC15; box-shadow: 0 0 16px rgba(250,204,21,0.12); transform: translateY(-1px); }
.agent-card .icon { font-size: 1.3rem; display: block; }
.agent-card .label {
    font-size: 0.58rem; font-family: 'JetBrains Mono', monospace;
    color: #3F3F46; letter-spacing: 0.12em; text-transform: uppercase;
    margin-top: 0.35rem; display: block;
}
.agent-card .name { font-weight: 600; font-size: 0.78rem; color: #D4D4D8; margin-top: 0.15rem; display: block; }
.agent-arrow { display: flex; align-items: center; padding: 0 0.5rem; flex-shrink: 0; position: relative; }

/* Templates */
.template-card {
    background: #18181B; border: 1px solid #27272A;
    border-radius: 12px; padding: 1rem; transition: all 0.2s;
}
.template-card:hover { border-color: #FACC15; background: #1C1C1F; }
.template-card.selected { border-color: #FACC15; background: #1a1a0f; }
.template-card .t-icon { font-size: 1.5rem; margin-bottom: 0.4rem; }
.template-card .t-tag {
    font-family: 'JetBrains Mono', monospace; font-size: 0.6rem;
    color: #52525B; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.25rem;
}
.template-card .t-name { font-size: 0.82rem; font-weight: 600; color: #E4E4E7; line-height: 1.3; }

/* Memory */
.memory-card {
    background: #18181B; border: 1px solid #27272A; border-left: 3px solid #3B82F6;
    border-radius: 10px; padding: 0.9rem 1.1rem; margin-bottom: 0.6rem;
}
.memory-card .m-task { font-size: 0.85rem; font-weight: 600; color: #E4E4E7; margin-bottom: 0.3rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.memory-card .m-preview { font-size: 0.78rem; color: #71717A; line-height: 1.4; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
.memory-card .m-meta { font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; color: #3F3F46; margin-top: 0.4rem; }
.memory-badge {
    display: inline-block; background: #1e3a5f; border: 1px solid #3B82F6;
    border-radius: 6px; padding: 0.15rem 0.5rem;
    font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; color: #60A5FA; margin-left: 0.5rem;
}

/* Output sections */
.output-box {
    background: #111113; border: 1px solid #27272A; border-left: 3px solid #FACC15;
    border-radius: 12px; padding: 1.5rem; margin-top: 0.5rem;
    font-size: 0.95rem; line-height: 1.75; color: #D4D4D8; white-space: pre-wrap;
}
.agent-output-box {
    background: #111113; border: 1px solid #1C1C1F; border-radius: 10px;
    padding: 1rem 1.2rem; font-size: 0.88rem; line-height: 1.7;
    color: #A1A1AA; white-space: pre-wrap; margin-top: 0.4rem;
}
.step-trace {
    background: #0D0D0F; border: 1px solid #1C1C1F; border-radius: 8px;
    padding: 0.8rem 1rem; font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem; color: #52525B;
}
.info-strip {
    background: #18181B; border: 1px solid #27272A; border-radius: 8px;
    padding: 0.6rem 1rem; font-size: 0.82rem; color: #71717A; margin-bottom: 1rem;
}
.stTextInput > label { color: #A1A1AA !important; font-size: 0.85rem !important; }
.stTextInput input {
    background: #18181B !important; border: 1px solid #27272A !important;
    border-radius: 10px !important; color: #F4F4F5 !important;
    font-family: 'Space Grotesk', sans-serif !important; font-size: 1rem !important; padding: 0.75rem 1rem !important;
}
.stTextInput input:focus { border-color: #FACC15 !important; box-shadow: 0 0 0 2px rgba(250,204,21,0.12) !important; }
.stButton button {
    background: #18181B !important; border: 1px solid #3F3F46 !important;
    border-radius: 8px !important; color: #E4E4E7 !important;
    font-family: 'Space Grotesk', sans-serif !important; font-weight: 600 !important; transition: all 0.2s !important;
}
.stButton button:hover { border-color: #FACC15 !important; color: #FACC15 !important; }
button[kind="primary"] { background: #FACC15 !important; color: #09090B !important; border: none !important; font-weight: 700 !important; }
button[kind="primary"]:hover { background: #EAB308 !important; }
hr { border-color: #27272A !important; margin: 1.5rem 0 !important; }
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="forge-logo">
    <h1>FLOWFORGE</h1>
    <p>⚡ MULTI-AGENT AI STUDIO</p>
</div>
<hr>
""", unsafe_allow_html=True)

# ─── SESSION STATE ───
for key, val in {
    "task_value": "",
    "selected_template": None,
    "selected_pipeline": "standard",
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ─── PIPELINES ───
PIPELINES = {
    "standard": {
        "icon": "⚡", "name": "Standard",
        "desc": "Research → Write → Critic",
        "agents": [("🔍","Researcher"), ("✍️","Writer"), ("🎯","Critic")],
    },
    "analyst": {
        "icon": "📊", "name": "Deep Analyst",
        "desc": "Research → Analyse → Write → Critic",
        "agents": [("🔍","Researcher"), ("📊","Analyst"), ("✍️","Writer"), ("🎯","Critic")],
    },
    "summarizer": {
        "icon": "📝", "name": "Summarizer",
        "desc": "Research → Write → Summarize",
        "agents": [("🔍","Researcher"), ("✍️","Writer"), ("📝","Summarizer")],
    },
    "domain": {
        "icon": "🧠", "name": "Domain Expert",
        "desc": "Research → Domain Expert → Write → Critic",
        "agents": [("🔍","Researcher"), ("🧠","Domain Expert"), ("✍️","Writer"), ("🎯","Critic")],
    },
    "full": {
        "icon": "🚀", "name": "Full Pipeline",
        "desc": "All 6 agents",
        "agents": [("🔍","Researcher"), ("📊","Analyst"), ("🧠","Domain Expert"), ("✍️","Writer"), ("📝","Summarizer"), ("🎯","Critic")],
    },
}

# ─── TEMPLATES ───
TEMPLATES = [
    {"icon": "📱", "tag": "Marketing",    "name": "LinkedIn Strategy",           "prompt": "Create a full LinkedIn content strategy for a SaaS product including research, 30-day calendar, 10 post ideas, and performance tips."},
    {"icon": "🎯", "tag": "Sales",        "name": "Lead Outreach",               "prompt": "Build a B2B lead qualification framework and write 5 personalized cold outreach email templates for a software product."},
    {"icon": "💻", "tag": "Engineering",  "name": "Feature Builder Brief",       "prompt": "Write a complete software feature brief including requirements, user stories, edge cases, test scenarios, and implementation notes for a user authentication system."},
    {"icon": "📄", "tag": "Research",     "name": "Research Paper Assistant",    "prompt": "Help structure a research paper on large language models in education — include abstract, literature review outline, methodology, key arguments, and conclusion points."},
    {"icon": "🎬", "tag": "Content",      "name": "YouTube Script",              "prompt": "Write a full YouTube video script on 'How AI is changing the job market in 2025' — include hook, sections, transitions, CTA, and thumbnail brief."},
    {"icon": "📊", "tag": "Business",     "name": "Competitor Analysis",         "prompt": "Write a detailed competitor analysis report for a new project management SaaS — cover 5 competitors, feature comparison, pricing, weaknesses, and positioning strategy."},
    {"icon": "📝", "tag": "Career",       "name": "Job Application Optimizer",   "prompt": "Optimize a job application for a Senior Data Scientist role — write a tailored resume summary, cover letter, and 5 interview questions with strong answers."},
    {"icon": "🗓️", "tag": "Productivity", "name": "Meeting → Action Items",      "prompt": "Convert a typical product team meeting into structured notes, clear action items with owners, follow-up email draft, and a 1-week task tracker."},
    {"icon": "📈", "tag": "Analytics",    "name": "Data Insight Generator",      "prompt": "Analyze a hypothetical e-commerce dataset — identify key trends, write an executive summary, suggest 5 actionable business decisions, and propose KPIs to track."},
    {"icon": "🤖", "tag": "AI",           "name": "AI Product Launch Plan",      "prompt": "Create a go-to-market launch plan for an AI writing assistant — include target audience, messaging, launch timeline, growth channels, and success metrics."},
]

# ─── PRICING (Groq llama-3.1-8b-instant, per 1M tokens) ───
PRICE_INPUT_PER_M  = 0.05   # $0.05 / 1M input tokens
PRICE_OUTPUT_PER_M = 0.08   # $0.08 / 1M output tokens

# ─── LLM ───
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    st.error("⚠️ GROQ_API_KEY not found in .env")
    st.stop()

llm = ChatGroq(model="llama-3.1-8b-instant", api_key=api_key, temperature=0.5, max_tokens=512)

# ─── AGENT STATE ───
class AgentState(TypedDict):
    task: str
    research: str
    analysis: str
    domain_insight: str
    draft: str
    summary: str
    final_output: str
    steps: Annotated[list, operator.add]
    # Observability — lists parallel to agent execution order
    obs_agents:     Annotated[list, operator.add]   # agent name strings
    obs_times:      Annotated[list, operator.add]   # elapsed seconds (float)
    obs_tokens_in:  Annotated[list, operator.add]   # input token counts
    obs_tokens_out: Annotated[list, operator.add]   # output token counts

def memory_ctx():
    recent = load_recent_for_context(3)
    if not recent:
        return ""
    lines = ["\n--- PAST RUNS (context only, do not repeat) ---"]
    for i, m in enumerate(recent, 1):
        lines.append(
            f"\nRun {i} | Task: {m['task']}\n"
            f"Findings: {m['research'][:250]}...\n"
            f"Output: {m['output'][:250]}..."
        )
    return "\n".join(lines)

# ─── INSTRUMENTED INVOKE ───
def invoke_timed(prompt_text: str):
    """Call LLM, return (content, elapsed_s, tokens_in, tokens_out)."""
    msg = HumanMessage(content=prompt_text)
    t0 = time.perf_counter()
    response = llm.invoke([msg])
    elapsed = round(time.perf_counter() - t0, 2)
    # Groq returns usage in response_metadata
    usage = getattr(response, "response_metadata", {}).get("token_usage", {})
    tok_in  = usage.get("prompt_tokens", len(prompt_text) // 4)
    tok_out = usage.get("completion_tokens", len(response.content) // 4)
    return response.content.strip(), elapsed, tok_in, tok_out

# ─── AGENTS ───
def researcher_agent(state):
    prompt = (
        f"Research specialist. Give EXACTLY 4 bullet points of key facts for this task. "
        f"Each bullet: max 15 words. No intro, no outro, bullets only.\n\nTask: {state['task']}"
        f"{memory_ctx()}"
    )
    content, elapsed, tok_in, tok_out = invoke_timed(prompt)
    return {
        "research": content, "steps": ["✅ Researcher — context gathered"],
        "obs_agents": ["Researcher"], "obs_times": [elapsed],
        "obs_tokens_in": [tok_in], "obs_tokens_out": [tok_out],
    }

def analyst_agent(state):
    prompt = (
        f"Data analyst. From the research, output EXACTLY:\n"
        f"• Insight 1: [one sentence]\n• Insight 2: [one sentence]\n• Insight 3: [one sentence]\n"
        f"• Risk: [one sentence]\n• Direction: [one sentence]\n"
        f"No extra text. Fill in the brackets.\n\nTask: {state['task']}\nResearch: {state['research']}"
    )
    content, elapsed, tok_in, tok_out = invoke_timed(prompt)
    return {
        "analysis": content, "steps": ["✅ Analyst — insights extracted"],
        "obs_agents": ["Analyst"], "obs_times": [elapsed],
        "obs_tokens_in": [tok_in], "obs_tokens_out": [tok_out],
    }

def domain_expert_agent(state):
    prompt = (
        f"Domain expert. Give 3 specialist tips for this task that a non-expert would miss. "
        f"Each tip: one sentence, max 20 words. Numbered list only, no padding.\n\n"
        f"Task: {state['task']}\nContext: {state['research']}"
    )
    content, elapsed, tok_in, tok_out = invoke_timed(prompt)
    return {
        "domain_insight": content, "steps": ["✅ Domain Expert — specialist insights added"],
        "obs_agents": ["Domain Expert"], "obs_times": [elapsed],
        "obs_tokens_in": [tok_in], "obs_tokens_out": [tok_out],
    }

def writer_agent(state):
    context = state['research']
    if state.get("analysis"): context += f"\nAnalysis: {state['analysis']}"
    if state.get("domain_insight"): context += f"\nExpert tips: {state['domain_insight']}"
    prompt = (
        f"Expert writer. Write focused, structured content for the task below. "
        f"Use headers and bullets where helpful. Be direct — no filler, no restating the task, "
        f"no intro/outro paragraphs. Max 300 words.\n\n"
        f"Task: {state['task']}\nContext:\n{context}"
        f"{memory_ctx()}"
    )
    content, elapsed, tok_in, tok_out = invoke_timed(prompt)
    return {
        "draft": content, "steps": ["✅ Writer — draft created"],
        "obs_agents": ["Writer"], "obs_times": [elapsed],
        "obs_tokens_in": [tok_in], "obs_tokens_out": [tok_out],
    }

def summarizer_agent(state):
    prompt = (
        f"Summarizer. From the draft below output EXACTLY:\n"
        f"**Summary:** [2 sentences max]\n"
        f"**Key Points:** [3 bullets, max 12 words each]\n"
        f"**Next Step:** [1 action sentence]\n"
        f"Nothing else.\n\nDraft:\n{state['draft']}"
    )
    content, elapsed, tok_in, tok_out = invoke_timed(prompt)
    return {
        "summary": content, "steps": ["✅ Summarizer — summary created"],
        "obs_agents": ["Summarizer"], "obs_times": [elapsed],
        "obs_tokens_in": [tok_in], "obs_tokens_out": [tok_out],
    }

def critic_agent(state):
    src = state.get("summary") or state["draft"]
    prompt = (
        f"Editor. Return ONLY the final polished version of the content below. "
        f"Remove any redundancy, tighten every sentence. No commentary, no preamble. "
        f"Keep it under 250 words.\n\n{src}"
    )
    content, elapsed, tok_in, tok_out = invoke_timed(prompt)
    return {
        "final_output": content, "steps": ["✅ Critic — output polished"],
        "obs_agents": ["Critic"], "obs_times": [elapsed],
        "obs_tokens_in": [tok_in], "obs_tokens_out": [tok_out],
    }

# ─── BUILD GRAPH PER PIPELINE ───
def build_graph(pipeline_key):
    g = StateGraph(AgentState)
    g.add_node("Researcher",  researcher_agent)
    g.add_node("Analyst",     analyst_agent)
    g.add_node("DomainExpert",domain_expert_agent)
    g.add_node("Writer",      writer_agent)
    g.add_node("Summarizer",  summarizer_agent)
    g.add_node("Critic",      critic_agent)

    if pipeline_key == "standard":
        g.set_entry_point("Researcher")
        g.add_edge("Researcher", "Writer")
        g.add_edge("Writer", "Critic")
        g.add_edge("Critic", END)
    elif pipeline_key == "analyst":
        g.set_entry_point("Researcher")
        g.add_edge("Researcher", "Analyst")
        g.add_edge("Analyst", "Writer")
        g.add_edge("Writer", "Critic")
        g.add_edge("Critic", END)
    elif pipeline_key == "summarizer":
        g.set_entry_point("Researcher")
        g.add_edge("Researcher", "Writer")
        g.add_edge("Writer", "Summarizer")
        g.add_edge("Summarizer", "Critic")
        g.add_edge("Critic", END)
    elif pipeline_key == "domain":
        g.set_entry_point("Researcher")
        g.add_edge("Researcher", "DomainExpert")
        g.add_edge("DomainExpert", "Writer")
        g.add_edge("Writer", "Critic")
        g.add_edge("Critic", END)
    elif pipeline_key == "full":
        g.set_entry_point("Researcher")
        g.add_edge("Researcher", "Analyst")
        g.add_edge("Analyst", "DomainExpert")
        g.add_edge("DomainExpert", "Writer")
        g.add_edge("Writer", "Summarizer")
        g.add_edge("Summarizer", "Critic")
        g.add_edge("Critic", END)

    return g.compile()

# ─── OBSERVABILITY RENDERER ───
def render_observability(result: dict):
    agents    = result.get("obs_agents", [])
    times     = result.get("obs_times", [])
    tok_ins   = result.get("obs_tokens_in", [])
    tok_outs  = result.get("obs_tokens_out", [])

    if not agents:
        return

    total_time     = sum(times)
    total_tok_in   = sum(tok_ins)
    total_tok_out  = sum(tok_outs)
    total_tokens   = total_tok_in + total_tok_out
    cost_usd       = (total_tok_in / 1_000_000) * PRICE_INPUT_PER_M \
                   + (total_tok_out / 1_000_000) * PRICE_OUTPUT_PER_M

    max_time = max(times) if times else 1

    # ── Summary stats ──
    st.markdown(f"""
    <div class="obs-grid">
        <div class="obs-stat" style="--accent:#FACC15">
            <div class="stat-label">Total Time</div>
            <div class="stat-value">{total_time:.1f}s</div>
            <div class="stat-sub">{len(agents)} agent{'s' if len(agents)!=1 else ''} in sequence</div>
        </div>
        <div class="obs-stat" style="--accent:#60A5FA">
            <div class="stat-label">Tokens In</div>
            <div class="stat-value">{total_tok_in:,}</div>
            <div class="stat-sub">prompt tokens consumed</div>
        </div>
        <div class="obs-stat" style="--accent:#C084FC">
            <div class="stat-label">Tokens Out</div>
            <div class="stat-value">{total_tok_out:,}</div>
            <div class="stat-sub">completion tokens generated</div>
        </div>
        <div class="obs-stat" style="--accent:#4ADE80">
            <div class="stat-label">Est. Cost</div>
            <div class="stat-value">${cost_usd:.5f}</div>
            <div class="stat-sub">{total_tokens:,} total tokens</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Per-agent breakdown ──
    slowest_idx = times.index(max(times)) if times else -1
    fastest_idx = times.index(min(times)) if times else -1

    rows_html = ""
    for i, (agent, t, ti, to) in enumerate(zip(agents, times, tok_ins, tok_outs)):
        bar_pct   = int((t / max_time) * 120) if max_time else 0
        agent_cost = ((ti / 1_000_000) * PRICE_INPUT_PER_M
                    + (to / 1_000_000) * PRICE_OUTPUT_PER_M)
        badge = ""
        if i == slowest_idx and len(agents) > 1:
            badge = '<span class="bottleneck-tag">bottleneck</span>'
        elif i == fastest_idx and len(agents) > 1:
            badge = '<span class="fastest-tag">fastest</span>'

        rows_html += f"""
        <tr>
            <td class="agent-name">{agent}{badge}</td>
            <td>
                <div class="time-bar-wrap">
                    <div class="time-bar" style="width:{bar_pct}px"></div>
                    <span>{t:.2f}s</span>
                </div>
            </td>
            <td class="token-in">{ti:,}</td>
            <td class="token-out">{to:,}</td>
            <td><span class="cost-pill">${agent_cost:.6f}</span></td>
        </tr>
        """

    st.markdown(f"""
    <div class="obs-wrap">
        <div class="obs-section-title">Per-agent breakdown</div>
        <table class="obs-table">
            <thead>
                <tr>
                    <th>Agent</th>
                    <th>Latency</th>
                    <th>Tokens In</th>
                    <th>Tokens Out</th>
                    <th>Cost (USD)</th>
                </tr>
            </thead>
            <tbody>{rows_html}</tbody>
        </table>
    </div>
    """, unsafe_allow_html=True)


# ─── SIDEBAR: PERSISTENT MEMORY ───
with st.sidebar:
    all_runs = load_all_runs(50)
    mem_count = len(all_runs)

    st.markdown(f"""
    <div class="section-label">
        🧠 Agent Memory
        <span class="memory-badge">{mem_count} run{'s' if mem_count != 1 else ''}</span>
    </div>
    """, unsafe_allow_html=True)

    # Lifetime stats strip
    stats = lifetime_stats()
    if stats.get("total_runs"):
        st.markdown(f"""
        <div style="background:#0D0D0F;border:1px solid #1E1E24;border-radius:10px;
                    padding:0.7rem 1rem;margin-bottom:0.8rem;
                    display:grid;grid-template-columns:1fr 1fr;gap:0.4rem;">
            <div>
                <div style="font-family:JetBrains Mono,monospace;font-size:0.58rem;
                            color:#3F3F46;text-transform:uppercase;letter-spacing:0.12em;">
                    Total Runs
                </div>
                <div style="font-size:1.1rem;font-weight:700;color:#FACC15;
                            font-family:JetBrains Mono,monospace;">
                    {stats['total_runs']}
                </div>
            </div>
            <div>
                <div style="font-family:JetBrains Mono,monospace;font-size:0.58rem;
                            color:#3F3F46;text-transform:uppercase;letter-spacing:0.12em;">
                    Total Tokens
                </div>
                <div style="font-size:1.1rem;font-weight:700;color:#60A5FA;
                            font-family:JetBrains Mono,monospace;">
                    {int(stats.get('total_tokens') or 0):,}
                </div>
            </div>
            <div>
                <div style="font-family:JetBrains Mono,monospace;font-size:0.58rem;
                            color:#3F3F46;text-transform:uppercase;letter-spacing:0.12em;">
                    Total Cost
                </div>
                <div style="font-size:1.1rem;font-weight:700;color:#4ADE80;
                            font-family:JetBrains Mono,monospace;">
                    ${float(stats.get('total_cost') or 0):.4f}
                </div>
            </div>
            <div>
                <div style="font-family:JetBrains Mono,monospace;font-size:0.58rem;
                            color:#3F3F46;text-transform:uppercase;letter-spacing:0.12em;">
                    Compute Time
                </div>
                <div style="font-size:1.1rem;font-weight:700;color:#C084FC;
                            font-family:JetBrains Mono,monospace;">
                    {float(stats.get('total_time') or 0):.1f}s
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    if not all_runs:
        st.markdown(
            "<div style='color:#3F3F46;font-size:0.82rem;"
            "font-family:JetBrains Mono,monospace;'>No runs yet.</div>",
            unsafe_allow_html=True,
        )
    else:
        for run in all_runs:
            pipe_name = PIPELINES.get(run.get("pipeline", "standard"), {}).get("name", "Standard")
            cost_str  = f"${float(run.get('cost_usd') or 0):.5f}"
            time_str  = f"{float(run.get('total_time_s') or 0):.1f}s"
            run_id    = run["id"]

            st.markdown(f"""
            <div class="memory-card">
                <div class="m-task">
                    #{run_id} {run['task'][:50]}{'...' if len(run['task'])>50 else ''}
                </div>
                <div class="m-preview">{run['output'][:120]}...</div>
                <div class="m-meta">
                    {pipe_name} · {run['created_at']} · {time_str} · {cost_str}
                </div>
            </div>
            """, unsafe_allow_html=True)

            ca, cb = st.columns(2)
            with ca:
                if st.button("↩ Reload", key=f"reload_{run_id}", use_container_width=True):
                    st.session_state.task_value = run["task"]
                    st.session_state.selected_template = None
                    st.rerun()
            with cb:
                if st.button("🗑 Delete", key=f"del_{run_id}", use_container_width=True):
                    delete_run(run_id)
                    st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🗑 Clear All Memory", use_container_width=True):
            delete_all_runs()
            st.rerun()

# ─── MAIN ───

# Pipeline selector
st.markdown('<div class="section-label">🔧 Choose Pipeline</div>', unsafe_allow_html=True)
pcols = st.columns(len(PIPELINES))
for i, (key, p) in enumerate(PIPELINES.items()):
    with pcols[i]:
        is_sel = st.session_state.selected_pipeline == key
        st.markdown(f"""
        <div class="pipeline-card {'selected' if is_sel else ''}">
            <div class="p-icon">{p['icon']}</div>
            <div class="p-name">{p['name']}</div>
            <div class="p-desc">{p['desc']}</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Select", key=f"pipe_{key}", use_container_width=True):
            st.session_state.selected_pipeline = key
            st.rerun()

# Active pipeline agent flow
active = PIPELINES[st.session_state.selected_pipeline]
flow_html = '<div class="agent-row">'
for j, (icon, name) in enumerate(active["agents"]):
    flow_html += (
        f'<div class="agent-card">'
        f'<span class="icon">{icon}</span>'
        f'<span class="label">Agent {j+1}</span>'
        f'<span class="name">{name}</span>'
        f'</div>'
    )
    if j < len(active["agents"]) - 1:
        flow_html += (
            '<div class="agent-arrow">'
            '<svg width="36" height="16" viewBox="0 0 36 16" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<line x1="0" y1="8" x2="28" y2="8" stroke="url(#ag)" stroke-width="1.5"/>'
            '<polygon points="26,4 34,8 26,12" fill="#FACC15" opacity="0.7"/>'
            '<defs><linearGradient id="ag" x1="0" y1="0" x2="1" y2="0">'
            '<stop offset="0%" stop-color="#2A2A35"/>'
            '<stop offset="100%" stop-color="#FACC15" stop-opacity="0.8"/>'
            '</linearGradient></defs>'
            '</svg>'
            '</div>'
        )
flow_html += '</div>'
st.markdown(flow_html, unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

# Template gallery
st.markdown('<div class="section-label">⚡ Template Gallery</div>', unsafe_allow_html=True)
cols = st.columns(5)
for i, t in enumerate(TEMPLATES):
    with cols[i % 5]:
        is_selected = st.session_state.selected_template == i
        st.markdown(f"""
        <div class="{'template-card selected' if is_selected else 'template-card'}">
            <div class="t-icon">{t['icon']}</div>
            <div class="t-tag">{t['tag']}</div>
            <div class="t-name">{t['name']}</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Use", key=f"tpl_{i}", use_container_width=True):
            st.session_state.selected_template = i
            st.session_state.task_value = t["prompt"]
            st.rerun()

st.markdown("<hr>", unsafe_allow_html=True)

# Voice
voice_transcript = speech_to_text(
    language="en", start_prompt="🎙️ Voice Input", stop_prompt="⏹ Stop",
    just_once=True, use_container_width=False, key="voice"
)
if voice_transcript:
    st.session_state.task_value = voice_transcript
    st.session_state.selected_template = None

# Task input
task = st.text_input(
    "TASK — type, speak, or pick a template above",
    value=st.session_state.task_value,
    placeholder="e.g. Write a competitor analysis for a project management SaaS",
)
if task != st.session_state.task_value:
    st.session_state.task_value = task
    st.session_state.selected_template = None

st.markdown("""
<div class="info-strip">
💡 Choose a pipeline above → pick a template or type your task → run. &nbsp;|&nbsp;
🧠 Memory active — past runs inform current agents. &nbsp;|&nbsp; 🌐 Voice: <b>Chrome only</b>.
</div>
""", unsafe_allow_html=True)

# ─── RUN ───
if task:
    forge_app = build_graph(st.session_state.selected_pipeline)

    with st.spinner(f"⚡ {active['name']} pipeline running — {len(active['agents'])} agents..."):
        result = forge_app.invoke({
            "task": task,
            "research": "", "analysis": "", "domain_insight": "",
            "draft": "", "summary": "", "final_output": "",
            "steps": ["🚀 Pipeline started"],
            "obs_agents": [], "obs_times": [],
            "obs_tokens_in": [], "obs_tokens_out": [],
        })

    final    = result.get("final_output", "No output generated.")
    research = result.get("research", "")

    # Compute summary obs stats
    times_list   = result.get("obs_times", [])
    tok_in_list  = result.get("obs_tokens_in", [])
    tok_out_list = result.get("obs_tokens_out", [])
    total_cost   = (
        (sum(tok_in_list) / 1_000_000) * PRICE_INPUT_PER_M
        + (sum(tok_out_list) / 1_000_000) * PRICE_OUTPUT_PER_M
    )

    # ── Persist to SQLite ──
    save_run(
        task           = task,
        pipeline       = st.session_state.selected_pipeline,
        research       = research,
        analysis       = result.get("analysis", ""),
        domain_insight = result.get("domain_insight", ""),
        summary        = result.get("summary", ""),
        output         = final,
        obs_agents     = result.get("obs_agents", []),
        obs_times      = times_list,
        obs_tokens_in  = tok_in_list,
        obs_tokens_out = tok_out_list,
        cost_usd       = total_cost,
    )

    # ── Observability Dashboard ──
    with st.expander("📡 Observability Dashboard", expanded=True):
        render_observability(result)

    # ── Agent Trace ──
    with st.expander("🔍 Agent Trace", expanded=False):
        st.markdown(
            "<div class='step-trace'>" + "<br>".join(result.get("steps", [])) + "</div>",
            unsafe_allow_html=True
        )

    # ── Per-agent outputs ──
    with st.expander("📋 Intermediate Agent Outputs", expanded=False):
        if result.get("research"):
            st.markdown("**🔍 Researcher**")
            st.markdown(f"<div class='agent-output-box'>{result['research']}</div>", unsafe_allow_html=True)
        if result.get("analysis"):
            st.markdown("**📊 Analyst**")
            st.markdown(f"<div class='agent-output-box'>{result['analysis']}</div>", unsafe_allow_html=True)
        if result.get("domain_insight"):
            st.markdown("**🧠 Domain Expert**")
            st.markdown(f"<div class='agent-output-box'>{result['domain_insight']}</div>", unsafe_allow_html=True)
        if result.get("summary"):
            st.markdown("**📝 Summarizer**")
            st.markdown(f"<div class='agent-output-box'>{result['summary']}</div>", unsafe_allow_html=True)

    # ── Final output ──
    st.markdown("**✅ Final Output**")
    st.markdown(f"<div class='output-box'>{final}</div>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("🔊 Read Aloud", use_container_width=True, type="primary"):
            safe_text = json.dumps(final)
            st.components.v1.html(
                "<script>const txt=" + safe_text + ";window.speechSynthesis.cancel();"
                "const u=new SpeechSynthesisUtterance(txt);u.rate=0.92;u.pitch=1.0;"
                "window.speechSynthesis.speak(u);</script>", height=0
            )
    with c2:
        if st.button("⏹ Stop Audio", use_container_width=True):
            st.components.v1.html("<script>window.speechSynthesis.cancel();</script>", height=0)
    with c3:
        # Copy to clipboard
        safe_copy = json.dumps(final)
        copy_id   = "copy_btn_main"
        st.components.v1.html(
            f"""<script>
            function copyOutput(){{
                navigator.clipboard.writeText({safe_copy}).then(()=>{{
                    const b=document.getElementById('{copy_id}');
                    b.innerText='✅ Copied!'; setTimeout(()=>b.innerText='📋 Copy Output',1800);
                }});
            }}
            </script>
            <button id="{copy_id}" onclick="copyOutput()"
                style="width:100%;padding:0.45rem 0;background:#18181B;border:1px solid #3F3F46;
                border-radius:8px;color:#E4E4E7;font-family:Space Grotesk,sans-serif;
                font-size:0.9rem;font-weight:600;cursor:pointer;">
                📋 Copy Output
            </button>""",
            height=42,
        )
    with c4:
        st.download_button(
            "⬇️ Download .md", data=final,
            file_name="flowforge_output.md", mime="text/markdown",
            use_container_width=True
        )