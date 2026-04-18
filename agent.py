"""
agent.py
─────────────────────────────────────────────────────────────────────────────
Loan Eligibility AI Agent
─────────────────────────
Architecture
  • LangGraph StateGraph with MemorySaver drives the multi-step conversation
  • Ollama (llama3.2:1b) generates natural questions at every step
  • The rule engine (evaluator.py) is called as a TOOL — the LLM never
    decides eligibility, it only collects data and explains results
  • Conditional edges handle:
      – Validation errors  → loop back to same question node
      – Edit requests      → jump to any field node
      – Happy path         → advance to next node

Public API (used by app.py)
  new_session(thread_id)              → greeting string
  submit_answer(user_input, thread_id) → (response, is_done, node_name)
  submit_followup_question(q, thread_id) → answer string
  get_confirm_state(thread_id)        → dict of current profile values
  ASK_NODES                           → list of ask node names
"""

from __future__ import annotations

import json
import re
from typing import TypedDict, Optional

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_ollama import OllamaLLM, ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from evaluator import (
    CustomerProfile,
    EvaluationResult,
    evaluate_loan_eligibility,
    calculate_nudges,
    build_qa_system_prompt,
    normalize_loan_type,
    normalize_employment_type,
)


# ── LLM setup ─────────────────────────────────────────────────────────────────
LLM      = OllamaLLM(model="llama3.2:1b",   temperature=0.4)
CHAT_LLM = ChatOllama(model="llama3.2:1b",   temperature=0.4)


def _llm(prompt: str, fallback: str) -> str:
    try:
        return LLM.invoke(prompt).strip()
    except Exception:
        return fallback


def _llm_chat(system: str, history: list[dict], user_message: str) -> str:
    try:
        messages = [SystemMessage(content=system)]
        for turn in history:
            if turn["role"] == "user":
                messages.append(HumanMessage(content=turn["content"]))
            else:
                messages.append(AIMessage(content=turn["content"]))
        messages.append(HumanMessage(content=user_message))
        return CHAT_LLM.invoke(messages).content.strip()
    except Exception:
        return "⚠️ AI temporarily unavailable. Please try again."


# ── State schema ───────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    # Profile fields
    name:             Optional[str]
    age:              Optional[int]
    monthly_income:   Optional[float]
    credit_score:     Optional[int]
    employment_type:  Optional[str]
    employment_years: Optional[float]
    existing_emis:    Optional[float]
    loan_type:        Optional[str]
    loan_amount:      Optional[float]

    # Conversation control
    current_question: str
    user_input:       str
    error_msg:        str
    retry_target:     str   # non-empty → jump to this node
    result_text:      str
    confirming:       bool
    done:             bool

    # Q&A after evaluation
    qa_system_prompt: str
    qa_history:       list


def _blank() -> dict:
    return dict(
        name=None, age=None, monthly_income=None, credit_score=None,
        employment_type=None, employment_years=None, existing_emis=None,
        loan_type=None, loan_amount=None,
        current_question="", user_input="",
        error_msg="", retry_target="", result_text="",
        confirming=False, done=False,
        qa_system_prompt="", qa_history=[],
    )


# ── LLM question generators ────────────────────────────────────────────────────
# Each function asks the LLM to produce exactly one short, warm, professional
# question. A hardcoded fallback is used if Ollama is unavailable.

def _generate_question(field_label: str, hint: str, name: Optional[str], fallback: str, is_first: bool = False) -> str:
    name_part = f"Address the customer as {name}. " if name else ""
    if is_first:
        prompt = (
            "You are a professional, friendly Indian bank loan officer chatbot. "
            "Greet the customer warmly in one sentence, then ask for their full name. "
            "Reply with ONLY the greeting and question — no extra commentary, no lists."
        )
    else:
        prompt = (
            f"You are a professional, friendly Indian bank loan officer chatbot. "
            f"{name_part}"
            f"Ask the customer for their {field_label} in one short, polite sentence. "
            f"Acceptable values: {hint}. "
            f"Reply with ONLY the question — nothing else, no preamble, no explanation."
        )
    return _llm(prompt, fallback)


# ── ASK nodes (generate question, pause for user input) ───────────────────────

def node_ask_name(state: AgentState) -> AgentState:
    q = _generate_question(
        "full name", "any name", None,
        "👋 Welcome! I'm your Loan Eligibility Assistant. Let's get started — what is your full name?",
        is_first=True,
    )
    prefix = f"⚠️ {state['error_msg']}\n\n" if state.get("error_msg") else ""
    return {**state, "current_question": prefix + q, "error_msg": "", "retry_target": ""}


def node_ask_age(state: AgentState) -> AgentState:
    q = _generate_question(
        "age", "a number between 21 and 60",
        state.get("name"),
        "What is your age?",
    )
    prefix = f"⚠️ {state['error_msg']}\n\n" if state.get("error_msg") else ""
    return {**state, "current_question": prefix + q, "error_msg": "", "retry_target": ""}


def node_ask_income(state: AgentState) -> AgentState:
    q = _generate_question(
        "monthly income in Indian Rupees", "a positive number e.g. 45000",
        state.get("name"),
        "What is your monthly income (₹)?",
    )
    prefix = f"⚠️ {state['error_msg']}\n\n" if state.get("error_msg") else ""
    return {**state, "current_question": prefix + q, "error_msg": "", "retry_target": ""}


def node_ask_credit(state: AgentState) -> AgentState:
    q = _generate_question(
        "credit score", "a number between 300 and 900",
        state.get("name"),
        "What is your credit score? (300–900)",
    )
    prefix = f"⚠️ {state['error_msg']}\n\n" if state.get("error_msg") else ""
    return {**state, "current_question": prefix + q, "error_msg": "", "retry_target": ""}


def node_ask_employment(state: AgentState) -> AgentState:
    q = _generate_question(
        "employment type", "salaried / self-employed / business",
        state.get("name"),
        "What is your employment type? (salaried / self-employed / business)",
    )
    prefix = f"⚠️ {state['error_msg']}\n\n" if state.get("error_msg") else ""
    return {**state, "current_question": prefix + q, "error_msg": "", "retry_target": ""}


def node_ask_years(state: AgentState) -> AgentState:
    q = _generate_question(
        "years of work experience or business tenure", "a number e.g. 3 or 1.5",
        state.get("name"),
        "How many years have you been employed or running your business?",
    )
    prefix = f"⚠️ {state['error_msg']}\n\n" if state.get("error_msg") else ""
    return {**state, "current_question": prefix + q, "error_msg": "", "retry_target": ""}


def node_ask_emis(state: AgentState) -> AgentState:
    q = _generate_question(
        "total existing monthly EMIs in rupees", "0 if none, otherwise e.g. 8000",
        state.get("name"),
        "What is your total existing monthly EMI amount (₹)? Enter 0 if none.",
    )
    prefix = f"⚠️ {state['error_msg']}\n\n" if state.get("error_msg") else ""
    return {**state, "current_question": prefix + q, "error_msg": "", "retry_target": ""}


def node_ask_loan_type(state: AgentState) -> AgentState:
    q = _generate_question(
        "loan type they are applying for", "personal loan / home loan / car loan",
        state.get("name"),
        "Which loan type are you applying for? (personal loan / home loan / car loan)",
    )
    prefix = f"⚠️ {state['error_msg']}\n\n" if state.get("error_msg") else ""
    return {**state, "current_question": prefix + q, "error_msg": "", "retry_target": ""}


def node_ask_loan_amount(state: AgentState) -> AgentState:
    q = _generate_question(
        "desired loan amount in rupees", "a positive number e.g. 500000",
        state.get("name"),
        "What loan amount are you looking for (₹)?",
    )
    prefix = f"⚠️ {state['error_msg']}\n\n" if state.get("error_msg") else ""
    return {**state, "current_question": prefix + q, "error_msg": "", "retry_target": ""}


ASK_NODES = [
    "ask_name", "ask_age", "ask_income", "ask_credit",
    "ask_employment", "ask_years", "ask_emis",
    "ask_loan_type", "ask_loan_amount",
]


# ── COLLECT nodes (validate input, route or store) ─────────────────────────────

def node_collect_name(state: AgentState) -> AgentState:
    v = state["user_input"].strip()
    if not v or len(v) < 2:
        return {**state, "error_msg": "Please enter your full name (at least 2 characters).", "user_input": ""}
    return {**state, "name": v.title(), "error_msg": "", "retry_target": "", "user_input": ""}


def node_collect_age(state: AgentState) -> AgentState:
    raw = state["user_input"].replace(",", "").strip()
    try:
        v = int(float(raw))
        if v < 18 or v > 80:
            return {**state, "error_msg": "Age must be between 18 and 80.", "user_input": ""}
        return {**state, "age": v, "error_msg": "", "retry_target": "", "user_input": ""}
    except ValueError:
        return {**state, "error_msg": "Please enter a valid number for age.", "user_input": ""}


def node_collect_income(state: AgentState) -> AgentState:
    raw = state["user_input"].replace(",", "").replace("₹", "").strip()
    try:
        v = float(raw)
        if v <= 0:
            return {**state, "error_msg": "Income must be a positive number.", "user_input": ""}
        return {**state, "monthly_income": v, "error_msg": "", "retry_target": "", "user_input": ""}
    except ValueError:
        return {**state, "error_msg": "Please enter a valid number for monthly income.", "user_input": ""}


def node_collect_credit(state: AgentState) -> AgentState:
    raw = state["user_input"].replace(",", "").strip()
    try:
        v = int(float(raw))
        if v < 300 or v > 900:
            return {**state, "error_msg": "Credit score must be between 300 and 900.", "user_input": ""}
        return {**state, "credit_score": v, "error_msg": "", "retry_target": "", "user_input": ""}
    except ValueError:
        return {**state, "error_msg": "Please enter a valid credit score (300–900).", "user_input": ""}


def node_collect_employment(state: AgentState) -> AgentState:
    v = normalize_employment_type(state["user_input"])
    if v not in ("salaried", "self-employed", "business"):
        return {**state,
                "error_msg": "Please enter: salaried / self-employed / business",
                "user_input": ""}
    return {**state, "employment_type": v, "error_msg": "", "retry_target": "", "user_input": ""}


def node_collect_years(state: AgentState) -> AgentState:
    raw = state["user_input"].replace(",", "").strip()
    try:
        v = float(raw)
        if v < 0:
            return {**state, "error_msg": "Experience cannot be negative.", "user_input": ""}
        return {**state, "employment_years": v, "error_msg": "", "retry_target": "", "user_input": ""}
    except ValueError:
        return {**state, "error_msg": "Please enter a valid number for years of experience.", "user_input": ""}


def node_collect_emis(state: AgentState) -> AgentState:
    raw = state["user_input"].replace(",", "").replace("₹", "").strip()
    try:
        v = float(raw)
        if v < 0:
            return {**state, "error_msg": "EMI amount cannot be negative.", "user_input": ""}
        return {**state, "existing_emis": v, "error_msg": "", "retry_target": "", "user_input": ""}
    except ValueError:
        return {**state, "error_msg": "Please enter a valid EMI amount (or 0 if none).", "user_input": ""}


def node_collect_loan_type(state: AgentState) -> AgentState:
    v = normalize_loan_type(state["user_input"])
    if not v:
        return {**state,
                "error_msg": "Please enter: personal loan / home loan / car loan",
                "user_input": ""}
    return {**state, "loan_type": v, "error_msg": "", "retry_target": "", "user_input": ""}


def node_collect_loan_amount(state: AgentState) -> AgentState:
    raw = state["user_input"].replace(",", "").replace("₹", "").strip()
    try:
        v = float(raw)
        if v <= 0:
            return {**state, "error_msg": "Loan amount must be a positive number.", "user_input": ""}
        return {**state, "loan_amount": v, "error_msg": "", "retry_target": "", "user_input": ""}
    except ValueError:
        return {**state, "error_msg": "Please enter a valid loan amount.", "user_input": ""}


# ── Routing helpers ────────────────────────────────────────────────────────────

def _route_after_collect(error_node: str, ok_node: str):
    """Return routing function for a collect node."""
    def route(state: AgentState) -> str:
        if state.get("error_msg"):
            return error_node          # re-ask same field
        if state.get("retry_target"):
            return state["retry_target"]  # jump to edit target
        return ok_node
    return route


# ── CONFIRM node ───────────────────────────────────────────────────────────────

def _summary_table(state: AgentState) -> str:
    loan_display = (state.get("loan_type") or "").replace("_", " ").title()
    lines = [
        "### 📋 Please review your details",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| **Name**             | {state.get('name', '—')} |",
        f"| **Age**              | {state.get('age', '—')} |",
        f"| **Monthly Income**   | ₹{state.get('monthly_income', 0):,.0f} |",
        f"| **Credit Score**     | {state.get('credit_score', '—')} |",
        f"| **Employment Type**  | {(state.get('employment_type') or '—').title()} |",
        f"| **Experience**       | {state.get('employment_years', '—')} yr(s) |",
        f"| **Existing EMIs**    | ₹{state.get('existing_emis', 0):,.0f}/month |",
        f"| **Loan Type**        | {loan_display or '—'} |",
        f"| **Loan Amount**      | ₹{state.get('loan_amount', 0):,.0f} |",
        "",
        "✅ Type **yes** to evaluate  |  ✏️ Or click an **Edit** button to change a field",
    ]
    return "\n".join(lines)


def node_ask_confirm(state: AgentState) -> AgentState:
    return {**state, "current_question": _summary_table(state),
            "error_msg": "", "retry_target": "", "confirming": True}


_EDIT_MAP = {
    "name":            "ask_name",
    "age":             "ask_age",
    "income":          "ask_income",
    "credit score":    "ask_credit",
    "credit":          "ask_credit",
    "employment type": "ask_employment",
    "employment":      "ask_employment",
    "experience":      "ask_years",
    "years":           "ask_years",
    "emis":            "ask_emis",
    "emi":             "ask_emis",
    "loan type":       "ask_loan_type",
    "loan amount":     "ask_loan_amount",
    "amount":          "ask_loan_amount",
}


def node_collect_confirm(state: AgentState) -> AgentState:
    raw = state["user_input"].strip().lower()

    # Edit button commands like "change my employment type"
    if "change" in raw or "edit" in raw:
        for kw, target in _EDIT_MAP.items():
            if kw in raw:
                return {**state, "retry_target": target, "confirming": False, "user_input": ""}

    if raw == "yes":
        return {**state, "confirming": False, "error_msg": "", "retry_target": "", "user_input": ""}

    return {**state,
            "error_msg": "Please type **yes** to proceed, or click an ✏️ Edit button to change a field.",
            "user_input": ""}


def route_confirm(state: AgentState) -> str:
    if state.get("error_msg"):
        return "ask_confirm"
    if state.get("retry_target"):
        return state["retry_target"]
    return "evaluate"


# ── EVALUATE node (calls evaluator as a tool) ──────────────────────────────────

def node_evaluate(state: AgentState) -> AgentState:
    """
    ──────────────────────────────────────────────────────
    TOOL CALL: evaluate_loan_eligibility
    ──────────────────────────────────────────────────────
    This is the only place eligibility is decided.
    The LLM receives the structured result and writes
    the human-readable report — it never changes the verdict.
    """
    profile = CustomerProfile(
        name=state["name"],
        age=state["age"],
        monthly_income=state["monthly_income"],
        credit_score=state["credit_score"],
        employment_type=state["employment_type"],
        employment_years=state["employment_years"],
        existing_emis=state["existing_emis"],
        loan_type=state["loan_type"],
        loan_amount=state["loan_amount"],
    )

    # ── TOOL CALL ──────────────────────────────────────────────────────────────
    result: EvaluationResult = evaluate_loan_eligibility(profile)
    nudges: list[str]        = calculate_nudges(profile)

    if result.status == "Error":
        return {**state,
                "result_text": f"⚠️ Evaluation error: {result.error}",
                "done": True,
                "qa_system_prompt": "", "qa_history": []}

    # ── LLM writes the reasoning summary (does NOT change status) ──────────────
    loan_display  = profile.loan_type.replace("_", " ").title()
    factors_desc  = (
        f"Passed: {', '.join(result.passed) or 'none'}. "
        f"Borderline: {', '.join(result.conditional) or 'none'}. "
        f"Failed: {', '.join(result.failed) or 'none'}."
    )
    reasoning = _llm(
        f"You are a professional bank credit officer writing a brief assessment memo. "
        f"Applicant: {profile.name}. "
        f"Loan: {loan_display} of ₹{profile.loan_amount:,.0f}. "
        f"Eligibility result (do NOT change this): {result.status}. "
        f"Evaluation factors — {factors_desc}. "
        f"Write 2–3 sentences in plain English explaining WHY this result was reached. "
        f"Be factual and professional. Never guarantee approval. No financial advice.",
        f"The applicant's profile was assessed against the bank's lending criteria for a {loan_display}."
    )

    # ── LLM generates improvement roadmap (only if not fully eligible) ─────────
    roadmap = ""
    if result.status != "Eligible" and nudges:
        nudge_text = "\n".join(f"- {n}" for n in nudges)
        roadmap = _llm(
            f"You are a financial advisor in India. "
            f"Client: {profile.name}, applying for a {loan_display}. "
            f"Result: {result.status}. "
            f"Specific gaps:\n{nudge_text}\n"
            f"Write a concise, actionable 3–4 step improvement plan. "
            f"Mention real rupee amounts and timelines. "
            f"Be direct and practical. Do not repeat the gaps — explain HOW to fix them.",
            "\n".join(f"- {n}" for n in nudges),
        )

    # ── Build full report ──────────────────────────────────────────────────────
    report = _build_report(result, nudges, reasoning, roadmap, profile)

    # ── Build Q&A context for follow-up questions ──────────────────────────────
    qa_system = build_qa_system_prompt(profile, result, nudges)

    return {
        **state,
        "result_text":      report,
        "qa_system_prompt": qa_system,
        "qa_history":       [],
        "done":             True,
    }


def _build_report(
    result:  EvaluationResult,
    nudges:  list[str],
    reasoning: str,
    roadmap:   str,
    profile: CustomerProfile,
) -> str:
    icon = {"Eligible": "✅", "Conditionally Eligible": "🟡", "Not Eligible": "❌"}.get(result.status, "ℹ️")
    loan_display = profile.loan_type.replace("_", " ").title()

    lines = [
        f"## {icon} Loan Eligibility Report",
        f"**Applicant:** {profile.name}  |  **Loan:** {loan_display}  |  **Amount:** ₹{profile.loan_amount:,.0f}",
        "", "---", "",
        f"### 1. Eligibility Result: **{result.status}**", "",
        "### 2. Key Evaluation Factors", "",
    ]

    if result.passed:
        lines.append("**✅ Criteria Met:**")
        for p in result.passed:
            lines.append(f"- {p}")
        lines.append("")

    if result.conditional:
        lines.append("**🟡 Borderline Criteria:**")
        for c in result.conditional:
            lines.append(f"- {c}")
        lines.append("")

    if result.failed:
        lines.append("**❌ Criteria Not Met:**")
        for f in result.failed:
            lines.append(f"- {f}")
        lines.append("")

    lines += [
        "### 3. Reasoning Summary", "",
        reasoning, "",
    ]

    if nudges:
        lines += [
            "### 4. Minimum Changes Needed",
            "*Exact numeric gaps to close for eligibility:*", "",
        ]
        for n in nudges:
            lines.append(f"- {n}")
        lines.append("")

    if roadmap:
        lines += ["### 5. Improvement Roadmap", "", roadmap, ""]

    lines += ["### 6. Suggested Next Steps", ""]
    for s in result.next_steps:
        lines.append(f"- {s}")

    lines += [
        "", "---",
        "### ⚠️ Disclaimer",
        "*This is an AI-assisted eligibility assessment for informational purposes only. "
        "It does not constitute a guarantee of loan approval or financial advice. "
        "Final approval depends on the bank's policies and a formal credit appraisal. "
        "Please consult your bank or a certified financial advisor for a formal assessment.*",
    ]

    return "\n".join(lines)


# ── Build LangGraph ────────────────────────────────────────────────────────────

def build_graph():
    g   = StateGraph(AgentState)
    mem = MemorySaver()

    # Ask nodes
    g.add_node("ask_name",        node_ask_name)
    g.add_node("ask_age",         node_ask_age)
    g.add_node("ask_income",      node_ask_income)
    g.add_node("ask_credit",      node_ask_credit)
    g.add_node("ask_employment",  node_ask_employment)
    g.add_node("ask_years",       node_ask_years)
    g.add_node("ask_emis",        node_ask_emis)
    g.add_node("ask_loan_type",   node_ask_loan_type)
    g.add_node("ask_loan_amount", node_ask_loan_amount)

    # Collect nodes
    g.add_node("collect_name",        node_collect_name)
    g.add_node("collect_age",         node_collect_age)
    g.add_node("collect_income",      node_collect_income)
    g.add_node("collect_credit",      node_collect_credit)
    g.add_node("collect_employment",  node_collect_employment)
    g.add_node("collect_years",       node_collect_years)
    g.add_node("collect_emis",        node_collect_emis)
    g.add_node("collect_loan_type",   node_collect_loan_type)
    g.add_node("collect_loan_amount", node_collect_loan_amount)

    # Confirm + evaluate
    g.add_node("ask_confirm",     node_ask_confirm)
    g.add_node("collect_confirm", node_collect_confirm)
    g.add_node("evaluate",        node_evaluate)

    # ── Edges: ask → collect ──────────────────────────────────────────────────
    pairs = [
        ("ask_name",        "collect_name"),
        ("ask_age",         "collect_age"),
        ("ask_income",      "collect_income"),
        ("ask_credit",      "collect_credit"),
        ("ask_employment",  "collect_employment"),
        ("ask_years",       "collect_years"),
        ("ask_emis",        "collect_emis"),
        ("ask_loan_type",   "collect_loan_type"),
        ("ask_loan_amount", "collect_loan_amount"),
    ]
    for ask_n, collect_n in pairs:
        g.add_edge(ask_n, collect_n)

    # Retry targets reachable from any collect node
    _all_ask = {n: n for n in ASK_NODES + ["ask_confirm"]}

    # ── Edges: collect → next ask (with validation routing) ──────────────────
    sequential = [
        ("collect_name",       "ask_name",       "ask_age"),
        ("collect_age",        "ask_age",        "ask_income"),
        ("collect_income",     "ask_income",     "ask_credit"),
        ("collect_credit",     "ask_credit",     "ask_employment"),
        ("collect_employment", "ask_employment", "ask_years"),
        ("collect_years",      "ask_years",      "ask_emis"),
        ("collect_emis",       "ask_emis",       "ask_loan_type"),
        ("collect_loan_type",  "ask_loan_type",  "ask_loan_amount"),
        ("collect_loan_amount","ask_loan_amount","ask_confirm"),
    ]
    for collect_n, error_n, ok_n in sequential:
        path_map = {error_n: error_n, ok_n: ok_n}
        path_map.update(_all_ask)
        g.add_conditional_edges(collect_n, _route_after_collect(error_n, ok_n), path_map)

    # ── Confirm routing ───────────────────────────────────────────────────────
    g.add_edge("ask_confirm", "collect_confirm")
    confirm_path_map = {"ask_confirm": "ask_confirm", "evaluate": "evaluate"}
    confirm_path_map.update(_all_ask)
    g.add_conditional_edges("collect_confirm", route_confirm, confirm_path_map)

    g.add_edge("evaluate", END)
    g.set_entry_point("ask_name")

    return g.compile(
        checkpointer=mem,
        interrupt_after=ASK_NODES + ["ask_confirm"],  # pause after every question
    )


GRAPH = build_graph()


# ── Public API ─────────────────────────────────────────────────────────────────

def new_session(thread_id: str) -> str:
    """Start a fresh conversation. Returns the greeting question."""
    cfg = {"configurable": {"thread_id": thread_id}}
    out = GRAPH.invoke(_blank(), cfg)
    return out["current_question"]


def submit_answer(user_input: str, thread_id: str) -> tuple[str, bool, str]:
    """
    Feed user input into the graph.
    Returns (response_text, is_done, current_node_name).
    """
    cfg = {"configurable": {"thread_id": thread_id}}

    GRAPH.update_state(cfg, {"user_input": user_input})
    out = GRAPH.invoke(None, cfg)

    # Determine current node for app.py confirming-state detection
    snap = GRAPH.get_state(cfg)
    node = snap.next[0] if snap.next else "done"

    if out.get("done"):
        return out["result_text"], True, "done"

    if out.get("error_msg"):
        return out["error_msg"], False, node

    return out["current_question"], False, node


def submit_followup_question(question: str, thread_id: str) -> str:
    """Answer a follow-up question using the full evaluation context."""
    cfg   = {"configurable": {"thread_id": thread_id}}
    snap  = GRAPH.get_state(cfg)
    state = snap.values

    system  = state.get("qa_system_prompt", "You are a helpful loan advisor.")
    history = state.get("qa_history", [])

    answer = _llm_chat(system, history, question)

    GRAPH.update_state(cfg, {
        "qa_history": history + [
            {"role": "user",      "content": question},
            {"role": "assistant", "content": answer},
        ]
    })

    return answer


def get_confirm_state(thread_id: str) -> dict:
    """Return the current profile values for the confirmation review table."""
    cfg  = {"configurable": {"thread_id": thread_id}}
    snap = GRAPH.get_state(cfg)
    return snap.values if snap else {}