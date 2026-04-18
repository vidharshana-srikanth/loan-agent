"""
app.py
─────────────────────────────────────────────────────────────────────────────
Streamlit UI for the Loan Eligibility AI Agent.
Drives the LangGraph agent via the public API in agent.py.
"""

import uuid
import csv
import os
import streamlit as st

from agent import (
    new_session,
    submit_answer,
    submit_followup_question,
    get_confirm_state,
    ASK_NODES,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Eligibility AI Agent",
    page_icon="🏦",
    layout="centered",
)
st.title("🏦 Loan Eligibility AI Agent")
st.caption("Powered by Ollama (llama3.2:1b) · LangGraph · Rule-Based Evaluation")

# ── Step labels ────────────────────────────────────────────────────────────────
STEP_LABELS = [
    "Name", "Age", "Monthly Income", "Credit Score",
    "Employment Type", "Experience", "Existing EMIs",
    "Loan Type", "Loan Amount", "Review & Confirm", "Evaluating…",
]
TOTAL = len(STEP_LABELS)

# ── Field order for auto-fill from mock profiles ───────────────────────────────
FIELD_ORDER = [
    "name", "age", "monthly_income", "credit_score",
    "employment_type", "employment_years", "existing_emis",
    "loan_type", "loan_amount",
]


# ── Load mock profiles ─────────────────────────────────────────────────────────
def load_mock_profiles(path: str = "mock_data.csv") -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


MOCK_PROFILES = load_mock_profiles()
MOCK_NAMES    = ["Manual Entry"] + [p["name"] for p in MOCK_PROFILES]


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    selected_name = st.selectbox(
        label="Load Sample Profile",
        options=MOCK_NAMES,
        index=0,
    )

    if st.button("🔄 Reset Conversation", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    with st.expander("ℹ️ How this works", expanded=False):
        st.markdown("""
**Step 1 — Data Collection**
The AI asks 9 questions conversationally and validates each answer.

**Step 2 — Review & Confirm**
You can edit any field before submitting.

**Step 3 — Rule-Based Evaluation**
A deterministic rule engine decides eligibility.
The AI explains the result in plain language.

**Step 4 — Follow-up Q&A**
Ask anything about your assessment after the result.
        """)

    with st.expander("📋 Eligibility Rules Summary", expanded=False):
        st.markdown("""
| Loan Type | Min Income | Min Score | Min Experience |
|---|---|---|---|
| Personal | ₹25,000 | 650 | 1 year |
| Home | ₹40,000 | 700 | 2 years |
| Car | ₹20,000 | 620 | 1 year |

EMI-to-income ratio must stay below **50%** for all loan types.
        """)


# ── Session init ───────────────────────────────────────────────────────────────
def _init_session():
    st.session_state.thread_id     = str(uuid.uuid4())
    st.session_state.messages      = []
    st.session_state.done          = False
    st.session_state.step_index    = 0
    st.session_state.confirming    = False
    st.session_state.pending_input = None
    st.session_state.mock_index    = 0
    st.session_state.show_qa       = False
    st.session_state.qa_messages   = []

    greeting = new_session(st.session_state.thread_id)
    st.session_state.messages.append({"role": "assistant", "content": greeting})


if "thread_id" not in st.session_state:
    _init_session()

# Ensure optional keys exist
for key, default in [
    ("confirming", False), ("pending_input", None), ("mock_index", 0),
    ("show_qa", False), ("qa_messages", []),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── Auto-fill logic for mock profiles ─────────────────────────────────────────
def _loan_type_display(raw: str) -> str:
    return raw.replace("_", " ")


if selected_name != "Manual Entry" and not st.session_state.done:
    profile = next((p for p in MOCK_PROFILES if p["name"] == selected_name), None)
    if profile:
        idx = st.session_state.mock_index
        if idx < len(FIELD_ORDER):
            field = FIELD_ORDER[idx]
            value = profile[field]
            if field == "loan_type":
                value = _loan_type_display(value)
            st.session_state.pending_input = value
            st.session_state.mock_index    = idx + 1


# ── Progress bar ───────────────────────────────────────────────────────────────
if not st.session_state.done:
    idx      = min(st.session_state.step_index, TOTAL - 1)
    progress = idx / (TOTAL - 1) if TOTAL > 1 else 0
    st.progress(progress, text=f"Step {idx + 1} of {TOTAL} — {STEP_LABELS[idx]}")
else:
    st.progress(1.0, text="✅ Assessment Complete")

st.divider()


# ── Render chat history ────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ── Confirmation review table with edit buttons ────────────────────────────────
if st.session_state.confirming and not st.session_state.done:
    state        = get_confirm_state(st.session_state.thread_id)
    loan_display = (state.get("loan_type") or "").replace("_", " ").title()

    fields = [
        ("Name",             state.get("name", "—"),                              "change my name"),
        ("Age",              str(state.get("age", "—")),                          "change my age"),
        ("Monthly Income",   f"₹{state.get('monthly_income', 0):,.0f}",          "change my income"),
        ("Credit Score",     str(state.get("credit_score", "—")),                "change my credit score"),
        ("Employment Type",  (state.get("employment_type") or "—").title(),       "change my employment type"),
        ("Experience",       f"{state.get('employment_years', '—')} yr(s)",       "change my experience"),
        ("Existing EMIs",    f"₹{state.get('existing_emis', 0):,.0f}/month",     "change my emis"),
        ("Loan Type",        loan_display or "—",                                  "change my loan type"),
        ("Loan Amount",      f"₹{state.get('loan_amount', 0):,.0f}",             "change my loan amount"),
    ]

    st.markdown("### ✏️ Review & Edit Your Details")
    st.caption("Click **✏️** next to any field to update it, then type **yes** to evaluate.")

    for label, value, change_cmd in fields:
        col1, col2, col3 = st.columns([3, 4, 1])
        with col1:
            st.markdown(f"**{label}**")
        with col2:
            st.markdown(value)
        with col3:
            if st.button("✏️", key=f"edit_{label}"):
                st.session_state.pending_input = change_cmd
    st.markdown("---")


# ── Process pending input ──────────────────────────────────────────────────────
if st.session_state.pending_input and not st.session_state.done:
    cmd = st.session_state.pending_input
    st.session_state.pending_input = None

    st.session_state.messages.append({"role": "user", "content": cmd})

    is_confirm = cmd.strip().lower() == "yes" and st.session_state.confirming
    spinner_msg = (
        "🤖 Running rule-based evaluation & generating report… (~15–30s)"
        if is_confirm
        else "Processing…"
    )

    with st.spinner(spinner_msg):
        response, is_done, node = submit_answer(cmd, st.session_state.thread_id)

    if is_done:
        st.session_state.done       = True
        st.session_state.confirming = False
        st.session_state.step_index = TOTAL - 1
        st.session_state.show_qa    = True
    else:
        at_confirm = "confirm" in node
        st.session_state.confirming = at_confirm

        # Auto-advance mock profile through confirm step
        if at_confirm and selected_name != "Manual Entry":
            st.session_state.pending_input = "yes"
        elif not response.startswith("⚠️"):
            st.session_state.step_index = (TOTAL - 2) if at_confirm else min(
                st.session_state.step_index + 1, TOTAL - 2
            )

    st.session_state.messages.append({"role": "assistant", "content": response})
    st.rerun()


# ── Manual chat input ──────────────────────────────────────────────────────────
if not st.session_state.done:
    if selected_name == "Manual Entry":
        placeholder = (
            "Type **yes** to evaluate, or **change my <field>** to edit…"
            if st.session_state.confirming
            else "Type your answer…"
        )
        user_input = st.chat_input(placeholder)

        if user_input:
            st.session_state.messages.append({"role": "user", "content": user_input})

            is_confirm = user_input.strip().lower() == "yes" and st.session_state.confirming
            spinner_msg = (
                "🤖 Running rule-based evaluation & generating report… (~15–30s)"
                if is_confirm
                else "Processing…"
            )

            with st.spinner(spinner_msg):
                response, is_done, node = submit_answer(user_input, st.session_state.thread_id)

            if is_done:
                st.session_state.done       = True
                st.session_state.confirming = False
                st.session_state.step_index = TOTAL - 1
                st.session_state.show_qa    = True
            else:
                at_confirm = "confirm" in node
                st.session_state.confirming = at_confirm
                if not response.startswith("⚠️"):
                    st.session_state.step_index = (TOTAL - 2) if at_confirm else min(
                        st.session_state.step_index + 1, TOTAL - 2
                    )

            st.session_state.messages.append({"role": "assistant", "content": response})
            st.rerun()
    else:
        remaining = len(FIELD_ORDER) - st.session_state.mock_index + 1
        if remaining > 0:
            st.info(f"⚡ Auto-filling profile for **{selected_name}**… "
                    f"({st.session_state.mock_index}/{len(FIELD_ORDER)} fields done)")


# ── Post-evaluation Q&A panel ──────────────────────────────────────────────────
else:
    if st.session_state.show_qa:
        st.divider()
        st.markdown("## 💬 Follow-up Questions")
        st.caption(
            "Ask me anything about your assessment — "
            "*'Why did I fail?'*, *'What if I reduce my EMIs by ₹5,000?'*, "
            "*'How long to improve my credit score?'*, *'What's the maximum loan I could get?'*"
        )

        # Render Q&A history
        for qa_msg in st.session_state.qa_messages:
            with st.chat_message(qa_msg["role"]):
                st.markdown(qa_msg["content"])

        # Example question chips (shown only before first question)
        if not st.session_state.qa_messages:
            st.markdown("**💡 Try asking:**")
            cols = st.columns(2)
            examples = [
                "Why exactly did I get this result?",
                "What if I reduce my EMIs by ₹5,000?",
                "How long will it take to improve my score?",
                "What's the maximum loan I could realistically get?",
            ]
            for i, q in enumerate(examples):
                with cols[i % 2]:
                    if st.button(q, key=f"eq_{i}", use_container_width=True):
                        st.session_state.qa_messages.append({"role": "user", "content": q})
                        with st.spinner("🤖 Thinking…"):
                            answer = submit_followup_question(q, st.session_state.thread_id)
                        st.session_state.qa_messages.append({"role": "assistant", "content": answer})
                        st.rerun()

        # Free-text Q&A input
        qa_input = st.chat_input("Ask a question about your loan assessment…")
        if qa_input:
            st.session_state.qa_messages.append({"role": "user", "content": qa_input})
            with st.spinner("🤖 Thinking…"):
                answer = submit_followup_question(qa_input, st.session_state.thread_id)
            st.session_state.qa_messages.append({"role": "assistant", "content": answer})
            st.rerun()

    st.divider()
    if st.button("🔄 Start a new assessment", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()