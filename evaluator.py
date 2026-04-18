"""
evaluator.py
─────────────────────────────────────────────────────────────
Deterministic rule-based loan eligibility engine.
The LLM (agent.py) calls evaluate_loan_eligibility() as a tool.
All decisions come from rules.json — the LLM never decides eligibility.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# ── Load rules ────────────────────────────────────────────────────────────────
_RULES_PATH = Path(__file__).parent / "rules.json"
with open(_RULES_PATH, "r") as f:
    RULES = json.load(f)

LOAN_TYPE_ALIASES = {
    "personal loan": "personal_loan",
    "personal":      "personal_loan",
    "home loan":     "home_loan",
    "home":          "home_loan",
    "car loan":      "car_loan",
    "car":           "car_loan",
    "personal_loan": "personal_loan",
    "home_loan":     "home_loan",
    "car_loan":      "car_loan",
}

EMPLOYMENT_ALIASES = {
    "salaried":      "salaried",
    "salary":        "salaried",
    "self employed": "self-employed",
    "self-employed": "self-employed",
    "selfemployed":  "self-employed",
    "freelance":     "self-employed",
    "business":      "business",
    "entrepreneur":  "business",
    "own business":  "business",
}


# ─────────────────────────────
# Data classes
# ─────────────────────────────

@dataclass
class CustomerProfile:
    name:             str           = ""
    age:              Optional[int]   = None
    monthly_income:   Optional[float] = None
    credit_score:     Optional[int]   = None
    employment_type:  str           = ""
    employment_years: Optional[float] = None
    existing_emis:    Optional[float] = None
    loan_type:        str           = ""
    loan_amount:      Optional[float] = None


@dataclass
class EvaluationResult:
    status:      str  = ""
    passed:      list = field(default_factory=list)
    failed:      list = field(default_factory=list)
    conditional: list = field(default_factory=list)
    next_steps:  list = field(default_factory=list)
    error:       str  = ""


# ─────────────────────────────
# Normalization helpers
# ─────────────────────────────

def normalize_loan_type(raw: str) -> str:
    return LOAN_TYPE_ALIASES.get(raw.strip().lower(), "")


def normalize_employment_type(raw: str) -> str:
    return EMPLOYMENT_ALIASES.get(raw.strip().lower(), raw.strip().lower())


# ─────────────────────────────
# Core evaluation (called as tool)
# ─────────────────────────────

def evaluate_loan_eligibility(profile: CustomerProfile) -> EvaluationResult:
    """
    Tool: evaluate_loan_eligibility
    Input : CustomerProfile dataclass
    Output: EvaluationResult dataclass

    Classifies as Eligible / Conditionally Eligible / Not Eligible
    based entirely on rules.json. LLM must NOT override this.
    """
    result = EvaluationResult()

    # ── Validate loan type ────────────────────────────────────────────────────
    loan_key = normalize_loan_type(profile.loan_type)
    if loan_key not in RULES["loan_rules"]:
        result.error  = f"Unknown loan type '{profile.loan_type}'. Choose: personal loan / home loan / car loan."
        result.status = "Error"
        return result

    rules = RULES["loan_rules"][loan_key]
    cond  = RULES["conditional_eligibility_thresholds"]

    hard_fail        = False
    conditional_flag = False

    # ── 1. Age ────────────────────────────────────────────────────────────────
    age = profile.age or 0
    if not (rules["min_age"] <= age <= rules["max_age"]):
        result.failed.append(
            f"Age {age} is outside eligible range ({rules['min_age']}–{rules['max_age']})"
        )
        hard_fail = True
    else:
        result.passed.append(f"Age {age} is within eligible range")

    # ── 2. Monthly income ─────────────────────────────────────────────────────
    income     = profile.monthly_income or 0
    min_income = rules["min_income_monthly"]
    if income < min_income * cond["income_buffer_ratio"]:
        result.failed.append(
            f"Monthly income ₹{income:,.0f} is too low (minimum ₹{min_income:,}/month)"
        )
        hard_fail = True
    elif income < min_income:
        result.conditional.append(
            f"Income ₹{income:,.0f} is slightly below the ₹{min_income:,}/month requirement"
        )
        conditional_flag = True
    else:
        result.passed.append(f"Income ₹{income:,.0f} meets the ₹{min_income:,}/month requirement")

    # ── 3. Credit score ───────────────────────────────────────────────────────
    score     = profile.credit_score or 0
    min_score = rules["min_credit_score"]
    if score < min_score - cond["credit_score_buffer"]:
        result.failed.append(
            f"Credit score {score} is too low (minimum {min_score} required)"
        )
        hard_fail = True
    elif score < min_score:
        result.conditional.append(
            f"Credit score {score} is borderline (minimum {min_score} required)"
        )
        conditional_flag = True
    else:
        result.passed.append(f"Credit score {score} is acceptable")

    # ── 4. EMI-to-income ratio ────────────────────────────────────────────────
    emis      = profile.existing_emis or 0
    emi_ratio = (emis / income) if income > 0 else 1.0
    max_ratio = rules["max_existing_emis_ratio"]
    if emi_ratio > max_ratio:
        result.failed.append(
            f"Existing EMIs are {emi_ratio:.0%} of income (maximum allowed: {max_ratio:.0%})"
        )
        hard_fail = True
    elif emi_ratio > max_ratio * 0.85:
        result.conditional.append(
            f"EMI burden is borderline at {emi_ratio:.0%} of income (limit: {max_ratio:.0%})"
        )
        conditional_flag = True
    else:
        result.passed.append(f"EMI-to-income ratio {emi_ratio:.0%} is healthy")

    # ── 5. Employment type ────────────────────────────────────────────────────
    emp_type = normalize_employment_type(profile.employment_type)
    if emp_type not in rules["allowed_employment_types"]:
        result.failed.append(
            f"Employment type '{profile.employment_type}' is not accepted "
            f"(allowed: {', '.join(rules['allowed_employment_types'])})"
        )
        hard_fail = True
    else:
        result.passed.append(f"Employment type '{emp_type}' is accepted")

    # ── 6. Employment years ───────────────────────────────────────────────────
    years     = profile.employment_years or 0
    min_years = rules["min_employment_years"]
    if years < min_years - cond["employment_years_buffer"]:
        result.failed.append(
            f"Employment duration {years} yr(s) is insufficient (minimum {min_years} yr(s))"
        )
        hard_fail = True
    elif years < min_years:
        result.conditional.append(
            f"Employment duration {years} yr(s) is slightly below the {min_years}-year minimum"
        )
        conditional_flag = True
    else:
        result.passed.append(f"Employment history of {years} yr(s) meets the requirement")

    # ── Final status ──────────────────────────────────────────────────────────
    if hard_fail:
        result.status = "Not Eligible"
    elif conditional_flag:
        result.status = "Conditionally Eligible"
    else:
        result.status = "Eligible"

    # ── Next steps ────────────────────────────────────────────────────────────
    result.next_steps = _build_next_steps(result)

    return result


def _build_next_steps(result: EvaluationResult) -> list:
    if result.status == "Eligible":
        return [
            "Proceed with your loan application at your preferred bank",
            "Prepare KYC documents: Aadhaar, PAN, address proof",
            "Prepare income proof: salary slips (3 months) / ITR / bank statements (6 months)",
            "Await bank verification and formal approval",
        ]

    steps = []

    if result.status == "Conditionally Eligible":
        issues = result.conditional
        if any("credit" in i.lower() for i in issues):
            steps.append("Improve credit score: pay all dues on time, reduce credit card utilisation below 30%")
        if any("emi" in i.lower() for i in issues):
            steps.append("Reduce EMI burden: prepay or close a small existing loan before applying")
        if any("income" in i.lower() for i in issues):
            steps.append("Demonstrate additional income sources (rental income, part-time work, spouse income)")
        if any("employment" in i.lower() for i in issues):
            steps.append("Continue in your current role for a few more months to satisfy tenure requirements")
        steps.append("Consider applying with a co-applicant (spouse / parent) to strengthen the profile")
        steps.append("Reapply once the borderline criteria are met")
    else:
        issues = result.failed
        if any("credit" in i.lower() for i in issues):
            steps.append("Work on significantly improving your credit score before reapplying (target: 700+)")
        if any("income" in i.lower() for i in issues):
            steps.append("Increase monthly income or apply for a smaller loan amount")
        if any("emi" in i.lower() for i in issues):
            steps.append("Pay off existing loans to bring EMI obligations below 50% of income")
        if any("employment" in i.lower() for i in issues):
            steps.append("Build the required employment history before reapplying")
        if any("age" in i.lower() for i in issues):
            steps.append("This loan type has a hard age restriction — consult a banking advisor for alternatives")
        steps.append("Review your profile again in 3–6 months and recheck eligibility")

    return steps or ["Consult a certified financial advisor for personalised guidance"]


# ─────────────────────────────
# Improvement nudges
# ─────────────────────────────

def calculate_nudges(profile: CustomerProfile) -> list[str]:
    """Return exact numeric gaps the applicant needs to close."""
    loan_key = normalize_loan_type(profile.loan_type)
    if loan_key not in RULES["loan_rules"]:
        return []

    rules  = RULES["loan_rules"][loan_key]
    nudges = []
    income = profile.monthly_income or 0
    emis   = profile.existing_emis   or 0
    score  = profile.credit_score    or 0
    years  = profile.employment_years or 0

    min_income = rules["min_income_monthly"]
    if income < min_income:
        gap = min_income - income
        nudges.append(
            f"Income gap: You need ₹{gap:,.0f} more per month "
            f"(currently ₹{income:,.0f}, required ₹{min_income:,.0f})"
        )

    min_score = rules["min_credit_score"]
    if score < min_score:
        gap = min_score - score
        nudges.append(
            f"Credit score gap: Improve by {gap} points "
            f"(currently {score}, required {min_score})"
        )

    max_ratio    = rules["max_existing_emis_ratio"]
    emi_ratio    = (emis / income) if income > 0 else 1.0
    max_allowed  = income * max_ratio
    if emi_ratio > max_ratio:
        reduce_by = emis - max_allowed
        nudges.append(
            f"EMI gap: Reduce monthly EMIs by ₹{reduce_by:,.0f} "
            f"(from ₹{emis:,.0f} to ₹{max_allowed:,.0f})"
        )

    min_years = rules["min_employment_years"]
    if years < min_years:
        gap = min_years - years
        nudges.append(
            f"Employment gap: {gap:.1f} more year(s) of experience needed "
            f"(currently {years}, required {min_years})"
        )

    return nudges


# ─────────────────────────────
# Q&A system prompt builder
# ─────────────────────────────

def build_qa_system_prompt(
    profile: CustomerProfile,
    result:  EvaluationResult,
    nudges:  list[str],
) -> str:
    loan_display = profile.loan_type.replace("_", " ").title()
    income       = profile.monthly_income or 0
    emi_ratio    = ((profile.existing_emis or 0) / income * 100) if income > 0 else 0

    passed_str      = "\n".join(f"  ✅ {p}" for p in result.passed)      or "  None"
    failed_str      = "\n".join(f"  ❌ {f}" for f in result.failed)      or "  None"
    conditional_str = "\n".join(f"  🟡 {c}" for c in result.conditional) or "  None"
    nudge_str       = "\n".join(f"  • {n}" for n in nudges)               or "  None needed"

    return f"""You are a knowledgeable, friendly loan advisor helping {profile.name} understand their eligibility result.

## Applicant Profile (do not contradict these numbers)
- Name: {profile.name}, Age: {profile.age}
- Employment: {profile.employment_type.title()}, {profile.employment_years} yr(s) experience
- Monthly Income: ₹{income:,.0f}
- Credit Score: {profile.credit_score} / 900
- Existing EMIs: ₹{profile.existing_emis:,.0f}/month ({emi_ratio:.1f}% of income)
- Applied For: {loan_display} of ₹{profile.loan_amount:,.0f}
- Eligibility Result: **{result.status}**

## Criteria Breakdown
Passed:
{passed_str}

Failed:
{failed_str}

Borderline:
{conditional_str}

## Minimum Changes Needed
{nudge_str}

## Your Behaviour
- Answer ONLY questions about this assessment, loan eligibility, credit scores, or personal finance in India
- For "what if" questions (e.g. "what if I reduce EMIs by ₹5,000?"), calculate the concrete impact
- Always refer to the applicant's actual numbers — never invent data
- Be concise, warm, and specific — 3–5 sentences unless more is clearly needed
- Never claim to approve or reject a loan
- If asked something unrelated, redirect: "I can only help with your loan assessment — is there something about your result I can clarify?"
"""