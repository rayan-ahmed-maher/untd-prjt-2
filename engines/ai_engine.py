"""
AI Analysis Engine
Integrates with NVIDIA AI models (OpenAI-compatible API) to perform
deep code analysis, logic checking, optimization suggestions, and
simulated manual testing.
"""

import os
import json
from typing import Optional
from openai import OpenAI
from models.schemas import AIAnalysisResult, AIInsight


# ── Configuration ───────────────────────────────────────────────────────────

NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
MODEL_NAME="meta/llama-3.1-405b-instruct"


def _get_client() -> Optional[OpenAI]:
    """Create an OpenAI-compatible client for NVIDIA API."""
    if not NVIDIA_API_KEY:
        return None
    return OpenAI(
        api_key=NVIDIA_API_KEY,
        base_url=NVIDIA_BASE_URL,
    )


def _call_ai(prompt: str, system_prompt: str = "") -> str:
    """Make a single AI API call and return the response text."""
    client = _get_client()
    if not client:
        return "[AI analysis unavailable — NVIDIA_API_KEY not set]"

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.3,
            max_tokens=4096,
        )
        msg = response.choices[0].message
        content = msg.content
        # Fallback: some NVIDIA models put content in reasoning_content
        if not content and hasattr(msg, 'reasoning_content'):
            content = msg.reasoning_content
        return content or ""
    except Exception as e:
        print(f"[AI Engine Error]: {e}")
        return f"[AI call failed: {str(e)}]"


# ── Public API ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert code reviewer and software testing specialist.
You analyze code for correctness, performance, security, and best practices.
Always respond in clear, structured JSON as requested."""


def analyze_with_ai(code: str, language: str = "python") -> AIAnalysisResult:
    """
    Perform comprehensive AI-powered analysis on the submitted code.
    """
    # ── 1. Logic & Quality Analysis ─────────────────────────────────────
    logic_prompt = f"""Analyze the following {language} code for logical correctness, potential bugs, and code quality.

```{language}
{code}
```

Respond ONLY with a JSON object (no markdown fences) with these keys:
- "logic_analysis": string — A detailed paragraph analyzing the correctness of the code logic.
- "inefficiencies": list of strings — Each string describes an inefficiency found.
- "optimizations": list of strings — Each string is a concrete optimization suggestion.
- "insights": list of objects, each with keys: "category" (one of "logic","optimization","security","style","testing"), "title" (short), "description" (detailed), "suggestion" (actionable), "severity" (one of "critical","warning","info").
"""

    logic_response = _call_ai(logic_prompt, SYSTEM_PROMPT)

    # ── 2. Simulated Manual Testing ─────────────────────────────────────
    testing_prompt = f"""You are simulating a manual QA tester reviewing this {language} code.

```{language}
{code}
```

Think like a human tester:
- Identify unusual or unexpected scenarios a user might encounter.
- Predict failure cases and edge cases a human tester would try.
- Suggest testing strategies and specific test scenarios.

Respond ONLY with a JSON object (no markdown fences) with these keys:
- "manual_testing_simulation": string — A detailed paragraph simulating what a human QA tester would report.
- "unusual_scenarios": list of strings — Scenarios found.
- "failure_predictions": list of strings — Predicted failure cases.
- "test_strategies": list of strings — Recommended strategies.
"""

    testing_response = _call_ai(testing_prompt, SYSTEM_PROMPT)

    # ── 3. Overall Assessment ───────────────────────────────────────────
    assessment_prompt = f"""Provide an overall assessment of this {language} code in 2-3 sentences.
Rate it on a scale of 1-10 for: correctness, readability, efficiency, and best practices.

```{language}
{code}
```

Respond ONLY with a JSON object (no markdown fences) with:
- "overall_assessment": string — 2-3 sentence summary.
- "scores": object with keys "correctness", "readability", "efficiency", "best_practices" each mapping to an integer 1-10.
"""

    assessment_response = _call_ai(assessment_prompt, SYSTEM_PROMPT)

    # ── Parse Responses ─────────────────────────────────────────────────
    result = AIAnalysisResult()

    # Parse logic & quality
    try:
        logic_data = json.loads(_clean_json(logic_response))
        result.logic_analysis = logic_data.get("logic_analysis", "")
        result.inefficiencies = logic_data.get("inefficiencies", [])
        result.optimizations = logic_data.get("optimizations", [])
        raw_insights = logic_data.get("insights", [])
        for ins in raw_insights:
            result.insights.append(AIInsight(
                category=ins.get("category", "logic"),
                title=ins.get("title", ""),
                description=ins.get("description", ""),
                suggestion=ins.get("suggestion", ""),
                severity=ins.get("severity", "info"),
            ))
    except (json.JSONDecodeError, AttributeError):
        result.logic_analysis = logic_response

    # Parse manual testing
    try:
        testing_data = json.loads(_clean_json(testing_response))
        result.manual_testing_simulation = testing_data.get("manual_testing_simulation", "")
        # Add testing insights
        for scenario in testing_data.get("unusual_scenarios", []):
            result.insights.append(AIInsight(
                category="testing",
                title="Unusual Scenario",
                description=scenario,
                severity="warning",
            ))
        for failure in testing_data.get("failure_predictions", []):
            result.insights.append(AIInsight(
                category="testing",
                title="Predicted Failure",
                description=failure,
                severity="warning",
            ))
    except (json.JSONDecodeError, AttributeError):
        result.manual_testing_simulation = testing_response

    # Parse overall assessment
    try:
        assessment_data = json.loads(_clean_json(assessment_response))
        result.overall_assessment = assessment_data.get("overall_assessment", "")
        raw_scores = assessment_data.get("scores", {})
        if isinstance(raw_scores, dict):
            result.ai_scores = {k: int(v) for k, v in raw_scores.items() if isinstance(v, (int, float))}
    except (json.JSONDecodeError, AttributeError, ValueError):
        result.overall_assessment = assessment_response

    return result


def _clean_json(text: str) -> str:
    """Remove markdown code fences if present in AI response."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first line (```json) and last line (```)
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)
    return text.strip()
