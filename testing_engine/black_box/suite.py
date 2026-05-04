"""
Black-Box Testing Suite
Consolidated prompt generation for ultra-fast performance.
"""

import json
import os
from openai import OpenAI

# Ultra-fast code model
MODEL_NAME = "ibm/granite-8b-code-instruct"

def run_blackbox_suite(code: str, language: str) -> dict:
    api_key = os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        return {"bva": {}, "ecp": {}, "decision_table": {}, "state_transition": {}, "error": True}

    try:
        client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=api_key)
        prompt = f"""You are a High-Speed Black-Box Testing Engine for {language}.
Analyze the code and generate test cases for ALL 4 black-box categories at once:
1. Boundary Value Analysis (BVA) (4 tests)
2. Equivalence Class Partitioning (ECP) (4 tests)
3. Decision Table Testing (4 tests)
4. State Transition Testing (4 tests)

Return ONLY valid JSON:
{{
  "bva": {{
    "tests": [ {{"name":"...", "category":"BVA", "passed":true, "input_data":"...", "actual":"...", "expected":"...", "message":"..."}} ],
    "summary": "..."
  }},
  "ecp": {{
    "tests": [ ... ],
    "summary": "..."
  }},
  "decision_table": {{
    "tests": [ ... ],
    "summary": "..."
  }},
  "state_transition": {{
    "tests": [ ... ],
    "summary": "..."
  }}
}}
No markdown. Code:
{code}"""
        
        comp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1, max_tokens=2048,
        )
        res = _clean_json(comp.choices[0].message.content.strip())
        data = json.loads(res)
        return data
    except Exception as e:
        print("Blackbox Suite Error:", e)
        return {
            "bva": {"tests": [], "summary": "Error", "error": True},
            "ecp": {"tests": [], "summary": "Error", "error": True},
            "decision_table": {"tests": [], "summary": "Error", "error": True},
            "state_transition": {"tests": [], "summary": "Error", "error": True},
        }

def _clean_json(text: str) -> str:
    if text.startswith("```"):
        text = "\n".join(text.split("\n")[1:-1])
    if text.lower().startswith("json"):
        text = text[4:].strip()
    return text
