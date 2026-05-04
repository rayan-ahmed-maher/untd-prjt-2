"""
White-Box Testing Suite
Consolidated prompt generation for ultra-fast performance.
"""

import json
import os
from openai import OpenAI

# Ultra-fast code model
MODEL_NAME = "ibm/granite-8b-code-instruct"

def run_whitebox_suite(code: str, language: str) -> dict:
    api_key = os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        return {"unit": {}, "integration": {}, "control_flow": {}, "data_flow": {}, "error": True}

    try:
        client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=api_key)
        prompt = f"""You are a High-Speed White-Box Testing Engine for {language}.
Analyze the code and generate test cases for ALL 4 white-box categories at once:
1. Unit Tests (4 tests)
2. Integration Tests (4 tests)
3. Control Flow Tests (4 tests)
4. Data Flow Tests (4 tests)

Return ONLY valid JSON:
{{
  "unit": {{
    "tests": [ {{"name":"...", "category":"Unit", "passed":true, "input_data":"...", "actual":"...", "expected":"...", "message":"..."}} ],
    "summary": "..."
  }},
  "integration": {{
    "tests": [ ... ],
    "summary": "..."
  }},
  "control_flow": {{
    "tests": [ ... ],
    "summary": "..."
  }},
  "data_flow": {{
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
        print("Whitebox Suite Error:", e)
        return {
            "unit": {"tests": [], "summary": "Error", "error": True},
            "integration": {"tests": [], "summary": "Error", "error": True},
            "control_flow": {"tests": [], "summary": "Error", "error": True},
            "data_flow": {"tests": [], "summary": "Error", "error": True},
        }

def _clean_json(text: str) -> str:
    if text.startswith("```"):
        text = "\n".join(text.split("\n")[1:-1])
    if text.lower().startswith("json"):
        text = text[4:].strip()
    return text
