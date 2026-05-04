"""
Project Detector — Identifies the project type/stack from its file structure.
Supports: Static (HTML/CSS/JS), Node.js/React, Python (Flask/Django), PHP.
"""

import os
import json
from pathlib import Path


# Detection priority (first match wins)
DETECTION_RULES = [
    {
        "type": "nodejs",
        "label": "Node.js Application",
        "indicators": ["package.json"],
        "run_cmd": "npm start",
        "install_cmd": "npm install",
    },
    {
        "type": "python_flask",
        "label": "Python Flask Application",
        "indicators": ["app.py", "wsgi.py"],
        "secondary": ["requirements.txt", "Pipfile"],
        "run_cmd": "python app.py",
        "install_cmd": "pip install -r requirements.txt",
    },
    {
        "type": "python_django",
        "label": "Python Django Application",
        "indicators": ["manage.py"],
        "secondary": ["requirements.txt"],
        "run_cmd": "python manage.py runserver 0.0.0.0:{port}",
        "install_cmd": "pip install -r requirements.txt",
    },
    {
        "type": "php",
        "label": "PHP Application",
        "indicators": ["index.php"],
        "run_cmd": "php -S 0.0.0.0:{port}",
        "install_cmd": None,
    },
    {
        "type": "static",
        "label": "Static Web Application (HTML/CSS/JS)",
        "indicators": ["index.html"],
        "run_cmd": None,  # served by built-in static server
        "install_cmd": None,
    },
]


def detect_project_type(project_root: str) -> dict:
    """
    Analyze the project root directory and return the detected project type
    with execution instructions.
    """
    if not os.path.isdir(project_root):
        return {"type": "unknown", "label": "Unknown", "error": "Project root not found."}

    root_files = set(os.listdir(project_root))

    for rule in DETECTION_RULES:
        indicators = rule.get("indicators", [])
        if any(ind in root_files for ind in indicators):
            result = {
                "type": rule["type"],
                "label": rule["label"],
                "run_cmd": rule.get("run_cmd"),
                "install_cmd": rule.get("install_cmd"),
            }

            # Enhance detection for Node.js (check if React/Next/Vite)
            if rule["type"] == "nodejs":
                result["framework"] = _detect_node_framework(project_root)

            return result

    # Fallback: check for any HTML files
    for dirpath, _, filenames in os.walk(project_root):
        for f in filenames:
            if f.endswith(".html"):
                return {
                    "type": "static",
                    "label": "Static Web Application (HTML found in subdirectory)",
                    "run_cmd": None,
                    "install_cmd": None,
                    "entry_file": os.path.relpath(os.path.join(dirpath, f), project_root).replace("\\", "/"),
                }
        break  # only check first level

    return {"type": "unknown", "label": "Unrecognized project structure"}


def _detect_node_framework(project_root: str) -> str:
    """Check package.json for known frameworks."""
    pkg_path = os.path.join(project_root, "package.json")
    try:
        with open(pkg_path, "r", encoding="utf-8") as f:
            pkg = json.load(f)
        deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
        if "next" in deps:
            return "Next.js"
        if "react-scripts" in deps:
            return "Create React App"
        if "vite" in deps:
            return "Vite"
        if "vue" in deps:
            return "Vue.js"
        if "express" in deps:
            return "Express.js"
        return "Node.js"
    except Exception:
        return "Node.js"
