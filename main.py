"""
AI-Powered Code Analysis & Testing Platform — Backend API
FastAPI application that orchestrates all analysis engines and serves the frontend.
"""

import os
os.environ["NVIDIA_API_KEY"] = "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"
import asyncio
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse

from models.schemas import (
    CodeSubmission, AnalysisReport, ExecutionResult,
    WhiteBoxResult, BlackBoxResult, SecurityResult, RegressionResult,
    TestingResult, TestCase,
)
from engines.execution import execute_code
from engines.static_analysis import analyze_code
from engines.testing import run_tests
from engines.performance import measure_performance
from engines.ai_engine import analyze_with_ai

# Advanced testing engines
from testing_engine.white_box.unit import run_unit_tests
from testing_engine.white_box.integration import run_integration_tests
from testing_engine.white_box.control_flow import run_control_flow_tests
from testing_engine.white_box.data_flow import run_data_flow_tests
from testing_engine.black_box.bva import run_bva_tests
from testing_engine.black_box.ecp import run_ecp_tests
from testing_engine.black_box.decision_table import run_decision_table_tests
from testing_engine.black_box.state import run_state_transition_tests
from testing_engine.regression.regression import run_regression_check
from ai_engine.testing.security import run_security_scan
from ai_engine.testing.manual_ai import run_manual_test_simulation
from ai_engine.testing.performance_ai import run_performance_analysis

# Project execution engine
from engines.project.loader import extract_project, cleanup_project
from engines.project.runner import run_project
from engines.project.process_manager import terminate_all, list_active, terminate_process

import json


# ── App Setup ───────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("CodePulse AI Platform - Backend starting...")
    yield
    terminate_all()
    print("Shutting down. All project processes terminated.")


app = FastAPI(
    title="AI-Powered Code Analysis & Testing Platform",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helper: build TestingResult from raw dict ───────────────────────────────

def _dict_to_testing_result(data: dict) -> TestingResult:
    """Convert raw dict from testing modules to TestingResult."""
    tests = []
    passed = 0
    for t in data.get("tests", []):
        p = t.get("passed", False)
        if p:
            passed += 1
        tests.append(TestCase(
            name=str(t.get("name", "")),
            category=str(t.get("category", "")),
            passed=bool(p),
            input_data=str(t.get("input_data", "")),
            expected=str(t.get("expected", "")),
            actual=str(t.get("actual", "")),
            message=str(t.get("message", "")),
        ))
    return TestingResult(
        total_tests=len(tests),
        passed=passed,
        failed=len(tests) - passed,
        test_cases=tests,
        coverage_summary=data.get("summary", ""),
    )


# ── API Routes ──────────────────────────────────────────────────────────────

@app.post("/api/analyze")
async def analyze(submission: CodeSubmission):
    """
    Main analysis endpoint. Streams progress via Server-Sent Events (SSE).
    Now includes white-box, black-box, security, and regression testing.
    """
    code = submission.code
    language = submission.language
    opts = submission.analysis_options or {}

    is_project_analysis = False
    if language == "project" and code.startswith("PORT:"):
        is_project_analysis = True
        try:
            port = int(code.split(":")[1])
            from engines.project.process_manager import _active_processes
            info = _active_processes.get(port)
            if not info:
                raise HTTPException(status_code=400, detail="Project server not found or has stopped.")
            
            project_root = info["cwd"]
            files_collected = []
            
            for root, dirs, files in os.walk(project_root):
                # Ignore common heavy dependencies and metadata
                for d in ["node_modules", ".git", "venv", "__pycache__", ".next", "dist", "build"]:
                    if d in dirs: dirs.remove(d)
                
                for f in files:
                    if f.endswith(('.js', '.py', '.php', '.html', '.css', '.json', '.jsx', '.ts', '.tsx')):
                        filepath = os.path.join(root, f)
                        try:
                            with open(filepath, 'r', encoding='utf-8') as file_obj:
                                content = file_obj.read()
                                if len(content) < 50000:
                                    rel = os.path.relpath(filepath, project_root)
                                    files_collected.append(f"--- {rel} ---\n{content}\n")
                        except Exception:
                            pass
                            
            code = "\n".join(files_collected)[:200000]
            if not code.strip():
                code = "// Project is empty or contains no supported readable source files."
                
            language = "javascript" if "package.json" in code else "python"
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to read project files: {str(e)}")

    if not code.strip():
        raise HTTPException(status_code=400, detail="No code provided.")

    async def event_generator():
        report = AnalysisReport(status="success")
        loop = asyncio.get_event_loop()

        try:
            # Parallel Model Execution Pipeline
            yield f"data: {json.dumps({'event': 'stage', 'id': 'step-parallel', 'msg': 'Initializing massive parallel AI analysis across multiple state-of-the-art models...'})}\n\n"
            
            queue = asyncio.Queue()

            async def worker(task_id, task_name, coro):
                if coro is None: return None
                await queue.put({'event': 'stage', 'id': task_id, 'msg': f'Running {task_name}...'})
                try:
                    res = await coro
                    await queue.put({'event': 'stage_done', 'id': task_id, 'msg': f'{task_name} Finished'})
                    return res
                except Exception as e:
                    await queue.put({'event': 'error', 'id': task_id, 'msg': f'{task_name} Error: {str(e)}'})
                    return None

            async def run_exec():
                if opts.get("skip_execution"): return None
                if is_project_analysis:
                    return ExecutionResult(success=True, stdout="[Project Server] App is running seamlessly on the live integration environment.\nReady for full-stack deep analysis.", stderr="", execution_time_ms=0.0)
                return await loop.run_in_executor(None, execute_code, code, language)
            
            async def run_static():
                if opts.get("skip_static_analysis"): return None
                return await loop.run_in_executor(None, analyze_code, code, language)
                
            async def run_whitebox():
                if opts.get("skip_testing"): return None
                from testing_engine.white_box.suite import run_whitebox_suite
                wb_data_json = await loop.run_in_executor(None, run_whitebox_suite, code, language)
                
                wb = WhiteBoxResult(
                    unit=_dict_to_testing_result(wb_data_json.get("unit", {})),
                    integration=_dict_to_testing_result(wb_data_json.get("integration", {})),
                    control_flow=_dict_to_testing_result(wb_data_json.get("control_flow", {})),
                    data_flow=_dict_to_testing_result(wb_data_json.get("data_flow", {})),
                )
                wb.total_tests = wb.unit.total_tests + wb.integration.total_tests + wb.control_flow.total_tests + wb.data_flow.total_tests
                wb.total_passed = wb.unit.passed + wb.integration.passed + wb.control_flow.passed + wb.data_flow.passed
                wb.summary = f"White-box: {wb.total_passed}/{wb.total_tests} passed across unit, integration, control flow, and data flow testing."
                return wb
                
            async def run_blackbox():
                if opts.get("skip_testing"): return None
                from testing_engine.black_box.suite import run_blackbox_suite
                bb_data_json = await loop.run_in_executor(None, run_blackbox_suite, code, language)
                
                bb = BlackBoxResult(
                    bva=_dict_to_testing_result(bb_data_json.get("bva", {})),
                    ecp=_dict_to_testing_result(bb_data_json.get("ecp", {})),
                    decision_table=_dict_to_testing_result(bb_data_json.get("decision_table", {})),
                    state_transition=_dict_to_testing_result(bb_data_json.get("state_transition", {})),
                )
                bb.total_tests = bb.bva.total_tests + bb.ecp.total_tests + bb.decision_table.total_tests + bb.state_transition.total_tests
                bb.total_passed = bb.bva.passed + bb.ecp.passed + bb.decision_table.passed + bb.state_transition.passed
                bb.summary = f"Black-box: {bb.total_passed}/{bb.total_tests} passed across BVA, ECP, decision table, and state transition testing."
                return bb
                
            async def run_legacy_test():
                if opts.get("skip_testing"): return None
                return await loop.run_in_executor(None, run_tests, code, language)
                
            async def run_security():
                if opts.get("skip_security"): return None
                sec_data = await loop.run_in_executor(None, run_security_scan, code, language)
                return SecurityResult(
                    vulnerabilities=sec_data.get("vulnerabilities", []),
                    risk_level=sec_data.get("risk_level", "unknown"),
                    summary=sec_data.get("summary", ""),
                )
                
            async def run_performance():
                if opts.get("skip_performance"): return None
                return await loop.run_in_executor(None, measure_performance, code, language)
                
            async def run_ai():
                if opts.get("skip_ai"): return None
                return await loop.run_in_executor(None, analyze_with_ai, code, language)

            tasks = [
                worker("step-exec", "Code Execution", run_exec() if opts.get("skip_execution") is not True else None),
                worker("step-static", "Static Analysis", run_static() if opts.get("skip_static_analysis") is not True else None),
                worker("step-whitebox", "White-Box Testing", run_whitebox() if opts.get("skip_testing") is not True else None),
                worker("step-blackbox", "Black-Box Testing", run_blackbox() if opts.get("skip_testing") is not True else None),
                worker("step-test", "Comprehensive Test Suite", run_legacy_test() if opts.get("skip_testing") is not True else None),
                worker("step-security", "Security Scan", run_security() if opts.get("skip_security") is not True else None),
                worker("step-perf", "Performance Profile", run_performance() if opts.get("skip_performance") is not True else None),
                worker("step-ai", "AI Context Synthesis", run_ai() if opts.get("skip_ai") is not True else None)
            ]
            
            task_group = asyncio.gather(*tasks)
            
            while not task_group.done():
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=0.1)
                    yield f"data: {json.dumps(msg)}\n\n"
                except asyncio.TimeoutError:
                    pass
                    
            while not queue.empty():
                msg = queue.get_nowait()
                yield f"data: {json.dumps(msg)}\n\n"
                
            results = task_group.result()
            report.execution = results[0]
            report.static_analysis = results[1]
            report.white_box = results[2]
            report.black_box = results[3]
            report.testing = results[4]
            report.security = results[5]
            report.performance = results[6]
            report.ai_analysis = results[7]

            # 7. Regression Check (Runs after legacy tests finish since it compares results)
            if opts.get("skip_testing") is not True and report.testing:
                all_test_dicts = [tc.dict() for tc in report.testing.test_cases]
                reg_data = run_regression_check(code, language, all_test_dicts)
                report.regression = RegressionResult(
                    has_previous=reg_data.get("has_previous", False),
                    regressions=reg_data.get("regressions", []),
                    improvements=reg_data.get("improvements", []),
                    stable_count=reg_data.get("stable_count", 0),
                    summary=reg_data.get("summary", ""),
                )

            # Final calculations
            scores = []
            if report.static_analysis:
                scores.append(report.static_analysis.score)
            if report.testing and report.testing.total_tests > 0:
                scores.append((report.testing.passed / report.testing.total_tests) * 100)
            if report.performance:
                grade_map = {"A": 95, "B": 80, "C": 65, "D": 45, "F": 20, "N/A": 50}
                scores.append(grade_map.get(report.performance.performance_grade, 50))

            report.overall_score = round(sum(scores) / max(len(scores), 1), 1) if scores else 0.0

            report.summary = (
                f"Analysis complete. Overall score: {report.overall_score}/100. "
                f"{'Code executed successfully.' if report.execution and report.execution.success else 'Code execution skipped or failed.'}"
            )

            yield f"data: {json.dumps({'event': 'complete', 'report': report.dict()})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'event': 'error', 'msg': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ── Project Upload Endpoint ─────────────────────────────────────────────────

@app.post("/api/project/upload")
async def upload_project(file: UploadFile = File(...)):
    """Upload a ZIP project for full-stack execution and analysis."""
    if not file.filename.endswith(".zip"):
        raise HTTPException(status_code=400, detail="Only ZIP files are accepted.")

    contents = await file.read()
    if len(contents) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large. Maximum 50MB.")

    result = extract_project(contents, file.filename)
    if not result.get("success"):
        raise HTTPException(status_code=400, detail=result.get("error", "Extraction failed."))

    # Run the project
    run_result = run_project(result["project_root"])
    run_result["file_count"] = result["file_count"]
    run_result["files"] = result["files"]

    return run_result


@app.get("/api/project/active")
async def get_active_projects():
    """List all running project processes."""
    return {"projects": list_active()}


@app.delete("/api/project/{port}")
async def stop_project(port: int):
    """Stop a running project by port."""
    result = terminate_process(port)
    return result


@app.post("/api/project/restart/{port}")
async def restart_project(port: int):
    """Restart a running project by port."""
    from engines.project.process_manager import _active_processes
    info = _active_processes.get(port)
    if not info:
        raise HTTPException(status_code=400, detail="Project not found or already stopped.")
    
    cwd = info["cwd"]
    terminate_process(port)
    
    # Run again from the saved cwd
    from engines.project.runner import run_project
    run_result = run_project(cwd)
    if "file_count" not in run_result:
        run_result["file_count"] = sum(len(files) for _, _, files in os.walk(cwd))
    return run_result

@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok", "service": "code-analysis-platform", "version": "2.0.0"}


# ── Serve Frontend ──────────────────────────────────────────────────────────

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

if FRONTEND_DIR.exists():
    app.mount("/css", StaticFiles(directory=FRONTEND_DIR / "css"), name="css")
    app.mount("/js", StaticFiles(directory=FRONTEND_DIR / "js"), name="js")
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIR / "assets"), name="assets")

    @app.get("/")
    async def serve_frontend():
        return FileResponse(FRONTEND_DIR / "index.html")


# ── Entry Point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
