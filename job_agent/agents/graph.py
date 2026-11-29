"""LangGraph stateful workflow with SQLite checkpointing and HITL approval."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional, TypeVar, TypedDict
from uuid import uuid4

import yaml
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from job_agent.agents.browser_runner import BrowserApplicationRunner
from job_agent.db import JobDatabase
from job_agent.schemas import (
    CompaniesConfig,
    JobPosting,
    MatchResult,
    PrefillResult,
    SubmissionResult,
    TailoredApplication,
)
from job_agent.scrapers.ats_client import ATSClient

MatcherFn = Callable[[JobPosting, dict[str, Any]], MatchResult]
TailorFn = Callable[[JobPosting, MatchResult, dict[str, Any]], TailoredApplication]

_MAX_JOB_DESCRIPTION_CHARS = 12_000
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


_T = TypeVar("_T")


def _run_async(coro: Coroutine[Any, Any, _T]) -> _T:
    """Execute a coroutine from a synchronous LangGraph node."""
    return asyncio.run(coro)


class JobAgentState(TypedDict, total=False):
    """Serializable state persisted across LangGraph nodes and interrupts."""

    companies: List[Dict[str, Any]]
    master_resume: Dict[str, Any]
    min_match_score: int
    exclude_keywords: List[str]
    discovered_jobs: List[Dict[str, Any]]
    selected_job: Optional[Dict[str, Any]]
    match_result: Optional[Dict[str, Any]]
    application: Optional[Dict[str, Any]]
    prefill_result: Optional[Dict[str, Any]]
    approved: Optional[bool]
    submission_result: Optional[Dict[str, Any]]


def _sanitize_untrusted_text(text: str, *, max_chars: int = _MAX_JOB_DESCRIPTION_CHARS) -> str:
    """Strip control characters and bound untrusted external text length."""
    cleaned = _CONTROL_CHARS_RE.sub("", text or "")
    return cleaned[:max_chars].strip()


def _tokenize(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9+#.]{2,}", text.casefold())}


def default_match_job(job: JobPosting, master_resume: dict[str, Any]) -> MatchResult:
    """Compute a deterministic keyword-overlap ATS match score."""
    skills = [str(skill).strip() for skill in master_resume.get("skills", []) if str(skill).strip()]
    job_text = f"{job.title} {job.description} {job.department or ''}".casefold()

    matched = [skill for skill in skills if skill.casefold() in job_text]
    missing = [skill for skill in skills if skill.casefold() not in job_text]

    if skills:
        skill_ratio = len(matched) / len(skills)
    else:
        skill_ratio = 0.0

    resume_tokens = _tokenize(
        " ".join(
            [
                str(master_resume.get("summary", "")),
                " ".join(skills),
            ]
        )
    )
    job_tokens = _tokenize(job_text)
    overlap_ratio = (len(resume_tokens & job_tokens) / len(resume_tokens)) if resume_tokens else 0.0

    score = round((0.7 * skill_ratio + 0.3 * overlap_ratio) * 100)
    score = max(0, min(100, score))

    rationale = (
        f"Matched {len(matched)}/{len(skills)} resume skills"
        if skills
        else "Scored via summary token overlap"
    )
    return MatchResult(
        company=job.company,
        job_id=job.job_id,
        score=score,
        matched_keywords=matched,
        missing_keywords=missing,
        rationale=rationale,
    )


def default_tailor_application(
    job: JobPosting,
    match: MatchResult,
    master_resume: dict[str, Any],
) -> TailoredApplication:
    """Build a TailoredApplication from the master resume and match keywords."""
    base_summary = str(master_resume.get("summary", "")).strip()
    if match.matched_keywords:
        top_skills = ", ".join(match.matched_keywords[:5])
        summary = f"{base_summary} Tailored for {job.title} at {job.company} ({top_skills}).".strip()
    else:
        summary = base_summary or f"Candidate applying for {job.title} at {job.company}."

    bullets: list[str] = []
    for role in master_resume.get("experience", []):
        for highlight in role.get("highlights", []):
            text = str(highlight).strip()
            if text:
                bullets.append(text)
    if not bullets:
        bullets = [f"Relevant background aligned with {job.title} requirements."]

    screening_defaults = {
        str(k): str(v)
        for k, v in (master_resume.get("screening_defaults") or {}).items()
        if str(k).strip() and str(v).strip()
    }

    return TailoredApplication(
        job=job,
        match=match,
        summary=summary,
        tailored_bullets=bullets[:5],
        screening_answers=screening_defaults,
        status="prepared",
    )


def build_job_agent_graph(
    *,
    database: JobDatabase,
    checkpointer: Any,
    ats_client: ATSClient | None = None,
    browser_runner: BrowserApplicationRunner | None = None,
    matcher: MatcherFn = default_match_job,
    tailor_fn: TailorFn = default_tailor_application,
) -> Any:
    """Compile the discover -> match -> tailor -> apply -> submit LangGraph workflow."""
    client = ats_client or ATSClient(database=database)
    runner = browser_runner or BrowserApplicationRunner(headless=True)

    def discover_node(state: JobAgentState) -> dict[str, Any]:
        exclude = [kw.casefold() for kw in state.get("exclude_keywords", []) if kw]

        async def _fetch_all() -> list[dict[str, Any]]:
            found: list[dict[str, Any]] = []
            for entry in state.get("companies", []):
                if not entry.get("enabled", True):
                    continue
                source = str(entry.get("source", "")).strip().casefold()
                token = str(entry.get("board_token", "")).strip()
                company_name = str(entry.get("name") or token).strip()
                if not token:
                    continue

                if source == "greenhouse":
                    postings = await client.fetch_greenhouse(token, company=company_name)
                elif source == "lever":
                    postings = await client.fetch_lever(token, company=company_name)
                elif source == "ashby":
                    postings = await client.fetch_ashby(token, company=company_name)
                else:
                    continue

                for posting in postings:
                    title_lower = posting.title.casefold()
                    if any(kw in title_lower for kw in exclude):
                        continue
                    found.append(posting.model_dump(mode="json"))
            return found

        return {"discovered_jobs": _run_async(_fetch_all())}

    def match_node(state: JobAgentState) -> dict[str, Any]:
        master_resume = state.get("master_resume", {})
        min_score = int(state.get("min_match_score", 70))

        best_job: JobPosting | None = None
        best_match: MatchResult | None = None
        for raw_job in state.get("discovered_jobs", []):
            job = JobPosting.model_validate(raw_job)
            sanitized_job = job.model_copy(
                update={"description": _sanitize_untrusted_text(job.description)}
            )
            result = matcher(sanitized_job, master_resume)
            if result.score < min_score:
                continue
            if best_match is None or result.score > best_match.score:
                best_job = sanitized_job
                best_match = result

        if best_job is None or best_match is None:
            return {"selected_job": None, "match_result": None}

        return {
            "selected_job": best_job.model_dump(mode="json"),
            "match_result": best_match.model_dump(mode="json"),
        }

    def route_after_match(state: JobAgentState) -> str:
        return "tailor_node" if state.get("selected_job") else END

    def tailor_node(state: JobAgentState) -> dict[str, Any]:
        job = JobPosting.model_validate(state["selected_job"])
        match = MatchResult.model_validate(state["match_result"])
        application = tailor_fn(job, match, state.get("master_resume", {}))
        database.log_application(
            job.company,
            job.job_id,
            status="prepared",
            match_score=match.score,
            detail=f"Prepared application for {job.title}",
        )
        return {"application": application.model_dump(mode="json")}

    def apply_node(state: JobAgentState) -> dict[str, Any]:
        application = TailoredApplication.model_validate(state["application"])
        candidate = dict(state.get("master_resume", {}).get("candidate") or {})
        try:
            raw_prefill = _run_async(runner.prefill_application(application, candidate))
            prefill = PrefillResult.model_validate(raw_prefill)
        except Exception as exc:
            prefill = PrefillResult(
                status="failed",
                apply_url=application.job.apply_url,
                message=f"Prefill failed: {type(exc).__name__}",
            )

        if prefill.status != "prefilled":
            database.log_application(
                application.job.company,
                application.job.job_id,
                status="failed",
                match_score=application.match.score,
                detail=prefill.message or prefill.status,
            )
        return {"prefill_result": prefill.model_dump(mode="json")}

    def route_after_apply(state: JobAgentState) -> str:
        prefill_raw = state.get("prefill_result") or {}
        return "submit_node" if prefill_raw.get("status") == "prefilled" else END

    def submit_node(state: JobAgentState) -> dict[str, Any]:
        application = TailoredApplication.model_validate(state["application"])
        approved = bool(state.get("approved", False))
        if not approved:
            database.log_application(
                application.job.company,
                application.job.job_id,
                status="rejected",
                match_score=application.match.score,
                detail="Rejected during CLI HITL review",
            )
            database.mark_processed(application.job.company, application.job.job_id)
            rejected = SubmissionResult(
                status="rejected",
                apply_url=application.job.apply_url,
                message="Rejected during CLI HITL review.",
            )
            return {"submission_result": rejected.model_dump(mode="json")}

        approved_app = application.model_copy(update={"status": "approved"})
        database.log_application(
            approved_app.job.company,
            approved_app.job.job_id,
            status="approved",
            match_score=approved_app.match.score,
            detail="Approved during CLI HITL review",
        )
        try:
            raw_result = _run_async(runner.submit_application(approved_app))
            submission = SubmissionResult.model_validate(raw_result)
        except Exception as exc:
            submission = SubmissionResult(
                status="failed",
                apply_url=approved_app.job.apply_url,
                message=f"Submission failed: {type(exc).__name__}",
            )

        log_status = "submitted" if submission.status == "submitted" else "failed"
        database.log_application(
            approved_app.job.company,
            approved_app.job.job_id,
            status=log_status,
            match_score=approved_app.match.score,
            detail=submission.message or submission.apply_url,
        )
        database.mark_processed(approved_app.job.company, approved_app.job.job_id)
        return {
            "application": approved_app.model_copy(
                update={"status": "submitted" if submission.status == "submitted" else "approved"}
            ).model_dump(mode="json"),
            "submission_result": submission.model_dump(mode="json"),
        }

    builder = StateGraph(JobAgentState)
    builder.add_node("discover_node", discover_node)
    builder.add_node("match_node", match_node)
    builder.add_node("tailor_node", tailor_node)
    builder.add_node("apply_node", apply_node)
    builder.add_node("submit_node", submit_node)

    builder.add_edge(START, "discover_node")
    builder.add_edge("discover_node", "match_node")
    builder.add_conditional_edges("match_node", route_after_match, {"tailor_node": "tailor_node", END: END})
    builder.add_edge("tailor_node", "apply_node")
    builder.add_conditional_edges("apply_node", route_after_apply, {"submit_node": "submit_node", END: END})
    builder.add_edge("submit_node", END)

    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["submit_node"],
    )


def run_job_agent_cli(
    *,
    companies_path: str | Path = "config/companies.yaml",
    resume_path: str | Path = "config/master_resume.json",
    db_path: str | Path = "job_agent.sqlite3",
    checkpoint_db_path: str | Path = "job_agent_checkpoints.sqlite3",
    headless: bool = False,
    prompt_fn: Callable[[str], str] = input,
) -> dict[str, Any]:
    """Run the job agent workflow and pause for y/n CLI confirmation before submit."""
    raw_cfg = yaml.safe_load(Path(companies_path).read_text(encoding="utf-8")) or {}
    companies_cfg = CompaniesConfig.model_validate(raw_cfg)
    resume_data = json.loads(Path(resume_path).read_text(encoding="utf-8"))

    initial_state: JobAgentState = {
        "companies": [company.model_dump(mode="json") for company in companies_cfg.companies],
        "master_resume": resume_data,
        "min_match_score": companies_cfg.settings.min_match_score,
        "exclude_keywords": list(companies_cfg.settings.exclude_keywords),
    }

    config = {"configurable": {"thread_id": f"job-agent-{uuid4().hex}"}}
    runner = BrowserApplicationRunner(headless=headless)

    try:
        with JobDatabase(db_path) as db, SqliteSaver.from_conn_string(str(checkpoint_db_path)) as saver:
            graph = build_job_agent_graph(
                database=db,
                checkpointer=saver,
                browser_runner=runner,
            )
            result = graph.invoke(initial_state, config=config)
            snapshot = graph.get_state(config)

            if "submit_node" not in (snapshot.next or ()):
                return result

            app_data = snapshot.values.get("application") or {}
            job_data = app_data.get("job") or {}
            match_data = app_data.get("match") or {}
            answer = prompt_fn(
                f"Submit application for {job_data.get('title')} at {job_data.get('company')} "
                f"(score={match_data.get('score')})? [y/N]: "
            )
            approved = answer.strip().casefold() in {"y", "yes"}
            graph.update_state(config, {"approved": approved})
            return graph.invoke(None, config=config)
    finally:
        _run_async(runner.close())


if __name__ == "__main__":
    run_job_agent_cli()
