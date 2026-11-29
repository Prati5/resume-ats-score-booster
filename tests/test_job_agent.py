"""Deterministic pytest suite for job_agent schemas, SQLite store, ATS scrapers, and LangGraph HITL."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import ValidationError

from job_agent.agents.browser_runner import BrowserApplicationRunner, validate_apply_url
from job_agent.agents.graph import build_job_agent_graph
from job_agent.db import JobDatabase, make_job_key
from job_agent.schemas import (
    JobPosting,
    MatchResult,
    PrefillResult,
    SubmissionResult,
    TailoredApplication,
)
from job_agent.scrapers.ats_client import ATSClient

SAMPLE_RESUME: dict[str, object] = {
    "candidate": {
        "first_name": "Alex",
        "last_name": "Morgan",
        "email": "alex.morgan@example.com",
        "phone": "+1-555-010-2030",
    },
    "summary": "Backend Python engineer building FastAPI and LangGraph systems.",
    "skills": ["Python", "FastAPI", "LangGraph", "SQLite"],
    "experience": [
        {
            "company": "Acme",
            "title": "Software Engineer",
            "highlights": ["Built async FastAPI services and LangGraph workflows."],
        }
    ],
    "screening_defaults": {"years_of_experience": "4"},
}


def test_tailored_application_requires_matching_job_and_match() -> None:
    job = JobPosting(
        company="Acme",
        job_id="123",
        source="greenhouse",
        title="Backend Engineer",
        apply_url="https://boards.greenhouse.io/acme/jobs/123",
    )
    mismatched = MatchResult(company="OtherCo", job_id="123", score=88)
    with pytest.raises(ValidationError):
        TailoredApplication(
            job=job,
            match=mismatched,
            summary="Experienced Python engineer.",
            tailored_bullets=["Built FastAPI services."],
        )

    matched = MatchResult(company="acme", job_id="123", score=88)
    app = TailoredApplication(
        job=job,
        match=matched,
        summary="Experienced Python engineer.",
        tailored_bullets=["Built FastAPI services."],
    )
    assert app.status == "prepared"


def test_sqlite_deduplication_and_application_logging(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs.sqlite3"
    with JobDatabase(db_path) as db:
        assert make_job_key("Acme ", "101") == make_job_key("acme", "101")
        assert db.is_processed("Acme", "101") is False

        log_id = db.log_application(
            "Acme",
            "101",
            status="prepared",
            match_score=82,
            detail="Tailored resume ready",
        )
        assert log_id > 0
        assert db.is_processed("Acme", "101") is False

        db.mark_processed("Acme", "101")
        assert db.is_processed("acme", "101") is True

        logs = db.get_application_log("Acme", "101")
        assert len(logs) == 1
        assert logs[0]["status"] == "prepared"
        assert logs[0]["match_score"] == 82


@respx.mock
def test_ats_client_greenhouse_lever_ashby_with_respx() -> None:
    respx.get("https://boards-api.greenhouse.io/v1/boards/acme/jobs").mock(
        return_value=httpx.Response(
            200,
            json={
                "jobs": [
                    {
                        "id": 101,
                        "title": "Old Role",
                        "content": "<p>Python</p>",
                        "absolute_url": "https://boards.greenhouse.io/acme/jobs/101",
                    },
                    {
                        "id": 102,
                        "title": "Backend Engineer",
                        "content": "<p>Build <b>Python</b> and FastAPI APIs.</p>",
                        "absolute_url": "https://boards.greenhouse.io/acme/jobs/102",
                        "location": {"name": "Remote"},
                        "departments": [{"name": "Engineering"}],
                        "created_at": "2026-10-01T12:00:00Z",
                    },
                ]
            },
        )
    )
    respx.get("https://api.lever.co/v0/postings/leverco").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "id": "lev-1",
                    "text": "AI Engineer",
                    "descriptionPlain": "LangGraph workflows",
                    "applyUrl": "https://jobs.lever.co/leverco/lev-1/apply",
                    "hostedUrl": "https://jobs.lever.co/leverco/lev-1",
                    "categories": {
                        "location": "San Francisco, CA",
                        "team": "AI",
                        "commitment": "Full-time",
                    },
                    "createdAt": 1760000000000,
                }
            ],
        )
    )
    respx.post("https://api.ashbyhq.com/posting-api/job-board/ashbyco").mock(
        return_value=httpx.Response(
            200,
            json={
                "jobs": [
                    {
                        "id": "ash-1",
                        "title": "Platform Engineer",
                        "descriptionPlain": "Kubernetes and Python",
                        "jobUrl": "https://jobs.ashbyhq.com/ashbyco/ash-1",
                        "applyUrl": "https://jobs.ashbyhq.com/ashbyco/ash-1/application",
                        "location": "Remote",
                        "department": "Platform",
                        "employmentType": "FullTime",
                        "publishedAt": "2026-10-05T08:30:00Z",
                        "isRemote": True,
                    }
                ]
            },
        )
    )

    async def _run() -> None:
        with JobDatabase(":memory:") as db:
            db.mark_processed("Acme", "101")
            ats = ATSClient(database=db)

            gh_jobs = await ats.fetch_greenhouse("acme", company="Acme")
            assert [j.job_id for j in gh_jobs] == ["102"]
            assert gh_jobs[0].source == "greenhouse"

            lever_jobs = await ats.fetch_lever("leverco", company="LeverCo")
            assert len(lever_jobs) == 1
            assert lever_jobs[0].title == "AI Engineer"
            assert lever_jobs[0].department == "AI"

            ashby_jobs = await ats.fetch_ashby("ashbyco", company="AshbyCo")
            assert len(ashby_jobs) == 1
            assert ashby_jobs[0].is_remote is True

    asyncio.run(_run())


@respx.mock
@pytest.mark.parametrize("approved", [True, False])
def test_langgraph_hitl_interrupt_before_submit(tmp_path: Path, approved: bool) -> None:
    respx.get("https://boards-api.greenhouse.io/v1/boards/acme/jobs").mock(
        return_value=httpx.Response(
            200,
            json={
                "jobs": [
                    {
                        "id": 555,
                        "title": "Senior Python Engineer",
                        "content": "<p>Python, FastAPI, LangGraph, and SQLite experience.</p>",
                        "absolute_url": "https://boards.greenhouse.io/acme/jobs/555",
                        "location": {"name": "Remote"},
                    }
                ]
            },
        )
    )

    mock_runner = MagicMock()
    mock_runner.prefill_application = AsyncMock(
        return_value=PrefillResult(
            status="prefilled",
            apply_url="https://boards.greenhouse.io/acme/jobs/555",
            filled_fields=["first_name", "last_name", "email"],
        )
    )
    mock_runner.submit_application = AsyncMock(
        return_value=SubmissionResult(
            status="submitted",
            apply_url="https://boards.greenhouse.io/acme/jobs/555",
        )
    )

    db_path = tmp_path / "agent.sqlite3"
    checkpoint_path = tmp_path / "checkpoints.sqlite3"
    thread_config = {"configurable": {"thread_id": f"test-thread-{approved}"}}

    with JobDatabase(db_path) as db, SqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
        graph = build_job_agent_graph(
            database=db,
            checkpointer=saver,
            browser_runner=mock_runner,
        )
        initial_state = {
            "companies": [
                {
                    "name": "Acme",
                    "source": "greenhouse",
                    "board_token": "acme",
                    "enabled": True,
                }
            ],
            "master_resume": SAMPLE_RESUME,
            "min_match_score": 50,
            "exclude_keywords": [],
        }

        graph.invoke(initial_state, config=thread_config)
        snapshot = graph.get_state(thread_config)

        # Graph must pause right before submit_node after pre-filling the form.
        assert snapshot.next == ("submit_node",)
        assert snapshot.values["prefill_result"]["status"] == "prefilled"
        mock_runner.prefill_application.assert_awaited_once()
        mock_runner.submit_application.assert_not_called()

        # Simulate CLI y/n approval and resume from the SQLite checkpoint.
        graph.update_state(thread_config, {"approved": approved})
        final_state = graph.invoke(None, config=thread_config)
        assert graph.get_state(thread_config).next == ()

        logs = db.get_application_log("Acme", "555")
        statuses = [entry["status"] for entry in logs]
        assert db.is_processed("Acme", "555") is True

        if approved:
            mock_runner.submit_application.assert_awaited_once()
            submitted_arg = mock_runner.submit_application.await_args.args[0]
            assert submitted_arg.status == "approved"
            assert final_state["submission_result"]["status"] == "submitted"
            assert statuses == ["prepared", "approved", "submitted"]
        else:
            mock_runner.submit_application.assert_not_called()
            assert final_state["submission_result"]["status"] == "rejected"
            assert statuses == ["prepared", "rejected"]


def test_security_guardrails_url_and_approval() -> None:
    assert (
        validate_apply_url("https://boards.greenhouse.io/acme/jobs/1")
        == "https://boards.greenhouse.io/acme/jobs/1"
    )
    for bad_url in (
        "http://boards.greenhouse.io/acme/jobs/1",
        "file:///etc/passwd",
        "https://localhost/apply",
        "https://127.0.0.1/apply",
        "https://192.168.1.10/apply",
    ):
        with pytest.raises(ValueError):
            validate_apply_url(bad_url)

    runner = BrowserApplicationRunner(headless=True)
    unapproved_app = TailoredApplication(
        job=JobPosting(
            company="Acme",
            job_id="99",
            source="greenhouse",
            title="Engineer",
            apply_url="https://boards.greenhouse.io/acme/jobs/99",
        ),
        match=MatchResult(company="Acme", job_id="99", score=90),
        summary="Summary",
        tailored_bullets=["Bullet 1"],
        status="prepared",
    )
    with pytest.raises(ValueError, match="approved"):
        asyncio.run(runner.submit_application(unapproved_app))


@respx.mock
def test_captcha_guardrail_halts_before_submit(tmp_path: Path) -> None:
    respx.get("https://boards-api.greenhouse.io/v1/boards/acme/jobs").mock(
        return_value=httpx.Response(
            200,
            json={
                "jobs": [
                    {
                        "id": 777,
                        "title": "Python Engineer",
                        "content": "<p>Python FastAPI LangGraph SQLite</p>",
                        "absolute_url": "https://boards.greenhouse.io/acme/jobs/777",
                    }
                ]
            },
        )
    )

    mock_runner = MagicMock()
    mock_runner.prefill_application = AsyncMock(
        return_value=PrefillResult(
            status="blocked_captcha",
            apply_url="https://boards.greenhouse.io/acme/jobs/777",
            captcha_detected=True,
            message="CAPTCHA detected",
        )
    )
    mock_runner.submit_application = AsyncMock()

    with (
        JobDatabase(tmp_path / "agent.sqlite3") as db,
        SqliteSaver.from_conn_string(str(tmp_path / "checkpoints.sqlite3")) as saver,
    ):
        graph = build_job_agent_graph(
            database=db,
            checkpointer=saver,
            browser_runner=mock_runner,
        )
        thread_config = {"configurable": {"thread_id": "captcha-thread"}}
        final_state = graph.invoke(
            {
                "companies": [
                    {"name": "Acme", "source": "greenhouse", "board_token": "acme", "enabled": True}
                ],
                "master_resume": SAMPLE_RESUME,
                "min_match_score": 50,
            },
            config=thread_config,
        )

        assert graph.get_state(thread_config).next == ()
        assert final_state["prefill_result"]["status"] == "blocked_captcha"
        mock_runner.submit_application.assert_not_called()
        statuses = [row["status"] for row in db.get_application_log("Acme", "777")]
        assert statuses == ["prepared", "failed"]
