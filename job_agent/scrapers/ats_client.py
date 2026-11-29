"""Async clients for public Greenhouse, Lever, and Ashby job feeds."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any, Optional
from urllib.parse import quote

import httpx

from job_agent.db import JobDatabase, make_job_key
from job_agent.schemas import JobPosting


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._ignored_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag.lower() in {"script", "style"}:
            self._ignored_depth += 1
        elif tag.lower() in {"br", "p", "div", "li", "h1", "h2", "h3"}:
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style"} and self._ignored_depth:
            self._ignored_depth -= 1
        elif tag.lower() in {"p", "div", "li", "h1", "h2", "h3"}:
            self._parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self._ignored_depth:
            self._parts.append(data)

    def text(self) -> str:
        return re.sub(r"\s+", " ", "".join(self._parts)).strip()


def _html_to_text(value: Any) -> str:
    if not isinstance(value, str) or not value:
        return ""
    parser = _HTMLTextExtractor()
    parser.feed(value)
    parser.close()
    return parser.text()


def _required_text(record: dict[str, Any], key: str, source: str) -> str:
    value = record.get(key)
    if value is None or isinstance(value, bool):
        raise ValueError(f"{source} posting is missing required field {key!r}")
    text = str(value).strip()
    if not text:
        raise ValueError(f"{source} posting has empty required field {key!r}")
    return text


def _optional_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("name")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _posted_at(value: Any, source: str, *, milliseconds: bool = False) -> Optional[datetime]:
    if value is None or value == "":
        return None
    try:
        if milliseconds:
            return datetime.fromtimestamp(float(value) / 1000, tz=timezone.utc)
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        if not isinstance(value, str):
            raise TypeError("expected an ISO date string or timestamp")
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    except (OverflowError, OSError, TypeError, ValueError) as error:
        raise ValueError(f"invalid {source} posting date {value!r}") from error


def _payload_jobs(payload: Any, source: str) -> list[dict[str, Any]]:
    if source == "lever":
        if not isinstance(payload, list):
            raise ValueError("Lever feed response must be a JSON array")
        jobs = payload
    else:
        if not isinstance(payload, dict) or not isinstance(payload.get("jobs"), list):
            raise ValueError(f"{source} feed response must contain a 'jobs' array")
        jobs = payload["jobs"]

    if any(not isinstance(job, dict) for job in jobs):
        raise ValueError(f"{source} feed contains a job record that is not an object")
    return jobs


class ATSClient:
    """Fetch and normalize public ATS feeds, excluding jobs already marked processed.

    An injected ``httpx.AsyncClient`` remains owned by the caller. Otherwise,
    each request uses and closes a short-lived client.
    """

    def __init__(
        self,
        database: Optional[JobDatabase] = None,
        client: Optional[httpx.AsyncClient] = None,
        timeout: float = 20.0,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.database = database
        self._client = client
        self._timeout = httpx.Timeout(timeout)

    async def _request_json(
        self,
        method: str,
        url: str,
        *,
        params: Optional[dict[str, str]] = None,
        json_body: Optional[dict[str, Any]] = None,
    ) -> Any:
        if self._client is not None:
            response = await self._client.request(
                method,
                url,
                params=params,
                json=json_body,
            )
        else:
            async with httpx.AsyncClient(timeout=self._timeout, follow_redirects=True) as client:
                response = await client.request(
                    method,
                    url,
                    params=params,
                    json=json_body,
                )
        response.raise_for_status()
        return response.json()

    def _only_new(self, postings: list[JobPosting]) -> list[JobPosting]:
        fresh: list[JobPosting] = []
        seen: set[str] = set()
        for posting in postings:
            key = make_job_key(posting.company, posting.job_id)
            if key in seen:
                continue
            seen.add(key)
            if self.database is not None and self.database.is_processed(
                posting.company,
                posting.job_id,
            ):
                continue
            fresh.append(posting)
        return fresh

    async def fetch_greenhouse(
        self,
        board_token: str,
        company: Optional[str] = None,
    ) -> list[JobPosting]:
        token = board_token.strip()
        if not token:
            raise ValueError("Greenhouse board_token must be non-empty")
        url = f"https://boards-api.greenhouse.io/v1/boards/{quote(token, safe='')}/jobs"
        payload = await self._request_json("GET", url, params={"content": "true"})
        records = _payload_jobs(payload, "Greenhouse")
        postings: list[JobPosting] = []
        for record in records:
            location = record.get("location")
            departments = record.get("departments")
            department = ", ".join(
                text
                for item in departments or []
                if (text := _optional_text(item)) is not None
            ) or None
            postings.append(
                JobPosting(
                    company=company or token,
                    job_id=_required_text(record, "id", "Greenhouse"),
                    source="greenhouse",
                    title=_required_text(record, "title", "Greenhouse"),
                    description=_html_to_text(record.get("content")),
                    apply_url=_required_text(record, "absolute_url", "Greenhouse"),
                    job_url=record.get("absolute_url"),
                    location=_optional_text(location),
                    department=department,
                    posted_at=_posted_at(record.get("created_at"), "Greenhouse"),
                )
            )
        return self._only_new(postings)

    async def fetch_lever(
        self,
        company_token: str,
        company: Optional[str] = None,
    ) -> list[JobPosting]:
        token = company_token.strip()
        if not token:
            raise ValueError("Lever company_token must be non-empty")
        url = f"https://api.lever.co/v0/postings/{quote(token, safe='')}"
        payload = await self._request_json("GET", url, params={"mode": "json"})
        records = _payload_jobs(payload, "lever")
        postings: list[JobPosting] = []
        for record in records:
            categories = record.get("categories")
            if not isinstance(categories, dict):
                categories = {}
            apply_url = record.get("applyUrl") or record.get("hostedUrl")
            postings.append(
                JobPosting(
                    company=company or token,
                    job_id=_required_text(record, "id", "Lever"),
                    source="lever",
                    title=_required_text(record, "text", "Lever"),
                    description=_html_to_text(
                        record.get("descriptionPlain") or record.get("description")
                    ),
                    apply_url=apply_url,
                    job_url=record.get("hostedUrl"),
                    location=_optional_text(categories.get("location")),
                    department=_optional_text(categories.get("team")),
                    employment_type=_optional_text(categories.get("commitment")),
                    posted_at=_posted_at(record.get("createdAt"), "Lever", milliseconds=True),
                )
            )
        return self._only_new(postings)

    async def fetch_ashby(
        self,
        board_token: str,
        company: Optional[str] = None,
    ) -> list[JobPosting]:
        token = board_token.strip()
        if not token:
            raise ValueError("Ashby board_token must be non-empty")
        url = f"https://api.ashbyhq.com/posting-api/job-board/{quote(token, safe='')}"
        payload = await self._request_json(
            "POST",
            url,
            json_body={"includeCompensation": False},
        )
        records = _payload_jobs(payload, "Ashby")
        postings: list[JobPosting] = []
        for record in records:
            job_url = record.get("jobUrl")
            postings.append(
                JobPosting(
                    company=company or token,
                    job_id=_required_text(record, "id", "Ashby"),
                    source="ashby",
                    title=_required_text(record, "title", "Ashby"),
                    description=_html_to_text(
                        record.get("descriptionPlain") or record.get("descriptionHtml")
                    ),
                    apply_url=record.get("applyUrl") or job_url,
                    job_url=job_url,
                    location=_optional_text(record.get("location")),
                    department=_optional_text(record.get("department")),
                    employment_type=_optional_text(record.get("employmentType")),
                    posted_at=_posted_at(record.get("publishedAt"), "Ashby"),
                    is_remote=(
                        record.get("isRemote")
                        if isinstance(record.get("isRemote"), bool)
                        else None
                    ),
                )
            )
        return self._only_new(postings)
