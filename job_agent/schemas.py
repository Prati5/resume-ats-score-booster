"""Validated data models shared by the job-agent components."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List, Literal, Optional, Optional

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

JobSource = Literal["greenhouse", "lever", "ashby", "playwright"]
ApplicationStatus = Literal["prepared", "approved", "rejected", "submitted"]
PrefillStatus = Literal["prefilled", "blocked_captcha", "failed"]
SubmissionStatus = Literal["submitted", "rejected", "blocked_captcha", "failed"]

_HTTP_URL = TypeAdapter(AnyHttpUrl)


class JobPosting(BaseModel):
    """A normalized posting from a public ATS feed or browser fallback."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    company: str = Field(min_length=1)
    job_id: str = Field(min_length=1)
    source: JobSource
    title: str = Field(min_length=1)
    description: str = ""
    apply_url: str
    job_url: Optional[str] = None
    location: Optional[str] = None
    department: Optional[str] = None
    employment_type: Optional[str] = None
    posted_at: Optional[datetime] = None
    is_remote: Optional[bool] = None

    @field_validator("apply_url")
    @classmethod
    def validate_apply_url(cls, value: str) -> str:
        return str(_HTTP_URL.validate_python(value))

    @field_validator("job_url")
    @classmethod
    def validate_job_url(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return str(_HTTP_URL.validate_python(value))


class MatchResult(BaseModel):
    """ATS/semantic fit data for one normalized job posting."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    company: str = Field(min_length=1)
    job_id: str = Field(min_length=1)
    score: int = Field(ge=0, le=100)
    matched_keywords: list[str] = Field(default_factory=list)
    missing_keywords: list[str] = Field(default_factory=list)
    rationale: str = ""


class TailoredApplication(BaseModel):
    """Human-reviewable application content prepared for a matched posting."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    job: JobPosting
    match: MatchResult
    summary: str = Field(min_length=1)
    tailored_bullets: list[str] = Field(min_length=1)
    screening_answers: dict[str, str] = Field(default_factory=dict)
    resume_pdf_path: Optional[Path] = None
    status: ApplicationStatus = "prepared"

    @model_validator(mode="after")
    def match_targets_same_job(self) -> TailoredApplication:
        if self.job.company.casefold() != self.match.company.casefold():
            raise ValueError("match company must correspond to the application job")
        if self.job.job_id != self.match.job_id:
            raise ValueError("match job_id must correspond to the application job")
        return self


class PrefillResult(BaseModel):
    """Structured outcome from Playwright form pre-fill (never submits)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    status: PrefillStatus
    apply_url: str
    filled_fields: List[str] = Field(default_factory=list)
    captcha_detected: bool = False
    screenshot_path: Optional[str] = None
    message: str = ""


class SubmissionResult(BaseModel):
    """Structured outcome from the post-approval submission step."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    status: SubmissionStatus
    apply_url: str
    selector: Optional[str] = None
    message: str = ""


class CompanyTarget(BaseModel):
    """Validated company ATS feed target from config/companies.yaml."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    name: str = Field(min_length=1)
    source: JobSource
    board_token: str = ""
    careers_url: Optional[str] = None
    enabled: bool = True


class AgentSettingsConfig(BaseModel):
    """Validated settings block from config/companies.yaml."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    min_match_score: int = Field(default=70, ge=0, le=100)
    max_applications_per_run: int = Field(default=5, ge=1, le=50)
    exclude_keywords: List[str] = Field(default_factory=list)


class CompaniesConfig(BaseModel):
    """Top-level schema for config/companies.yaml."""

    model_config = ConfigDict(extra="ignore")

    settings: AgentSettingsConfig = Field(default_factory=AgentSettingsConfig)
    companies: List[CompanyTarget] = Field(default_factory=list)
