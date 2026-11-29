"""Playwright browser runner with URL, CAPTCHA, and HITL approval guardrails."""

from __future__ import annotations

import ipaddress
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from job_agent.schemas import PrefillResult, SubmissionResult, TailoredApplication

_FIELD_SELECTORS: dict[str, tuple[str, ...]] = {
    "first_name": (
        "input[name*='first_name' i]",
        "input[id*='first_name' i]",
        "input[autocomplete='given-name']",
    ),
    "last_name": (
        "input[name*='last_name' i]",
        "input[id*='last_name' i]",
        "input[autocomplete='family-name']",
    ),
    "full_name": (
        "input[name='name']",
        "input[id='name']",
        "input[autocomplete='name']",
    ),
    "email": (
        "input[type='email']",
        "input[name*='email' i]",
        "input[id*='email' i]",
    ),
    "phone": (
        "input[type='tel']",
        "input[name*='phone' i]",
        "input[id*='phone' i]",
    ),
    "location": (
        "input[name*='location' i]",
        "input[id*='location' i]",
    ),
    "linkedin_url": (
        "input[name*='linkedin' i]",
        "input[id*='linkedin' i]",
    ),
    "github_url": (
        "input[name*='github' i]",
        "input[id*='github' i]",
    ),
    "portfolio_url": (
        "input[name*='portfolio' i]",
        "input[name*='website' i]",
        "input[id*='website' i]",
    ),
}

_CAPTCHA_SELECTORS: tuple[str, ...] = (
    "iframe[src*='recaptcha' i]",
    "iframe[src*='hcaptcha' i]",
    "iframe[src*='challenges.cloudflare.com' i]",
    "[class*='g-recaptcha' i]",
    "[class*='h-captcha' i]",
    "[class*='cf-turnstile' i]",
)

_SUBMIT_SELECTORS: tuple[str, ...] = (
    "button[type='submit']",
    "input[type='submit']",
    "button:has-text('Submit Application')",
    "button:has-text('Submit')",
)


def validate_apply_url(url: str, *, allow_insecure_http: bool = False) -> str:
    """Validate that an application URL uses HTTPS and does not target local/private IPs."""
    parsed = urlparse(url.strip())
    allowed_schemes = {"https", "http"} if allow_insecure_http else {"https"}
    if parsed.scheme.casefold() not in allowed_schemes:
        raise ValueError(f"Blocked unsafe URL scheme {parsed.scheme!r}; expected HTTPS")

    hostname = (parsed.hostname or "").strip().casefold()
    if not hostname:
        raise ValueError("Blocked application URL without a hostname")
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        raise ValueError(f"Blocked local hostname {hostname!r}")

    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        ip = None

    if ip is not None and (
        ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast
    ):
        raise ValueError(f"Blocked non-public IP address {hostname!r}")

    return url


class BrowserApplicationRunner:
    """Automates ATS form pre-fill and explicit post-approval submission via Playwright."""

    def __init__(
        self,
        *,
        headless: bool = False,
        timeout_ms: int = 15000,
        allow_insecure_http: bool = False,
    ) -> None:
        self.headless = headless
        self.timeout_ms = timeout_ms
        self.allow_insecure_http = allow_insecure_http
        self._playwright: Any = None
        self._browser: Any = None
        self._page: Any = None

    async def _ensure_page(self) -> Any:
        if self._page is not None:
            return self._page
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise RuntimeError(
                "Playwright is not installed. Run `pip install playwright && playwright install chromium`."
            ) from exc

        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(headless=self.headless)
        context = await self._browser.new_context()
        self._page = await context.new_page()
        self._page.set_default_timeout(self.timeout_ms)
        return self._page

    async def _detect_captcha(self, page: Any) -> bool:
        for selector in _CAPTCHA_SELECTORS:
            try:
                if await page.locator(selector).count() > 0:
                    return True
            except Exception:
                continue
        return False

    async def _fill_first_matching(
        self,
        page: Any,
        selectors: tuple[str, ...],
        value: str,
    ) -> bool:
        for selector in selectors:
            locator = page.locator(selector).first
            try:
                if await locator.count() > 0 and await locator.is_visible():
                    await locator.fill(value)
                    return True
            except Exception:
                continue
        return False

    async def prefill_application(
        self,
        application: TailoredApplication,
        candidate: dict[str, Any],
        *,
        screenshot_path: str | Path | None = None,
    ) -> PrefillResult:
        """Navigate to the apply URL and fill candidate fields without submitting."""
        safe_url = validate_apply_url(
            application.job.apply_url,
            allow_insecure_http=self.allow_insecure_http,
        )
        page = await self._ensure_page()
        await page.goto(safe_url, wait_until="domcontentloaded")

        if await self._detect_captcha(page):
            return PrefillResult(
                status="blocked_captcha",
                apply_url=safe_url,
                captcha_detected=True,
                message="CAPTCHA or anti-bot challenge detected; manual completion required.",
            )

        first_name = str(candidate.get("first_name", "")).strip()
        last_name = str(candidate.get("last_name", "")).strip()
        full_name = str(candidate.get("full_name") or f"{first_name} {last_name}").strip()

        values = {
            "first_name": first_name,
            "last_name": last_name,
            "full_name": full_name,
            "email": str(candidate.get("email", "")).strip(),
            "phone": str(candidate.get("phone", "")).strip(),
            "location": str(candidate.get("location", "")).strip(),
            "linkedin_url": str(candidate.get("linkedin_url", "")).strip(),
            "github_url": str(candidate.get("github_url", "")).strip(),
            "portfolio_url": str(candidate.get("portfolio_url", "")).strip(),
        }

        filled_fields: list[str] = []
        for field_name, selectors in _FIELD_SELECTORS.items():
            value = values.get(field_name, "")
            if value and await self._fill_first_matching(page, selectors, value):
                filled_fields.append(field_name)

        resume_path = application.resume_pdf_path
        if (
            resume_path is not None
            and resume_path.is_file()
            and resume_path.suffix.casefold() == ".pdf"
        ):
            file_input = page.locator("input[type='file']").first
            try:
                if await file_input.count() > 0:
                    await file_input.set_input_files(str(resume_path.resolve()))
                    filled_fields.append("resume_pdf")
            except Exception:
                pass

        saved_screenshot: str | None = None
        if screenshot_path is not None:
            target = Path(screenshot_path).resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            await page.screenshot(path=str(target), full_page=True)
            saved_screenshot = str(target)

        return PrefillResult(
            status="prefilled",
            apply_url=safe_url,
            filled_fields=filled_fields,
            captcha_detected=False,
            screenshot_path=saved_screenshot,
            message="Form pre-filled; awaiting human approval before submit.",
        )

    async def submit_application(self, application: TailoredApplication) -> SubmissionResult:
        """Click the final submit button only after explicit human approval."""
        if application.status != "approved":
            raise ValueError("Refusing to submit application without 'approved' status")

        safe_url = validate_apply_url(
            application.job.apply_url,
            allow_insecure_http=self.allow_insecure_http,
        )
        page = await self._ensure_page()
        if not getattr(page, "url", ""):
            await page.goto(safe_url, wait_until="domcontentloaded")

        if await self._detect_captcha(page):
            return SubmissionResult(
                status="blocked_captcha",
                apply_url=safe_url,
                message="CAPTCHA detected before submission; stopped without submitting.",
            )

        for selector in _SUBMIT_SELECTORS:
            locator = page.locator(selector).first
            try:
                if await locator.count() > 0 and await locator.is_visible():
                    await locator.click()
                    return SubmissionResult(
                        status="submitted",
                        apply_url=safe_url,
                        selector=selector,
                        message="Application submitted via Playwright.",
                    )
            except Exception:
                continue

        return SubmissionResult(
            status="failed",
            apply_url=safe_url,
            message="Could not locate a visible submit button on the application page.",
        )

    async def close(self) -> None:
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._playwright is not None:
            await self._playwright.stop()
            self._playwright = None
        self._page = None

    async def __aenter__(self) -> BrowserApplicationRunner:
        return self

    async def __aexit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        await self.close()
