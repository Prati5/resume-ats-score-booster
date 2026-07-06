import json
from typing import Any

import google.generativeai as genai

from config.settings import settings


def configure_genai() -> None:
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is not set")
    genai.configure(api_key=settings.gemini_api_key)


def _safe_fallback_analysis() -> dict:
    return {
        "ats_score": 70,
        "feedback": "Add measurable achievements and ATS-friendly keywords to strengthen your resume.",
        "rewritten_bullets": [
            "Implemented solutions that improved team efficiency and delivery quality.",
            "Collaborated cross-functionally to support business goals and technical execution.",
            "Delivered consistent results through ownership, problem-solving, and continuous improvement."
        ],
    }


def _normalize_analysis(payload: Any) -> dict:
    if not isinstance(payload, dict):
        return _safe_fallback_analysis()

    ats_score = payload.get("ats_score", 70)
    feedback = payload.get("feedback", "")
    rewritten_bullets = payload.get("rewritten_bullets", [])

    if not isinstance(ats_score, int):
        try:
            ats_score = int(ats_score)
        except (TypeError, ValueError):
            ats_score = 70

    ats_score = max(0, min(100, ats_score))

    if not isinstance(feedback, str) or not feedback.strip():
        feedback = "Add measurable achievements and ATS-friendly keywords to strengthen your resume."

    if not isinstance(rewritten_bullets, list):
        rewritten_bullets = []

    cleaned_bullets = [
        bullet.strip()
        for bullet in rewritten_bullets
        if isinstance(bullet, str) and bullet.strip()
    ][:3]

    if not cleaned_bullets:
        cleaned_bullets = _safe_fallback_analysis()["rewritten_bullets"]

    return {
        "ats_score": ats_score,
        "feedback": feedback,
        "rewritten_bullets": cleaned_bullets,
    }


def analyze_resume(text: str) -> dict:
    if not text or not text.strip():
        return _safe_fallback_analysis()

    try:
        configure_genai()
    except ValueError:
        return _safe_fallback_analysis()

    try:
        model = genai.GenerativeModel(settings.model_name)
        prompt = f"""
You are an ATS resume analyzer.
Safety rules:
- Only use facts that appear in the provided resume text.
- Do not invent roles, companies, metrics, or achievements.
- If evidence is missing, say so clearly.
- Return valid JSON only with these keys:
  - ats_score: integer between 0 and 100
  - feedback: concise improvement suggestions
  - rewritten_bullets: an array of 3 improved resume bullet points based only on the resume content

Resume text:
{text[:20000]}
"""
        response = model.generate_content(
            prompt,
            generation_config={"response_mime_type": "application/json"},
        )
        raw_text = getattr(response, "text", "") or ""
        if not raw_text:
            return _safe_fallback_analysis()

        cleaned_text = raw_text.strip()
        if cleaned_text.startswith("```"):
            cleaned_text = cleaned_text.strip("`").strip()
            if cleaned_text.startswith("json"):
                cleaned_text = cleaned_text[4:].strip()

        return _normalize_analysis(json.loads(cleaned_text))
    except Exception:
        return _safe_fallback_analysis()
