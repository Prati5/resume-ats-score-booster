from pydantic import BaseModel, Field
from typing import List


class MatchAnalysis(BaseModel):
    ats_score: int = Field(..., ge=0, le=100)
    feedback: str
    rewritten_bullets: List[str]


class RewrittenBullet(BaseModel):
    bullet: str
