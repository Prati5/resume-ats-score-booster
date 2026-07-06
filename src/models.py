from sqlalchemy import Column, Integer, String, Text, DateTime, Float
from sqlalchemy.sql import func

from src.database import Base


class ResumeAnalysis(Base):
    __tablename__ = "resume_analyses"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    extracted_text = Column(Text, nullable=True)
    ats_score = Column(Integer, nullable=True)
    feedback = Column(Text, nullable=True)
    rewritten_bullets = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
