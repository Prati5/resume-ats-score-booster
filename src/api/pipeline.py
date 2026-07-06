import os
import tempfile
from typing import List

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from src.database import get_db
from src.models import ResumeAnalysis
from src.schemas.responses import MatchAnalysis
from src.services.llm_engine import analyze_resume
from src.services.parser import extract_text_from_pdf

router = APIRouter(prefix="/pipeline", tags=["pipeline"])


@router.post("/upload", response_model=MatchAnalysis, status_code=status.HTTP_200_OK)
async def upload_resume(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file")

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            content = await file.read()
            tmp.write(content)
            temp_path = tmp.name

        extracted_text = extract_text_from_pdf(temp_path)
        if not extracted_text.strip():
            raise HTTPException(status_code=422, detail="No text could be extracted from the PDF")

        analysis = analyze_resume(extracted_text)

        record = ResumeAnalysis(
            filename=file.filename,
            extracted_text=extracted_text,
            ats_score=analysis.get("ats_score"),
            feedback=analysis.get("feedback"),
            rewritten_bullets="\n".join(analysis.get("rewritten_bullets", [])),
        )
        db.add(record)
        db.commit()
        db.refresh(record)

        return MatchAnalysis(
            ats_score=analysis.get("ats_score", 0),
            feedback=analysis.get("feedback", ""),
            rewritten_bullets=analysis.get("rewritten_bullets", []),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
