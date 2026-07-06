from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.pipeline import router as pipeline_router
from src.database import Base, engine
from src.models import ResumeAnalysis

Base.metadata.create_all(bind=engine)

app = FastAPI(title="Resume ATS Score Booster")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(pipeline_router)


@app.get("/health")
def health_check():
    return {"status": "ok"}
