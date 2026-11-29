# Resume ATS Score Booster

A FastAPI-based application that accepts a resume PDF, extracts its text, and returns an ATS-focused analysis with feedback and rewritten bullet points.

The codebase targets Python 3.11 or newer.

## Features

- Upload a PDF resume through a FastAPI endpoint
- Extract text from the PDF using PyMuPDF
- Analyze the content with Gemini
- Store analysis results in a local SQLite database
- Return structured ATS feedback and rewritten bullet suggestions
- Discover public job postings from Greenhouse, Lever, and Ashby feeds through the modular `job_agent` package
- Auto apply selected jobs with human approval
## Project Structure

```text
config/                 # Settings and environment configuration
src/
  api/                  # API routes
  services/             # PDF parsing and LLM analysis
  schemas/              # Pydantic response models
  models.py             # SQLAlchemy models
  database.py           # Database setup
  main.py               # FastAPI app entry point
job_agent/
  __init__.py
  scrapers/
    __init__.py
    ats_client.py        # Async Greenhouse, Lever, and Ashby public-feed client
  db.py                  # Job deduplication and application event log
  schemas.py             # Pydantic job-agent data models
requirements.txt
.env
```

`job_agent` is kept separate from the existing FastAPI/SQLAlchemy application so its feed and workflow components can be used without changing the existing ATS scoring API. The first slice provides validated job/match/application schemas, SQLite deduplication and application logging, and async public-feed fetchers. The LangGraph and browser workflow are the next implementation slice.

## Setup

1. Create and activate a Python 3.11+ virtual environment

```bash
cd /Users/pratimabhat/Documents/Projects/resume-ats-score-booster
python3.11 -m venv venv
source venv/bin/activate
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Configure environment variables

Edit the `.env` file and set your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

4. Run the app

```bash
uvicorn src.main:app --reload
```

The API will be available at:

- http://127.0.0.1:8000/health
- http://127.0.0.1:8000/pipeline/upload

## API Example

Upload a PDF using curl:

```bash
curl -X POST "http://127.0.0.1:8000/pipeline/upload" \
  -F "file=@path/to/resume.pdf"
```

## Notes

- The app uses SQLite and creates the database file automatically on startup.
- If the Gemini API key is not configured, the app uses a safe fallback analysis instead of failing.


<img width="1469" height="798" alt="Screenshot 2026-11-29 at 7 33 25 PM" src="https://github.com/user-attachments/assets/16e457fd-ea33-44a9-918e-0c95513de75c" />

<img width="1134" height="460" alt="Screenshot 2026-11-29 at 7 38 49 PM" src="https://github.com/user-attachments/assets/14e7b7cb-0229-49a0-81a8-302d7529278d" />


