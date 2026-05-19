from fastapi import FastAPI
from pydantic import BaseModel
from bs4 import BeautifulSoup
import requests
import trafilatura
from ddgs import DDGS
import uvicorn

# --------------------------------------------------
# APP
# --------------------------------------------------

app = FastAPI(
    title="Llama AI Deep Research Backend"
)

# --------------------------------------------------
# REQUEST MODEL
# --------------------------------------------------

class ResearchRequest(BaseModel):
    query: str

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

MAX_RESULTS = 3
MAX_CONTENT_CHARS = 4000
REQUEST_TIMEOUT = 10

# --------------------------------------------------
# CLEAN TEXT
# --------------------------------------------------

def clean_text(text: str) -> str:

    if not text:
        return ""

    text = text.replace("\n\n\n", "\n\n")
    text = text.replace("\t", " ")

    return text.strip()

# --------------------------------------------------
# EXTRACT WEBPAGE CONTENT
# --------------------------------------------------

def extract_content(url: str) -> str:

    try:

        response = requests.get(
            url,
            timeout=REQUEST_TIMEOUT,
            headers={
                "User-Agent": (
                    "Mozilla/5.0"
                )
            }
        )

        if response.status_code != 200:
            return ""

        downloaded = response.text

        extracted = trafilatura.extract(
            downloaded,
            include_links=False,
            include_images=False,
            favor_precision=True
        )

        if not extracted:
            return ""

        extracted = clean_text(extracted)

        return extracted[:MAX_CONTENT_CHARS]

    except Exception:
        return ""

# --------------------------------------------------
# SEARCH + RESEARCH
# --------------------------------------------------

def perform_research(query: str):

    research_results = []

    try:

        with DDGS() as ddgs:

            search_results = list(
                ddgs.text(
                    query,
                    max_results=MAX_RESULTS
                )
            )

        if not search_results:
            return []

        for item in search_results:

            try:

                title = item.get("title", "")
                url = item.get("href", "")
                snippet = item.get("body", "")

                if not url:
                    continue

                content = extract_content(url)

                if not content:
                    content = snippet

                if not content:
                    continue

                research_results.append({
                    "title": title,
                    "url": url,
                    "content": content
                })

            except Exception:
                continue

        return research_results

    except Exception:
        return []

# --------------------------------------------------
# ROOT
# --------------------------------------------------

@app.get("/")
async def root():

    return {
        "status": "running"
    }

# --------------------------------------------------
# DEEP RESEARCH ENDPOINT
# --------------------------------------------------

@app.post("/deep-research")
async def deep_research(req: ResearchRequest):

    query = req.query.strip()

    if not query:

        return {
            "success": False,
            "message": "Query is empty.",
            "results": []
        }

    results = perform_research(query)

    if not results:

        return {
            "success": False,
            "message": (
                "No useful research results found."
            ),
            "results": []
        }

    return {
        "success": True,
        "query": query,
        "results": results
    }

# --------------------------------------------------
# START
# --------------------------------------------------

if __name__ == "__main__":

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )