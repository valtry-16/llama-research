from fastapi import FastAPI
from pydantic import BaseModel
import requests
import trafilatura
from ddgs import DDGS
import uvicorn
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------
# APP
# --------------------------------------------------

app = FastAPI(
    title="Llama AI Advanced Research Backend"
)

# --------------------------------------------------
# EMBEDDING MODEL
# --------------------------------------------------

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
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
REQUEST_TIMEOUT = 10

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

TOP_RELEVANT_CHUNKS = 5

MAX_FINAL_CONTEXT_CHARS = 8000

# --------------------------------------------------
# CLEAN TEXT
# --------------------------------------------------

def clean_text(text: str):

    if not text:
        return ""

    text = text.replace("\n\n\n", "\n\n")
    text = text.replace("\t", " ")

    return text.strip()

# --------------------------------------------------
# CHUNKING
# --------------------------------------------------

def chunk_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = words[start:end]

        chunks.append(
            " ".join(chunk)
        )

        start += chunk_size - overlap

    return chunks

# --------------------------------------------------
# EXTRACT CONTENT
# --------------------------------------------------

def extract_content(url):

    try:

        response = requests.get(
            url,
            timeout=REQUEST_TIMEOUT,
            headers={
                "User-Agent": "Mozilla/5.0"
            }
        )

        if response.status_code != 200:
            return ""

        extracted = trafilatura.extract(
            response.text,
            include_links=False,
            include_images=False,
            favor_precision=True
        )

        if not extracted:
            return ""

        return clean_text(extracted)

    except Exception:
        return ""

# --------------------------------------------------
# SEMANTIC RANKING
# --------------------------------------------------

def rank_chunks(query, chunks):

    if not chunks:
        return []

    try:

        query_embedding = embedding_model.encode(
            [query]
        )

        chunk_embeddings = embedding_model.encode(
            chunks
        )

        similarities = cosine_similarity(
            query_embedding,
            chunk_embeddings
        )[0]

        ranked = sorted(
            zip(chunks, similarities),
            key=lambda x: x[1],
            reverse=True
        )

        top_chunks = ranked[:TOP_RELEVANT_CHUNKS]

        return [
            chunk for chunk, score in top_chunks
        ]

    except Exception:
        return chunks[:TOP_RELEVANT_CHUNKS]

# --------------------------------------------------
# COMPRESS TEXT
# --------------------------------------------------

def compress_chunks(chunks):

    compressed = []

    total_chars = 0

    for chunk in chunks:

        chunk = chunk.strip()

        if not chunk:
            continue

        remaining = (
            MAX_FINAL_CONTEXT_CHARS
            - total_chars
        )

        if remaining <= 0:
            break

        chunk = chunk[:remaining]

        compressed.append(chunk)

        total_chars += len(chunk)

    return "\n\n".join(compressed)

# --------------------------------------------------
# RESEARCH PIPELINE
# --------------------------------------------------

def perform_research(query):

    final_results = []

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

                chunks = chunk_text(content)

                ranked_chunks = rank_chunks(
                    query,
                    chunks
                )

                compressed_content = compress_chunks(
                    ranked_chunks
                )

                if not compressed_content:
                    continue

                final_results.append({
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "content": compressed_content
                })

            except Exception:
                continue

        return final_results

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

import os

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 10000))

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=port
    )