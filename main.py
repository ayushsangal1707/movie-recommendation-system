import os
import pickle
from typing import List, Dict, Any, Optional, Tuple

import httpx
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

# =========================
# ENV
# =========================

load_dotenv()

OMDB_API_KEY = os.getenv("OMDB_API_KEY")

if not OMDB_API_KEY:
    raise RuntimeError(
        "OMDB_API_KEY missing. Add OMDB_API_KEY=xxxx in .env"
    )

OMDB_BASE = "http://www.omdbapi.com/"

# =========================
# APP
# =========================

app = FastAPI(title="Movie Recommender API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# FILES
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DF_PATH = os.path.join(BASE_DIR, "df.pkl")
INDICES_PATH = os.path.join(BASE_DIR, "indices.pkl")
TFIDF_MATRIX_PATH = os.path.join(BASE_DIR, "tfidf_matrix.pkl")

df = None
indices_obj = None
tfidf_matrix = None
TITLE_TO_IDX = None

# =========================
# STARTUP
# =========================

@app.on_event("startup")
def startup():

    global df
    global indices_obj
    global tfidf_matrix
    global TITLE_TO_IDX

    with open(DF_PATH, "rb") as f:
        df = pickle.load(f)

    with open(INDICES_PATH, "rb") as f:
        indices_obj = pickle.load(f)

    with open(TFIDF_MATRIX_PATH, "rb") as f:
        tfidf_matrix = pickle.load(f)

    TITLE_TO_IDX = {}

    for k, v in indices_obj.items():
        TITLE_TO_IDX[str(k).strip().lower()] = int(v)

# =========================
# OMDB
# =========================

async def omdb_get(params: Dict[str, Any]):

    params["apikey"] = OMDB_API_KEY

    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.get(
            OMDB_BASE,
            params=params
        )

    data = response.json()

    if data.get("Response") == "False":
        raise HTTPException(
            status_code=404,
            detail=data.get("Error")
        )

    return data

# =========================
# TF-IDF
# =========================

def get_local_idx(title: str):

    key = title.strip().lower()

    if key not in TITLE_TO_IDX:
        raise HTTPException(
            status_code=404,
            detail=f"Movie not found in dataset: {title}"
        )

    return TITLE_TO_IDX[key]

def tfidf_recommend(title: str, top_n: int = 10):

    idx = get_local_idx(title)

    qv = tfidf_matrix[idx]

    scores = (tfidf_matrix @ qv.T).toarray().ravel()

    order = np.argsort(-scores)

    output = []

    for i in order:

        if i == idx:
            continue

        movie_title = str(df.iloc[i]["title"])

        output.append(
            {
                "title": movie_title,
                "score": float(scores[i])
            }
        )

        if len(output) >= top_n:
            break

    return output

# =========================
# ROUTES
# =========================

@app.get("/")
def root():
    return {"status": "running"}

@app.get("/search")
async def search_movie(
    query: str = Query(...)
):
    return await omdb_get(
        {
            "s": query
        }
    )

@app.get("/details")
async def movie_details(
    title: str = Query(...)
):
    return await omdb_get(
        {
            "t": title,
            "plot": "full"
        }
    )

@app.get("/recommend")
async def recommend(
    title: str = Query(...),
    top_n: int = Query(10)
):

    recommendations = tfidf_recommend(
        title,
        top_n
    )

    return {
        "movie": title,
        "recommendations": recommendations
    }