import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION",
    "itsm_knowledge_base"
)

MODEL_NAME = "sentence-transformers/all-minilm-l6-v2"

if not QDRANT_URL or not QDRANT_API_KEY:
    raise ValueError(
        "QDRANT_URL or QDRANT_API_KEY is missing from the .env file."
    )

client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    cloud_inference=True
)

# THIS IS IMPORTANT
app = FastAPI(
    title="ITSM Qdrant Knowledge Assistant",
    description="Semantic search API using Qdrant Cloud",
    version="1.0.0"
)


class SearchRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {
        "message": "ITSM Qdrant Knowledge Assistant is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/search")
def search_knowledge_base(request: SearchRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid question."
        )

    try:
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.Document(
                text=question,
                model=MODEL_NAME
            ),
            limit=3,
            with_payload=True
        )

        results = response.points

        if not results:
            return {
                "question": question,
                "message": "No matching information was found."
            }

        best_match = results[0]
        payload = best_match.payload or {}

        other_matches = []

        for result in results[1:]:
            result_payload = result.payload or {}

            other_matches.append({
                "question": result_payload.get(
                    "question",
                    "Unknown question"
                ),
                "category": result_payload.get(
                    "category",
                    "Uncategorized"
                ),
                "similarity_score": result.score
            })

        return {
            "user_question": question,

            "best_match": {
                "stored_question": payload.get(
                    "question",
                    "Question not available"
                ),
                "category": payload.get(
                    "category",
                    "Uncategorized"
                ),
                "similarity_score": best_match.score,
                "answer": payload.get(
                    "answer",
                    "Answer not available"
                )
            },

            "other_matches": other_matches
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Qdrant error: {str(error)}"
        )