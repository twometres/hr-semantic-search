from contextlib import asynccontextmanager
import os
import re
import uuid
from fastapi import FastAPI
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    HnswConfigDiff,
    MatchValue,
    PointStruct,
    VectorParams,
)
from sentence_transformers import SentenceTransformer

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = "resumes_chunks"

embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


@asynccontextmanager
async def lifespan(app: FastAPI):
  collections = [c.name for c in qdrant.get_collections().collections]
  if COLLECTION_NAME not in collections:
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        hnsw_config=HnswConfigDiff(m=16, ef_construct=100),
    )
  yield


app = FastAPI(
    title="Semantic Search Service (Qdrant + Embeddings)", lifespan=lifespan
)


# Разбиение документа на чанки с перекрытием (Sliding Window Chunking)
def chunk_text(
    text: str, max_sentences: int = 2, overlap: int = 1
) -> list[str]:
  sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
  if len(sentences) <= max_sentences:
    return [text.strip()]
  chunks = []
  step = max(1, max_sentences - overlap)
  for i in range(0, len(sentences), step):
    chunk = " ".join(sentences[i : i + max_sentences])
    chunks.append(chunk)
    if i + max_sentences >= len(sentences):
      break
  return chunks


class IndexRequest(BaseModel):
  resume_id: int
  candidate_name: str
  department: str
  text: str


class SearchRequest(BaseModel):
  query: str
  top_k: int = 5
  department: str | None = None


@app.post("/index")
def index_document(req: IndexRequest):
  chunks = chunk_text(req.text)
  vectors = embedder.encode(chunks).tolist()

  points = [
      PointStruct(
          id=str(uuid.uuid4()),
          vector=vec,
          payload={
              "resume_id": req.resume_id,
              "candidate_name": req.candidate_name,
              "department": req.department,
              "chunk_index": idx,
              "chunk_text": chunk,
          },
      )
      for idx, (chunk, vec) in enumerate(zip(chunks, vectors))
  ]
  qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
  return {"indexed_chunks": len(points), "chunks": chunks}


@app.post("/search")
def semantic_search(req: SearchRequest):
  query_vector = embedder.encode([req.query])[0].tolist()

  search_filter = None
  if req.department:
    search_filter = Filter(
        must=[
            FieldCondition(
                key="department", match=MatchValue(value=req.department)
            )
        ]
    )

  hits = qdrant.query_points(
      collection_name=COLLECTION_NAME,
      query=query_vector,
      query_filter=search_filter,
      limit=req.top_k,
  ).points

  return [
      {
          "resume_id": h.payload["resume_id"],
          "candidate_name": h.payload["candidate_name"],
          "department": h.payload["department"],
          "chunk_index": h.payload["chunk_index"],
          "matched_fragment": h.payload["chunk_text"],
          "similarity_score": round(h.score, 4),
      }
      for h in hits
  ]