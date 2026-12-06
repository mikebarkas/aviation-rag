"""HTTP API: POST /ask, with the same request and response shape as the plain version."""

from fastapi import FastAPI
from pydantic import BaseModel, Field

from langchain_app import rag

DISCLAIMER = "Study material only. Not for flight. Verify against current FAA publications."

app = FastAPI(title="aviation-rag (LangChain)")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)


class Citation(BaseModel):
    number: int
    document: str
    chapter: str  # always "": PyPDFLoader does not know chapters
    section: str  # always "": PyPDFLoader does not know headings
    pages: str
    distance: float
    cited: bool  # true when the answer refers to this source by number
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    disclaimer: str = DISCLAIMER


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest) -> AskResponse:
    text, sources, cited = rag.answer(request.question, request.top_k)
    return AskResponse(
        answer=text,
        citations=[
            Citation(
                number=s.number,
                document=s.document,
                chapter="",
                section="",
                pages=s.page,
                distance=s.distance,
                cited=s.number in cited,
                excerpt=s.content[:300],
            )
            for s in sources
        ],
    )
