
import json
import logging
import shutil
import uuid

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from hybrid_retriever import HybridRetriever
from context_compressor import ContextCompressor
from agent_tools import CompanyKnowledgeTools
from agent import AgentToolCaller
from ingest import ingest_pdf
from document_loader import DocumentLoader


# ==================================================
# LOGGING
# ==================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger("AICompany.API")


# ==================================================
# APPLICATION STATE
# ==================================================

agent = None
retriever = None
compressor = None
company_tools = None

BASE_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = BASE_DIR / "data" / "uploads"

MAX_FILE_SIZE = 20 * 1024 * 1024


# ==================================================
# APPLICATION LIFECYCLE
# ==================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    global agent
    global retriever
    global compressor
    global company_tools

    logger.info("Initializing Company Knowledge API...")

    UPLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    try:

        retriever = HybridRetriever(
            source=None
        )

        compressor = ContextCompressor(
            cross_encoder_model=retriever.reranker.model
        )

        company_tools = CompanyKnowledgeTools(
            retriever=retriever,
            compressor=compressor
        )

        agent = AgentToolCaller(
            retriever=retriever,
            compressor=compressor,
            company_tools=company_tools
        )

        logger.info("Company Knowledge API is ready.")

        yield

    except Exception:

        logger.exception(
            "Failed to initialize Company Knowledge API."
        )

        raise

    finally:

        agent = None
        retriever = None
        compressor = None
        company_tools = None

        logger.info("Company Knowledge API stopped.")


# ==================================================
# FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title="Company Knowledge Assistant API",
    description=(
        "AI-powered document-based knowledge assistant "
        "with RAG, hallucination protection, session support "
        "and verified-answer streaming."
    ),
    version="3.1.0",
    lifespan=lifespan
)


# ==================================================
# CORS CONFIGURATION
# ==================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==================================================
# REQUEST MODELS
# ==================================================

class QuestionRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128
    )


# ==================================================
# HELPER: SESSION ID
# ==================================================

def get_session_id(request: QuestionRequest):

    session_id = (
        request.session_id.strip()
        if request.session_id
        else str(uuid.uuid4())
    )

    if not session_id:

        raise HTTPException(
            status_code=422,
            detail="Session ID cannot be empty."
        )

    return session_id


# ==================================================
# HELPER: SSE EVENT FORMAT
# ==================================================

def format_sse(event, data):

    return (
        f"event: {event}\n"
        f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    )


# ==================================================
# HELPER: SPLIT ANSWER INTO CHUNKS
# ==================================================

def split_into_chunks(text, chunk_size=80):

    for start in range(0, len(text), chunk_size):

        yield text[start:start + chunk_size]


# ==================================================
# HEALTH ENDPOINT
# ==================================================

@app.get("/health")
def health_check():

    if retriever is None or agent is None:

        return {
            "status": "starting",
            "agent_ready": False
        }

    return {
        "status": "healthy",
        "agent_ready": True,
        "total_chunks": (
            retriever.vector_store.get_collection_count()
        ),
        "indexed_chunks": len(retriever.documents)
    }


# ==================================================
# NORMAL ASK ENDPOINT
# ==================================================

@app.post("/ask")
def ask_question(request: QuestionRequest):

    if agent is None:

        raise HTTPException(
            status_code=503,
            detail="AI Agent is not initialized."
        )

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty."
        )

    session_id = get_session_id(request)

    try:

        logger.info(
            "Processing question | session_id=%s",
            session_id
        )

        result = agent.run_with_metadata(
            question=question,
            session_id=session_id
        )

        logger.info(
            "Question processed successfully | session_id=%s",
            session_id
        )

        return {
            "question": question,
            "answer": result["answer"],
            "session_id": session_id,
            "sources": result["sources"]
        }

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception:

        logger.exception(
            "Agent execution failed | session_id=%s",
            session_id
        )

        raise HTTPException(
            status_code=500,
            detail="The AI assistant encountered an internal error."
        )


# ==================================================
# STREAMING ASK ENDPOINT
# ==================================================

@app.post("/ask/stream")
def ask_question_stream(request: QuestionRequest):

    if agent is None:

        raise HTTPException(
            status_code=503,
            detail="AI Agent is not initialized."
        )

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty."
        )

    session_id = get_session_id(request)

    logger.info(
        "Starting streaming request | session_id=%s",
        session_id
    )

    def event_generator():

        try:

            # Send session metadata

            yield format_sse(
                "metadata",
                {
                    "session_id": session_id,
                    "question": question
                }
            )

            # Execute complete RAG pipeline
            # Answer is verified before streaming

            result = agent.run_with_metadata(
                question=question,
                session_id=session_id
            )

            answer = result["answer"]
            sources = result["sources"]

            # Stream verified answer in chunks

            for chunk in split_into_chunks(answer):

                yield format_sse(
                    "token",
                    {
                        "content": chunk
                    }
                )

            # Send source information

            yield format_sse(
                "sources",
                {
                    "sources": sources
                }
            )

            # Finish stream

            yield format_sse(
                "done",
                {
                    "session_id": session_id
                }
            )

            logger.info(
                "Streaming request completed | session_id=%s",
                session_id
            )

        except Exception:

            logger.exception(
                "Streaming request failed | session_id=%s",
                session_id
            )

            yield format_sse(
                "error",
                {
                    "message": (
                        "The AI assistant encountered an internal error."
                    )
                }
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


# ==================================================
# PDF UPLOAD ENDPOINT
# ==================================================

@app.post("/upload")
def upload_document(
    file: UploadFile = File(...)
):

    global retriever
    global compressor
    global company_tools
    global agent

    if retriever is None or agent is None:

        raise HTTPException(
            status_code=503,
            detail="AI system is not initialized."
        )

    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="Filename is required."
        )

    filename = Path(file.filename).name

    if Path(filename).suffix.lower() != ".pdf":

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    existing_sources = {
        metadata.get("source")
        for metadata in retriever.metadatas
    }

    if filename in existing_sources:

        raise HTTPException(
            status_code=409,
            detail="A document with this filename is already indexed."
        )

    UPLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_name = f"{uuid.uuid4().hex}_{filename}"

    file_path = UPLOAD_DIR / temp_name
    ingestion_path = UPLOAD_DIR / filename

    try:

        # Save file and validate size

        total_size = 0

        with file_path.open("wb") as buffer:

            while True:

                chunk = file.file.read(
                    1024 * 1024
                )

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:

                    raise HTTPException(
                        status_code=413,
                        detail="Maximum PDF size is 20 MB."
                    )

                buffer.write(chunk)

        if total_size == 0:

            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        # Validate PDF and extract text

        pages = DocumentLoader().load_pdf(
            file_path
        )

        if not pages:

            raise HTTPException(
                status_code=422,
                detail="No extractable text found in PDF."
            )

        if ingestion_path.exists():

            raise HTTPException(
                status_code=409,
                detail=(
                    "A file with this filename "
                    "already exists in upload storage."
                )
            )

        shutil.copy2(
            file_path,
            ingestion_path
        )

        previous_count = (
            retriever.vector_store.get_collection_count()
        )

        # Ingest PDF into ChromaDB

        try:

            ingest_pdf(
                str(ingestion_path)
            )

        except Exception:

            ingestion_path.unlink(
                missing_ok=True
            )

            raise

        new_count = (
            retriever.vector_store.get_collection_count()
        )

        added_chunks = new_count - previous_count

        if added_chunks <= 0:

            ingestion_path.unlink(
                missing_ok=True
            )

            raise HTTPException(
                status_code=422,
                detail="No chunks were added to the vector database."
            )

        # Refresh existing retriever

        retriever.refresh_index()

        # Rebuild tools using refreshed retriever

        compressor = ContextCompressor(
            cross_encoder_model=retriever.reranker.model
        )

        company_tools = CompanyKnowledgeTools(
            retriever=retriever,
            compressor=compressor
        )

        # Update existing agent references

        agent.retriever = retriever
        agent.compressor = compressor
        agent.company_tools = company_tools

        logger.info(
            "PDF indexed successfully | filename=%s | chunks=%s",
            filename,
            added_chunks
        )

        return {
            "status": "success",
            "filename": filename,
            "pages_extracted": len(pages),
            "chunks_added": added_chunks,
            "message": "PDF uploaded and indexed successfully."
        }

    except HTTPException:

        raise

    except Exception:

        logger.exception(
            "PDF ingestion failed | filename=%s",
            filename
        )

        raise HTTPException(
            status_code=500,
            detail="PDF ingestion failed due to an internal error."
        )

    finally:

        file.file.close()

        file_path.unlink(
            missing_ok=True
        )


# ==================================================
# LIST DOCUMENTS ENDPOINT
# ==================================================

@app.get("/documents")
def list_documents():

    if retriever is None:

        raise HTTPException(
            status_code=503,
            detail="Retriever is not initialized."
        )

    unique_documents = {}

    for metadata in retriever.metadatas:

        source = metadata.get(
            "source",
            "Unknown"
        )

        if source not in unique_documents:
            unique_documents[source] = set()

        page = metadata.get("page")

        if page is not None:
            unique_documents[source].add(page)

    documents = []

    for source, pages in unique_documents.items():

        documents.append({
            "filename": source,
            "pages_indexed": len(pages),
            "pages": sorted(pages)
        })

    return {
        "total_documents": len(documents),
        "documents": documents
    }
