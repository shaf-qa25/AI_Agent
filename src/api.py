
import json
import logging
import os
import secrets
import shutil
import threading
import uuid

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
    Header
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from groq import APIConnectionError, APITimeoutError, RateLimitError
from pydantic import BaseModel, Field

from hybrid_retriever import HybridRetriever
from context_compressor import ContextCompressor
from agent_tools import CompanyKnowledgeTools
from agent import AgentToolCaller
from ingest import ingest_pdf
from document_loader import DocumentLoader
from chat_store import ChatStore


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
chat_store = None
_upload_lock = threading.Lock()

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
    global chat_store

    load_dotenv()

    logger.info("Initializing Company Knowledge API...")

    UPLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    try:

        retriever = HybridRetriever(
            source=None
        )

        chat_store = ChatStore(
            vector_store=retriever.vector_store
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

        if retriever is not None and retriever.vector_store is not None:
            retriever.vector_store.close()

        agent = None
        retriever = None
        compressor = None
        company_tools = None
        chat_store = None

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
    version="3.2.0",
    lifespan=lifespan
)


# ==================================================
# CORS CONFIGURATION
# ==================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://ai-agent-neon-kappa.vercel.app"
    ],
    allow_origin_regex=(
        r"^https://ai-agent-[a-z0-9-]+-shafqa-fatmas-projects\.vercel\.app$"
    ),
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

    client_request_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128
    )


class CreateConversationRequest(BaseModel):

    title: str | None = Field(
        default="New chat",
        max_length=200
    )

    id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128
    )


class SaveMessageRequest(BaseModel):

    role: Literal["user", "assistant"]

    content: str = Field(
        min_length=1,
        max_length=20000
    )

    sources: list[dict] = Field(
        default_factory=list
    )

    status: Literal["complete", "error"] = "complete"

    client_request_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128
    )


def _hydrate_session_history(session_id: str):
    if chat_store is None or agent is None:
        return
    if session_id in agent.conversation_histories:
        return
    try:
        prior = chat_store.get_agent_history(session_id, limit=10)
        if prior:
            agent.conversation_histories[session_id] = prior
    except Exception:
        logger.warning(
            "Failed to hydrate conversation history | session_id=%s",
            session_id
        )


def _persist_turn_start(
    session_id: str,
    question: str,
    client_request_id: str | None = None
):
    if chat_store is None:
        return
    # Hydrate BEFORE saving the current user message so the current
    # question is not duplicated in agent conversation history.
    _hydrate_session_history(session_id)
    try:
        chat_store.ensure_conversation(
            conversation_id=session_id,
            initial_title=question
        )
        chat_store.save_message(
            conversation_id=session_id,
            role="user",
            content=question,
            status="complete",
            client_request_id=client_request_id,
            auto_create=True
        )
    except Exception:
        logger.warning(
            "Failed to persist user message | session_id=%s",
            session_id,
            exc_info=True
        )


def _persist_assistant_message(
    session_id: str,
    answer: str,
    sources: list[dict],
    client_request_id: str | None = None
):
    if chat_store is None or not answer or not answer.strip():
        return
    try:
        saved = chat_store.save_message(
            conversation_id=session_id,
            role="assistant",
            content=answer,
            sources=sources,
            status="complete",
            client_request_id=client_request_id,
            auto_create=False
        )
        if saved is None:
            logger.info(
                "Skipped saving assistant message (conversation deleted) | session_id=%s",
                session_id
            )
    except Exception:
        logger.warning(
            "Failed to persist assistant message | session_id=%s",
            session_id,
            exc_info=True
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

    try:
        total_chunks = retriever.vector_store.get_collection_count()
        db_ok = True
    except Exception:
        logger.exception("Health check database query failed.")
        total_chunks = None
        db_ok = False

    return {
        "status": "healthy" if db_ok else "degraded",
        "agent_ready": True,
        "db_ok": db_ok,
        "total_chunks": total_chunks,
        "indexed_chunks": len(retriever.documents),
        "lightweight_mode": retriever.lightweight,
        "embedding_model": retriever.embedding_generator.model_id
    }


def _format_rate_limit_message(error: RateLimitError) -> str:
    raw = str(error).lower()
    if (
        "per day" in raw
        or "rpd" in raw
        or "tpd" in raw
        or "daily" in raw
    ):
        return (
            "The AI service has temporarily reached its usage limit. "
            "Please try again later."
        )
    return (
        "The AI service is temporarily rate-limited. "
        "Please retry in a few seconds."
    )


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
    client_request_id = request.client_request_id

    try:

        logger.info(
            "Processing question | session_id=%s",
            session_id
        )

        _persist_turn_start(
            session_id=session_id,
            question=question,
            client_request_id=client_request_id
        )

        result = agent.run_with_metadata(
            question=question,
            session_id=session_id
        )

        _persist_assistant_message(
            session_id=session_id,
            answer=result["answer"],
            sources=result["sources"],
            client_request_id=client_request_id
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

    except RateLimitError as error:

        logger.warning(
            "Groq rate limit reached | session_id=%s",
            session_id
        )

        raise HTTPException(
            status_code=429,
            detail=_format_rate_limit_message(error)
        )

    except APITimeoutError:

        logger.warning(
            "Groq request timed out | session_id=%s",
            session_id
        )

        raise HTTPException(
            status_code=504,
            detail="The AI service timed out. Please try again."
        )

    except APIConnectionError:

        logger.warning(
            "Groq connection failed | session_id=%s",
            session_id
        )

        raise HTTPException(
            status_code=503,
            detail="Could not reach the AI service. Please try again shortly."
        )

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
    client_request_id = request.client_request_id

    logger.info(
        "Starting streaming request | session_id=%s",
        session_id
    )

    _persist_turn_start(
        session_id=session_id,
        question=question,
        client_request_id=client_request_id
    )

    def event_generator():

        try:

            yield format_sse(
                "metadata",
                {
                    "session_id": session_id,
                    "question": question
                }
            )

            result = agent.run_with_metadata(
                question=question,
                session_id=session_id
            )

            answer = result["answer"]
            sources = result["sources"]

            # Persist the complete verified answer BEFORE streaming tokens
            # so an interrupted client connection never leaves a partial row.
            _persist_assistant_message(
                session_id=session_id,
                answer=answer,
                sources=sources,
                client_request_id=client_request_id
            )

            for chunk in split_into_chunks(answer):

                yield format_sse(
                    "token",
                    {
                        "content": chunk
                    }
                )

            yield format_sse(
                "sources",
                {
                    "sources": sources
                }
            )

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

        except RateLimitError as error:

            logger.warning(
                "Streaming Groq rate limit reached | session_id=%s",
                session_id
            )

            yield format_sse(
                "error",
                {
                    "message": _format_rate_limit_message(error)
                }
            )

        except APITimeoutError:

            logger.warning(
                "Streaming Groq request timed out | session_id=%s",
                session_id
            )

            yield format_sse(
                "error",
                {
                    "message": (
                        "The AI service timed out. Please try again."
                    )
                }
            )

        except APIConnectionError:

            logger.warning(
                "Streaming Groq connection failed | session_id=%s",
                session_id
            )

            yield format_sse(
                "error",
                {
                    "message": (
                        "Could not reach the AI service. "
                        "Please try again shortly."
                    )
                }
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

    with _upload_lock:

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

            try:

                ingest_pdf(
                    str(ingestion_path),
                    embedding_generator=retriever.embedding_generator,
                    vector_store=retriever.vector_store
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

            retriever.refresh_index()

            compressor = ContextCompressor(
                cross_encoder_model=retriever.reranker.model
            )

            company_tools = CompanyKnowledgeTools(
                retriever=retriever,
                compressor=compressor
            )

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

            ingestion_path.unlink(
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


# ==================================================
# PERSISTENT CONVERSATION ENDPOINTS
# ==================================================

@app.post("/conversations")
def create_conversation(request: CreateConversationRequest | None = None):

    if chat_store is None:

        raise HTTPException(
            status_code=503,
            detail="Conversation store is not initialized."
        )

    title = request.title if request else "New chat"
    conversation_id = request.id if request else None

    try:

        conversation = chat_store.create_conversation(
            title=title or "New chat",
            conversation_id=conversation_id
        )

        return conversation

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception:

        logger.exception("Failed to create conversation.")

        raise HTTPException(
            status_code=500,
            detail="Failed to create conversation."
        )


@app.get("/conversations")
def list_conversations():

    if chat_store is None:

        raise HTTPException(
            status_code=503,
            detail="Conversation store is not initialized."
        )

    try:

        conversations = chat_store.list_conversations()

        return {
            "total_conversations": len(conversations),
            "conversations": conversations
        }

    except Exception:

        logger.exception("Failed to list conversations.")

        raise HTTPException(
            status_code=500,
            detail="Failed to load conversations."
        )


@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str):

    if chat_store is None:

        raise HTTPException(
            status_code=503,
            detail="Conversation store is not initialized."
        )

    try:

        conversation = chat_store.get_conversation(conversation_id)

        if conversation is None:

            raise HTTPException(
                status_code=404,
                detail="Conversation not found."
            )

        messages = chat_store.get_messages(conversation_id) or []

        return {
            **conversation,
            "messages": messages
        }

    except HTTPException:

        raise

    except Exception:

        logger.exception(
            "Failed to load conversation | conversation_id=%s",
            conversation_id
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to load conversation."
        )


@app.get("/conversations/{conversation_id}/messages")
def get_conversation_messages(conversation_id: str):

    if chat_store is None:

        raise HTTPException(
            status_code=503,
            detail="Conversation store is not initialized."
        )

    try:

        messages = chat_store.get_messages(conversation_id)

        if messages is None:

            raise HTTPException(
                status_code=404,
                detail="Conversation not found."
            )

        return {
            "conversation_id": conversation_id,
            "total_messages": len(messages),
            "messages": messages
        }

    except HTTPException:

        raise

    except Exception:

        logger.exception(
            "Failed to load messages | conversation_id=%s",
            conversation_id
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to load conversation messages."
        )


@app.post("/conversations/{conversation_id}/messages")
def save_conversation_message(
    conversation_id: str,
    request: SaveMessageRequest
):

    if chat_store is None:

        raise HTTPException(
            status_code=503,
            detail="Conversation store is not initialized."
        )

    try:

        message = chat_store.save_message(
            conversation_id=conversation_id,
            role=request.role,
            content=request.content,
            sources=request.sources,
            status=request.status,
            client_request_id=request.client_request_id,
            auto_create=False
        )

        if message is None:

            raise HTTPException(
                status_code=404,
                detail="Conversation not found."
            )

        return message

    except HTTPException:

        raise

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception:

        logger.exception(
            "Failed to save message | conversation_id=%s",
            conversation_id
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to save message."
        )


@app.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: str):

    if chat_store is None:

        raise HTTPException(
            status_code=503,
            detail="Conversation store is not initialized."
        )

    try:

        deleted = chat_store.delete_conversation(conversation_id)

        if not deleted:

            raise HTTPException(
                status_code=404,
                detail="Conversation not found."
            )

        if agent is not None:
            agent.conversation_histories.pop(conversation_id, None)
            agent.last_sources_by_session.pop(conversation_id, None)

        return {
            "status": "deleted",
            "id": conversation_id
        }

    except HTTPException:

        raise

    except Exception:

        logger.exception(
            "Failed to delete conversation | conversation_id=%s",
            conversation_id
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to delete conversation."
        )


# ==================================================
# TEMPORARY RETRIEVAL DEBUG ENDPOINT
# ==================================================

@app.get("/debug/search")
def debug_search(
    q: str,
    x_debug_token: str | None = Header(
        default=None,
        alias="X-Debug-Token"
    )
):

    expected_token = os.getenv("DEBUG_TOKEN")

    if not expected_token:

        raise HTTPException(
            status_code=404,
            detail="Debug endpoint is disabled."
        )

    if (
        not x_debug_token
        or not secrets.compare_digest(
            x_debug_token,
            expected_token
        )
    ):

        raise HTTPException(
            status_code=403,
            detail="Invalid debug token."
        )

    if retriever is None:

        raise HTTPException(
            status_code=503,
            detail="Retriever is not initialized."
        )

    try:

        source_filter = retriever._infer_source_filter(q)

        results = retriever.search(
            query=q,
            top_k=10,
            candidate_k=18,
            diagnostics=True
        )

        return {
            "query": q,
            "source_filter": (
                source_filter
                if source_filter
                else "All documents"
            ),
            "total_results": len(results),
            "results": [
                {
                    "id": result.get("id"),
                    "source": result.get(
                        "metadata", {}
                    ).get("source"),
                    "page": result.get(
                        "metadata", {}
                    ).get("page"),
                    "rerank_score": result.get(
                        "rerank_score"
                    ),
                    "distance": result.get("distance"),
                    "document": result.get("document")
                }
                for result in results
            ]
        }

    except Exception:

        logger.exception(
            "Debug retrieval failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Debug retrieval failed."
        )
