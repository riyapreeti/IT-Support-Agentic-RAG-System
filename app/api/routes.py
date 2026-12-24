from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, Header
from pydantic import BaseModel, Field
from app.core.config import get_settings
from app.rag.workflow import ask
from app.rag.vectorstore import add_documents 
from app.services.ingestion import load_file, chunk_documents, SUPPORTED
from app.services.audit import write_audit
# from app.guardrails.nemo_guard import check_user_input
from app.evaluation.llm_judge import judge_answer

router = APIRouter(prefix="/api")
settings = get_settings()

class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=3000)


@router.get("/health")
def health():
    return {"status": "ok", "service": settings.app_name}



@router.post("/chat")
def chat(payload: ChatRequest):

    try:

        # # ----------------------------------
        # # 1. INPUT GUARDRAIL
        # # ----------------------------------

        # guardrail = check_user_input(
        #     payload.question
        # )

        # if guardrail["blocked"]:

        #     trace = [
        #         "NeMo Guardrails → Prompt injection blocked"
        #     ]

        #     write_audit(
        #         payload.question,
        #         "guardrail_blocked",
        #         trace
        #     )

        #     return {
        #         "answer": (
        #             "Your request was blocked by the "
        #             "input security guardrail."
        #         ),
        #         "source_used": "guardrail_blocked",
        #         "trace": trace,
        #         "citations": [],
        #         "rewritten_query": payload.question,
        #         "quality_judgement": {
        #             "status": "skipped"
        #         }
        #     }

        # ----------------------------------
        # 2. EXECUTE AGENTIC RAG
        # ----------------------------------

        result = ask(payload.question)

        # ----------------------------------
        # 3. LLM AS A JUDGE
        # ----------------------------------

        judgement = judge_answer(
            question=payload.question,
            answer=result["answer"],
            agent_results=result.get("agent_results", [])
        )

        trace = result.get("trace", [])

        trace.append(
            f"LLM Judge → {judgement['status'].upper()}"
        )

        # ----------------------------------
        # 4. AUDIT
        # ----------------------------------

        write_audit(
            payload.question,
            result["source_used"],
            trace
        )

        return {
            "answer": result["answer"],
            "source_used": result["source_used"],
            "trace": trace,
            "citations": result.get("citations", []),
            "rewritten_query": result.get(
                "current_query",
                payload.question
            ),
            "quality_judgement": judgement
        }

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        ) from exc




@router.post("/ingest")
async def ingest(file: UploadFile = File(...), x_admin_key: str = Header(default="")):
    if x_admin_key != settings.admin_api_key:
        raise HTTPException(status_code=401, detail="Invalid admin key")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(status_code=400, detail=f"Supported: {', '.join(sorted(SUPPORTED))}")
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / Path(file.filename).name
    dest.write_bytes(await file.read())
    docs = load_file(dest)
    chunks = chunk_documents(docs)
    ids = add_documents(chunks)
    return {"message": "Document indexed", "file": dest.name, "chunks": len(chunks), "ids_created": len(ids)}