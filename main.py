"""
main.py - FastAPI backend for the AI receipt auditing app.

Environment variables:
    FIREBASE_CREDENTIALS   Path to a service-account JSON file. If unset, Application
                           Default Credentials are used (GOOGLE_APPLICATION_CREDENTIALS,
                           Cloud Run, GCE, etc.).
    CORS_ORIGINS           Comma-separated list of allowed origins. Defaults to "*".
    MAX_UPLOAD_MB          Max upload size in megabytes. Defaults to 10.
    DAILY_UPLOAD_LIMIT     Max receipts that can be audited per day (shared by all
                           users of the site). Defaults to 20.
    QUOTA_TIMEZONE         Time zone whose midnight resets the daily limit
                           (IANA name). Defaults to America/Los_Angeles.

    GEMINI_MODELS          Comma-separated Gemini models, tried in order.
                           Defaults to "gemini-3.5-flash-lite,gemini-3.8-flash".
    ANTHROPIC_API_KEY      Optional. Enables Claude as a backup when Gemini is
                           unavailable. ANTHROPIC_MODEL picks the model
                           (default claude-haiku-5-5).
    AI_CONCURRENCY         Audits processed at the same time. Defaults to 2.

Run:
    uvicorn main:app --host 0.0.0.0 --port 8000
"""

import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import firebase_admin
from fastapi import FastAPI, File, HTTPException, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from firebase_admin import credentials, firestore
from google.cloud.firestore_v1 import transactional
from pydantic import BaseModel, ValidationError

from ai_engine import audit_receipt as run_ai_audit, get_api_keys

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("receipt-auditor")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"  # place index.html inside ./static/

FIRESTORE_COLLECTION = "audited_bills"

# Daily upload limit (shared by everyone using the site).
QUOTA_COLLECTION = "app_state"
QUOTA_DOC_ID = "daily_upload_quota"
_detected_keys = len(get_api_keys())
_default_limit = max(1, _detected_keys) * 20  # 20 per key/Google project
DAILY_UPLOAD_LIMIT = int(os.getenv("DAILY_UPLOAD_LIMIT", str(_default_limit)))
QUOTA_TIMEZONE = os.getenv("QUOTA_TIMEZONE", "America/Los_Angeles")

MAX_RETRIES = 6                 # background jobs can afford to be patient
INITIAL_BACKOFF_SECONDS = 5.0   # 5s, 10s, 20s, 40s, 60s, 60s
MAX_BACKOFF_SECONDS = 60.0

# Background audit queue
JOB_COLLECTION = "audit_jobs"
JOB_TIMEOUT_SECONDS = 420       # a single job gives up after 7 minutes
JOB_STALE_SECONDS = 600         # jobs older than this with no result are marked failed
AI_CONCURRENCY = max(1, int(os.getenv("AI_CONCURRENCY", "2")))

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp", "image/heic", "image/heif"}

_cors_env = os.getenv("CORS_ORIGINS", "*")
CORS_ORIGINS = [o.strip() for o in _cors_env.split(",") if o.strip()]


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
from ai_engine import BillAudit as AuditResult

class AuditResponse(AuditResult):
    id: str
    timestamp: str
    quota: Optional[dict] = None
    model_used: Optional[str] = None   # e.g. "gemini-3.5-flash-lite"
    provider: Optional[str] = None     # "gemini" or "claude" (backup)


# --------------------------------------------------------------------------- #
# Firebase / Firestore
# --------------------------------------------------------------------------- #
def init_firebase() -> None:
    """Initialise the Firebase Admin SDK exactly once."""
    if firebase_admin._apps:  # already initialised (e.g. on hot reload)
        return
    cred_path = os.getenv("FIREBASE_CREDENTIALS")
    if cred_path:
        firebase_admin.initialize_app(credentials.Certificate(cred_path))
    else:
        firebase_admin.initialize_app()  # Application Default Credentials
    logger.info("Firebase Admin SDK initialised.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_firebase()
    app.state.db = firestore.client()
    yield


# --------------------------------------------------------------------------- #
# App + middleware
# --------------------------------------------------------------------------- #
app = FastAPI(title="AI Receipt Auditor", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    # Credentials cannot be combined with a wildcard origin.
    allow_credentials=CORS_ORIGINS != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def is_rate_limit_error(exc: BaseException) -> bool:
    """Best-effort detection of an HTTP 429 / RESOURCE_EXHAUSTED error across
    google-genai, google-api-core and generic HTTP client exceptions."""
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if callable(value):  # grpc.RpcError exposes code() as a method
            try:
                value = value()
            except Exception:
                value = None
        if value == 429 or value == 503:
            return True
        if getattr(value, "name", "") in ("RESOURCE_EXHAUSTED", "UNAVAILABLE"):
            return True

    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) in (429, 503):
        return True

    text = str(exc).upper()
    return "429" in text or "RESOURCE_EXHAUSTED" in text or "RATE LIMIT" in text or "503" in text or "UNAVAILABLE" in text


async def call_gemini_with_backoff(image_bytes: bytes, mime_type: str, start_date: str, end_date: str):
    """Run the AI audit (Gemini, then the Claude backup), retrying with exponential
    backoff when the providers are rate limited or overloaded.

    `run_ai_audit` is synchronous, so it runs in a worker thread to avoid blocking
    the event loop.
    """
    delay = INITIAL_BACKOFF_SECONDS

    for attempt in range(MAX_RETRIES + 1):
        try:
            return await asyncio.to_thread(run_ai_audit, image_bytes=image_bytes, mime_type=mime_type, start_date=start_date, end_date=end_date)

        except Exception as exc:
            if not is_rate_limit_error(exc):
                logger.exception("Gemini call failed with a non-retryable error.")
                raise HTTPException(status_code=502, detail=f"The AI service failed: {str(exc)}")

            if attempt == MAX_RETRIES:
                logger.error("Gemini rate limit persisted after %d retries.", MAX_RETRIES)
                busy = "503" in str(exc) or "UNAVAILABLE" in str(exc).upper()
                raise HTTPException(
                    status_code=503 if busy else 429,
                    detail=(
                        "The AI model is very busy right now (Google-side). Please wait a minute and try again. "
                        if busy else
                        "Daily AI quota reached on all API keys. "
                    ) + f"Details: {str(exc)}",
                    headers={"Retry-After": str(int(delay))},
                )

            logger.warning(
                "Gemini 429 (attempt %d/%d). Retrying in %.0fs...", attempt + 1, MAX_RETRIES + 1, delay
            )
            await asyncio.sleep(delay)
            delay = min(delay * 2, MAX_BACKOFF_SECONDS)

    # Unreachable, but keeps type checkers happy.
    raise HTTPException(status_code=500, detail="Unexpected error.")


def parse_gemini_json(raw: str) -> AuditResult:
    """Parse and validate the JSON string returned by Gemini."""
    text = raw.strip()
    # Defensive: strip Markdown code fences if the model added them.
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()

    try:
        data: Any = json.loads(text)
        return AuditResult.model_validate(data)
    except (json.JSONDecodeError, ValidationError, TypeError) as exc:
        logger.error("Invalid JSON from Gemini: %s | raw=%r", exc, raw[:500])
        raise HTTPException(status_code=502, detail=f"The AI service returned an invalid response: {str(exc)[:300]}")


def save_audit(db: firestore.firestore.Client, result: AuditResult, start_date: str, end_date: str,
               model_used: Optional[str] = None, provider: Optional[str] = None) -> str:
    """Synchronous Firestore write (run via asyncio.to_thread)."""
    payload = result.model_dump()
    payload["model_used"] = model_used
    payload["provider"] = provider
    payload["start_date"] = start_date
    payload["end_date"] = end_date
    payload["timestamp"] = firestore.SERVER_TIMESTAMP

    _, doc_ref = db.collection(FIRESTORE_COLLECTION).add(payload)
    return doc_ref.id


# --------------------------------------------------------------------------- #
# Daily upload quota
# --------------------------------------------------------------------------- #
def quota_window() -> tuple[str, datetime]:
    """Return (today's key, UTC datetime of the next reset) in QUOTA_TIMEZONE."""
    tz = ZoneInfo(QUOTA_TIMEZONE)
    now = datetime.now(tz)
    next_reset = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return now.strftime("%Y-%m-%d"), next_reset.astimezone(timezone.utc)


def quota_payload(used: int, resets_at: datetime) -> dict:
    used = max(0, used)
    return {
        "limit": DAILY_UPLOAD_LIMIT,
        "used": min(used, DAILY_UPLOAD_LIMIT),
        "remaining": max(0, DAILY_UPLOAD_LIMIT - used),
        "resets_at": resets_at.isoformat(),
    }


def _used_today(snapshot, day_key: str) -> int:
    if not snapshot.exists:
        return 0
    data = snapshot.to_dict() or {}
    return int(data.get("count", 0)) if data.get("day") == day_key else 0


def read_quota(db: firestore.firestore.Client) -> dict:
    """Synchronous read of the current quota (run via asyncio.to_thread)."""
    day_key, resets_at = quota_window()
    snap = db.collection(QUOTA_COLLECTION).document(QUOTA_DOC_ID).get()
    return quota_payload(_used_today(snap, day_key), resets_at)


def adjust_quota(db: firestore.firestore.Client, delta: int) -> tuple[bool, dict]:
    """Atomically add `delta` to today's usage (run via asyncio.to_thread).

    delta=+1 reserves a slot and returns (False, quota) if the limit is already
    reached. delta=-1 refunds a slot (used when an audit fails).
    """
    day_key, resets_at = quota_window()
    ref = db.collection(QUOTA_COLLECTION).document(QUOTA_DOC_ID)

    @transactional
    def _txn(transaction) -> tuple[int, bool]:
        used = _used_today(ref.get(transaction=transaction), day_key)
        if delta > 0 and used >= DAILY_UPLOAD_LIMIT:
            return used, False
        new_used = max(0, used + delta)
        transaction.set(ref, {"day": day_key, "count": new_used})
        return new_used, True

    used, ok = _txn(db.transaction())
    return ok, quota_payload(used, resets_at)


async def refund_quota() -> None:
    try:
        await asyncio.to_thread(adjust_quota, app.state.db, -1)
    except Exception:
        logger.exception("Failed to refund upload quota.")


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/health", include_in_schema=False)
async def health() -> dict:
    return {"status": "ok"}


@app.get("/api/quota")
async def get_quota() -> dict:
    """How many uploads are left today and when the limit resets."""
    return await asyncio.to_thread(read_quota, app.state.db)


# --------------------------------------------------------------------------- #
# Background audit jobs
# --------------------------------------------------------------------------- #
_background_tasks: set = set()          # keeps references so tasks are not garbage collected
_ai_semaphore: Optional[asyncio.Semaphore] = None


def _job_ref(job_id: str):
    return app.state.db.collection(JOB_COLLECTION).document(job_id)


async def update_job(job_id: str, **fields: Any) -> None:
    fields["updated_at"] = time.time()
    await asyncio.to_thread(lambda: _job_ref(job_id).set(fields, merge=True))


def fail_if_unfinished(db: firestore.firestore.Client, job_id: str, message: str) -> bool:
    """Atomically mark a queued/processing job as failed. True if it was changed."""
    ref = db.collection(JOB_COLLECTION).document(job_id)

    @transactional
    def _txn(transaction) -> bool:
        snap = ref.get(transaction=transaction)
        if not snap.exists or (snap.to_dict() or {}).get("status") not in ("queued", "processing"):
            return False
        transaction.set(ref, {"status": "failed", "error": message, "updated_at": time.time()}, merge=True)
        return True

    return _txn(db.transaction())


async def run_audit_job(job_id: str, image_bytes: bytes, mime_type: str, start_date: str, end_date: str) -> None:
    """Background worker: audit, save, record the outcome. Refunds the quota slot on failure."""
    global _ai_semaphore
    if _ai_semaphore is None:
        _ai_semaphore = asyncio.Semaphore(AI_CONCURRENCY)
    try:
        async with _ai_semaphore:
            await update_job(job_id, status="processing")
            output = await asyncio.wait_for(
                call_gemini_with_backoff(image_bytes, mime_type, start_date, end_date),
                timeout=JOB_TIMEOUT_SECONDS,
            )
            result = parse_gemini_json(output.text)
            doc_id = await asyncio.to_thread(
                save_audit, app.state.db, result, start_date, end_date, output.model, output.provider
            )

        response = AuditResponse(
            id=doc_id, timestamp=datetime.now(timezone.utc).isoformat(),
            model_used=output.model, provider=output.provider, **result.model_dump()
        )
        await update_job(job_id, status="done", result=response.model_dump(exclude={"quota"}))
    except asyncio.TimeoutError:
        await refund_quota()
        await update_job(job_id, status="failed", error="The AI took too long to respond. Please try again in a few minutes.")
    except Exception as exc:
        logger.exception("Audit job %s failed.", job_id)
        await refund_quota()
        detail = exc.detail if isinstance(exc, HTTPException) else f"The AI service failed: {exc}"
        try:
            await update_job(job_id, status="failed", error=str(detail))
        except Exception:
            logger.exception("Could not record failure for job %s.", job_id)


@app.post("/api/audit", status_code=202)
async def audit_receipt(
    file: UploadFile = File(...),
    start_date: str = Form(...),
    end_date: str = Form(...)
) -> dict:
    """Validate the upload, reserve a quota slot and queue the audit. Poll
    GET /api/audit/{job_id} for the result."""
    # 1. Validate the upload
    mime_type: Optional[str] = file.content_type
    if mime_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{mime_type}'. Allowed: {', '.join(sorted(ALLOWED_MIME_TYPES))}.",
        )

    # Read at most MAX_UPLOAD_BYTES + 1 to detect oversize files without loading everything.
    image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()

    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    # 2. Reserve one slot from the daily limit (atomic)
    reserved, quota = await asyncio.to_thread(adjust_quota, app.state.db, 1)
    if not reserved:
        retry_after = max(1, int((datetime.fromisoformat(quota["resets_at"]) - datetime.now(timezone.utc)).total_seconds()))
        raise HTTPException(
            status_code=429,
            detail=f"Daily upload limit reached ({quota['limit']}/{quota['limit']}). It resets at the time shown above.",
            headers={"Retry-After": str(retry_after)},
        )

    # 3. Create the job record and start the background worker
    job_id = uuid.uuid4().hex
    try:
        now = time.time()
        await asyncio.to_thread(
            lambda: _job_ref(job_id).set({"status": "queued", "created_at": now, "updated_at": now})
        )
    except Exception:
        logger.exception("Could not create audit job.")
        await refund_quota()
        raise HTTPException(status_code=500, detail="Could not queue the audit. Please try again.")

    task = asyncio.create_task(run_audit_job(job_id, image_bytes, mime_type, start_date, end_date))
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)

    return {"job_id": job_id, "status": "queued", "quota": quota}


@app.get("/api/audit/{job_id}")
async def get_audit_job(job_id: str) -> dict:
    """Status of a queued audit: queued | processing | done (with result) | failed (with error)."""
    snap = await asyncio.to_thread(lambda: _job_ref(job_id).get())
    if not snap.exists:
        raise HTTPException(status_code=404, detail="Audit job not found (the server may have restarted). Please upload again.")

    job = snap.to_dict() or {}
    status = job.get("status", "queued")

    # A job that never finished (e.g. the server restarted mid-audit) must not hang forever.
    if status in ("queued", "processing") and time.time() - float(job.get("created_at", 0)) > JOB_STALE_SECONDS:
        message = "The audit was interrupted. Please upload the receipt again."
        if await asyncio.to_thread(fail_if_unfinished, app.state.db, job_id, message):
            await refund_quota()
        return {"status": "failed", "error": message}

    if status == "done":
        quota = await asyncio.to_thread(read_quota, app.state.db)
        return {"status": "done", "result": {**(job.get("result") or {}), "quota": quota}}
    if status == "failed":
        return {"status": "failed", "error": job.get("error", "The audit failed.")}
    return {"status": status}


# --------------------------------------------------------------------------- #
# Static frontend (mounted LAST so it doesn't shadow /api routes)
# --------------------------------------------------------------------------- #
if STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
else:
    logger.warning("Static directory %s not found; frontend will not be served.", STATIC_DIR)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=False)
