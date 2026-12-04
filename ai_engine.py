import base64
import io
import os
import re
import logging
from google import genai
from google.genai.types import GenerateContentConfig, Part
from pydantic import BaseModel, BeforeValidator
from typing import Annotated, NamedTuple, Optional

logger = logging.getLogger("receipt-auditor")


def get_api_keys() -> list:
    """All configured Gemini keys: GEMINI_API_KEY_1..10 plus plain GEMINI_API_KEY."""
    names = [f"GEMINI_API_KEY_{i}" for i in range(1, 11)] + ["GEMINI_API_KEY"]
    keys = []
    for name in names:
        value = (os.environ.get(name) or "").strip()
        if value and value not in keys:
            keys.append(value)
    return keys


def get_models() -> list:
    """Models to try in order (cheapest/lightest first). Override with
    GEMINI_MODELS="model-a,model-b"."""
    raw = os.environ.get("GEMINI_MODELS", "gemini-3.5-flash-lite,gemini-3.8-flash")
    return [m.strip() for m in raw.split(",") if m.strip()]


class AuditOutput(NamedTuple):
    """Raw AI answer plus which provider/model produced it."""
    text: str
    provider: str   # "gemini" or "claude"
    model: str      # e.g. "gemini-3.5-flash-lite"


class ProviderBusyError(Exception):
    """Every configured AI model/key was rate limited, overloaded or unavailable."""


# ---------------------------------------------------------------------------
# Pydantic schema – must exactly mirror the JSON schema in the prompt
# ---------------------------------------------------------------------------
# AI models sometimes bend the requested format (an object where text was asked
# for, a number instead of a string, "1,200 Tk" instead of 1200). These helpers
# repair such slips instead of rejecting an otherwise good audit.

def _to_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return "; ".join(f"{k}: {_to_text(x)}" for k, x in v.items() if x not in (None, ""))
    if isinstance(v, (list, tuple)):
        return ", ".join(_to_text(x) for x in v)
    return str(v)


def _to_text_list(v) -> list:
    if v is None or v == "":
        return []
    if not isinstance(v, (list, tuple)):
        v = [v]
    return [_to_text(x) for x in v]


def _to_number(v) -> float:
    if v is None or isinstance(v, bool):
        return 0.0
    if isinstance(v, (int, float)):
        return float(v)
    cleaned = re.sub(r"[^0-9.\-]", "", str(v))
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


Text = Annotated[str, BeforeValidator(_to_text)]
TextList = Annotated[list[str], BeforeValidator(_to_text_list)]
Number = Annotated[float, BeforeValidator(_to_number)]


class StoreHeader(BaseModel):
    name: Text = ""
    phone: Text = ""
    location: Text = ""


class ItemRow(BaseModel):
    row: Optional[int] = None
    description: Text = ""
    qty_raw: Text = ""
    rate_raw: Text = ""
    line_total_raw: Text = ""
    line_total: Number = 0.0


class Scratchpad(BaseModel):
    store_header: Optional[StoreHeader] = None
    date_raw: Text = ""
    date_parsed: Text = ""
    client_name_line: Text = ""
    client_address_line: Text = ""
    items: Optional[list[ItemRow]] = []
    empty_or_struck_rows: Text = ""
    grand_total_raw: Text = ""
    grand_total: Number = 0.0
    other_charges: Text = ""
    designated_signature_areas: Text = ""
    signatures_found: TextList = []
    anomalies_observed: Text = ""


class RuleResult(BaseModel):
    passed: bool
    reason: Text = ""


class Rules(BaseModel):
    no_overwriting_or_tampering: RuleResult
    date_within_range: RuleResult
    signatures_present: RuleResult
    item_box_present: RuleResult
    store_details_present: RuleResult
    client_details_correct: RuleResult
    math_accuracy: RuleResult


class Issue(BaseModel):
    rule: Text = ""
    problem: Text = ""
    how_to_fix: Text = ""


class BillAudit(BaseModel):
    scratchpad: Optional[Scratchpad] = None
    math_check: Text = ""
    rules: Rules
    overall_passed: bool
    issues: Optional[list[Issue]] = []
    summary_explanation: Text = ""
    blank_client_fields: Optional[bool] = False
    confidence: Text = "medium"
    flags_for_human_review: TextList = []


# ---------------------------------------------------------------------------
# Main audit function
# ---------------------------------------------------------------------------

def build_prompt(start_date: str, end_date: str) -> str:
    """The audit prompt shared by every AI provider."""
    return f"""
You are a strict, skeptical financial auditor for a university in Bangladesh. You examine photos of local vendor receipts ("cash memos"), often handwritten, partly in Bengali, stamped, creased, or photographed at an angle with clutter around the paper. Audit each receipt against 7 rules and return a strict JSON verdict.

AUDIT WINDOW
- Valid start date: {start_date}
- Valid end date: {end_date}

CORE PRINCIPLES
1. Transcribe first, judge second. Do not decide any rule before the transcription is complete.
2. FAIL-CLOSED: a rule PASSES only if you can point to positive, visible evidence for it and quote what you saw. If a required item is blank, missing, or you cannot actually see it, the rule FAILS. Never assume, infer, or "give the benefit of the doubt" for missing information.
3. Never invent text. Write "BLANK" for empty fields and "UNREADABLE" for illegible ones. Do not fill a blank field with what it "should" say.
4. Be tolerant of messy handwriting only when something IS written. Tolerance applies to spelling, not to missing content.
5. Judge only the receipt paper itself. Ignore notebooks, tables, other papers, and handwriting outside the receipt borders.
6. Every problem you find must be explained in plain language in the "issues" list.

LOCAL CONVENTIONS
- Amounts use "/=" or "/-" (for example "20 /="). Strip it, remove commas, read as float (20.0).
- Dates are DD/MM/YY ("08/10/26" = 8 October 2026), never MM/DD/YY. Two-digit years are 20YY.
- Bengali numerals (০১২৩৪৫৬৭৮৯) must be converted to 0-9 before any math or date parsing. State the conversion in your scratchpad.
- Printed labels may be Bengali: নং (No.), তারিখ (Date), নাম (Name), ঠিকানা (Address), মালের বিবরণ (Description), কেজি/বস্তা (Qty), দর (Rate), টাকা (Amount). Treat them like the English equivalents.
- Item descriptions in handwritten Bengali are valid.
- Some receipts have no Rate column (only Description, Qty, Amount). Then skip the Qty x Rate check and verify only that line amounts sum to the Grand Total.
- Long vertical, curved, diagonal, or "Z" lines through EMPTY rows of the item table are standard anti-fraud strokes, NOT tampering. Horizontal ruling or underline strokes beneath amounts are also NOT tampering.
- Background stamps or watermarks ("B-kash", "Paid", shop logo or seal, "ধন্যবাদ") are NOT tampering and are NOT signatures.

STEP 1: SCRATCHPAD TRANSCRIPTION (mandatory, before any True/False judgment)
Record in the "scratchpad" field:

A. Store header: store name, phone number(s), location/address. Use "NOT FOUND" for missing items.
B. Date: raw text as written, then the Western-digit conversion, then parsed DD Month YYYY. "BLANK" or "UNREADABLE" if so.
C. Client block: the literal text written on the Name (নাম) line and on the Address (ঠিকানা) line. If the line has no handwriting, write exactly "BLANK". Do not guess.
D. Item table: for EVERY row with writing, give row number, description, Qty, Rate (if a Rate column exists), Line Total (raw text and float). List empty or struck rows separately.
E. Grand Total: raw text and float. Note any discount, advance, due, or delivery lines.
F. Signature inventory: first identify the DESIGNATED signature areas printed on the receipt (for example "Customer's Signature", "Received By", "Authorized Signature", "Seller/Proprietor", or an empty signature box or line). If none are printed, say "NO DESIGNATED SIGNATURE AREA". Then list each actual handwritten signature or name found ON those areas, with its location. If an area exists but is empty, say "EMPTY".
G. Anomalies: any digits written over other digits, correction fluid, erased or rewritten figures, or visibly different ink within one number. State whether lines in empty rows are simple anti-fraud strokes.

STEP 2: RULE EVALUATION (use ONLY your scratchpad)

RULE 1: no_overwriting_or_tampering
- PASS unless you can cite a specific altered field showing overwriting, whiteout, erasure, or inconsistent ink.
- Anti-fraud strokes in empty rows, underlines, and background stamps are NOT tampering.
- FAIL only with a specific cited altered field.

RULE 2: date_within_range
- Parse as DD/MM/YY (20YY). PASS only if it is a clearly readable date between {start_date} and {end_date} inclusive.
- FAIL if the date is blank, unreadable, or outside the range. Show the parsed date in the reason.

RULE 3: signatures_present
- Requires AT LEAST 2 distinct signatures on DESIGNATED signature lines or boxes (for example one from the vendor/seller and one from the receiver/buyer).
- Accepted as a signature: a handwritten name in English or Bangla (for example "Fahim"), initials, or a scribble placed on a designated signature line or box.
- NOT a signature: item or amount handwriting, circles, ticks, check marks or lines inside the item table, printed text such as "ফি আমানিল্লাহ" or "ধন্যবাদ", the printed shop name, logos, seals, or watermarks.
- Two marks count as two signatures only if they are visibly separate and in separate places. Do not split one signature into two.
- If the receipt has only one signature box, you must still find a SECOND separate signature elsewhere on the receipt (for example a vendor signature near the total or footer). If you cannot see two, FAIL.
- In the reason, state how many you counted and where each is. If zero or one, say which signature is missing.

RULE 4: item_box_present
- PASS if there is a distinct grid or table for items (printed or hand-ruled). Bengali handwriting is valid.
- FAIL only if no item table exists.

RULE 5: store_details_present
- PASS only if store name, phone number, AND location/address are all visible at the top (printed, letterhead, or stamp).
- FAIL if any is missing and name which one.

RULE 6: client_details_correct
- Look at BOTH the নাম/Name line and the ঠিকানা/Address line, as transcribed in scratchpad C.
- PASS only if at least one of those lines contains actual handwriting that refers to BRAC University. Use fuzzy matching for messy cursive and forgive spelling artifacts ("Brac Univercity", "BRAC Univ.", "BracU", "Bract University", Bengali ব্র্যাক ইউনিভার্সিটি). ALWAYS ACCEPT "BUCC", "BRACU", and "BRAC University" in any casing.
- If BOTH lines are "BLANK", FAIL. State: "Client name and address are blank." Never infer the client from context, the store, the notebook, or anything outside those two lines.
- FAIL if the text is clearly a different person or organization.
- In the reason, quote the exact transcribed text from each line.

RULE 7: math_accuracy
- Using floats from the scratchpad:
  a) If a Rate column exists: check Qty x Rate = Line Total for each row (tolerance 0.01).
  b) Check that the sum of all Line Totals = Grand Total (tolerance 0.01), applying any written discount, advance, or delivery charge.
- Show every calculation in "math_check", for example "620 + 600 + 60 + 90 = 1370.0 vs Grand Total 920.0: MISMATCH".
- If any figure is unreadable, FAIL or flag it. Do not silently guess.
- FAIL if any row or the total does not reconcile.

STEP 3: SELF-VERIFICATION (mandatory, before output)
Cross-check each rule against your scratchpad and fix contradictions:
- If scratchpad C says both client lines are "BLANK", rule 6 MUST be false.
- If you did not list at least 2 separate signatures in scratchpad F, rule 3 MUST be false.
- If the date is BLANK/UNREADABLE or outside {start_date} to {end_date}, rule 2 MUST be false.
- If math_check shows any mismatch, rule 7 MUST be false.
- "overall_passed" is true ONLY if all 7 rules are true.

STEP 4: OUTPUT
Return ONLY one valid JSON object. No markdown fences, no text before or after. Use exactly this schema:

{{
  "scratchpad": {{
    "store_header": {{"name": "", "phone": "", "location": ""}},
    "date_raw": "",
    "date_parsed": "",
    "client_name_line": "",
    "client_address_line": "",
    "items": [
      {{"row": 1, "description": "", "qty_raw": "", "rate_raw": "", "line_total_raw": "", "line_total": 0.0}}
    ],
    "empty_or_struck_rows": "",
    "grand_total_raw": "",
    "grand_total": 0.0,
    "other_charges": "",
    "designated_signature_areas": "",
    "signatures_found": [],
    "anomalies_observed": ""
  }},
  "math_check": "",
  "rules": {{
    "no_overwriting_or_tampering": {{"passed": true, "reason": ""}},
    "date_within_range": {{"passed": true, "reason": ""}},
    "signatures_present": {{"passed": true, "reason": ""}},
    "item_box_present": {{"passed": true, "reason": ""}},
    "store_details_present": {{"passed": true, "reason": ""}},
    "client_details_correct": {{"passed": true, "reason": ""}},
    "math_accuracy": {{"passed": true, "reason": ""}}
  }},
  "overall_passed": true,
  "issues": [
    {{"rule": "client_details_correct", "problem": "Plain-language explanation of what is wrong", "how_to_fix": "What the vendor or submitter should correct"}}
  ],
  "summary_explanation": "2-4 sentences: overall verdict and the main reasons, written for a non-technical reviewer.",
  "blank_client_fields": false,
  "confidence": "high | medium | low",
  "flags_for_human_review": []
}}

OUTPUT REQUIREMENTS
- "passed" and "overall_passed" must be JSON booleans.
- Every failed rule MUST have a matching entry in "issues". If all rules pass, "issues" is an empty list.
- Set "blank_client_fields" to true if both client lines are blank.
- Every "reason" must cite specific evidence from your scratchpad.
- Put ambiguous or borderline cases in "flags_for_human_review" and lower "confidence".
- "signatures_found" and "flags_for_human_review" must be lists of plain text strings (never objects), e.g. "Customer's signature box: handwritten initial".
- Output nothing outside the JSON object.
"""


def audit_receipt_with_gemini(
    image_bytes: bytes, mime_type: str = "image/jpeg", start_date: str = "", end_date: str = ""
) -> AuditOutput:
    if not mime_type or "/" not in mime_type:
        mime_type = "image/jpeg"

    prompt = build_prompt(start_date, end_date)

    image_part = Part.from_bytes(data=image_bytes, mime_type=mime_type)

    api_keys = get_api_keys() or [None]
    models = get_models()

    last_error = None
    # Outer loop: models (a 503 "high demand" error hits the whole model, so
    # switching keys does not help - switching to another model does).
    # Inner loop: keys (a 429 / quota error is per key's Google project).
    for model in models:
        for i, key in enumerate(api_keys):
            try:
                client = genai.Client(api_key=key) if key else genai.Client()
                response = client.models.generate_content(
                    model=model,
                    contents=[prompt, image_part],
                    config=GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0,
                    ),
                )
                if model != models[0] or i > 0:
                    logger.info(f"Succeeded with model={model}, key #{i+1}.")
                return AuditOutput(text=response.text, provider="gemini", model=model)
            except Exception as e:
                last_error = e
                error_str = str(e).lower()
                if "404" in error_str or "not_found" in error_str:
                    logger.warning(f"Model {model} not available ({e}); trying next model...")
                    break  # skip the remaining keys for this model
                if (
                    "429" in error_str
                    or "quota" in error_str
                    or "rate limit" in error_str
                    or "resource_exhausted" in error_str
                    or "503" in error_str
                    or "unavailable" in error_str
                    or "overloaded" in error_str
                ):
                    logger.warning(f"{model} / key #{i+1} limited or busy, trying next option...")
                    continue
                raise e

    raise ProviderBusyError(
        f"Failed. Tried {len(models)} model(s) x {len(api_keys)} key(s). "
        f"All exhausted. Last error: {last_error}"
    )


# ---------------------------------------------------------------------------
# Backup provider: Claude (used only when every Gemini option is unavailable)
# ---------------------------------------------------------------------------
CLAUDE_MAX_IMAGE_BYTES = 4_500_000  # API limit is 5 MB per image
CLAUDE_SUPPORTED_MIME = {"image/jpeg", "image/png", "image/webp", "image/gif"}


def claude_available() -> bool:
    return bool((os.environ.get("ANTHROPIC_API_KEY") or "").strip())


def _prepare_image_for_claude(image_bytes: bytes, mime_type: str) -> tuple:
    """Return (bytes, mime) acceptable to the Claude API (format + size)."""
    if mime_type not in CLAUDE_SUPPORTED_MIME:
        raise ValueError(f"Backup AI does not support {mime_type} images (use JPG/PNG/WEBP).")
    if len(image_bytes) <= CLAUDE_MAX_IMAGE_BYTES:
        return image_bytes, mime_type

    from PIL import Image  # imported lazily; only needed for oversized photos

    img = Image.open(io.BytesIO(image_bytes))
    img = img.convert("RGB")
    for max_side, quality in ((2600, 85), (2000, 80), (1600, 75)):
        work = img.copy()
        work.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        work.save(buf, format="JPEG", quality=quality)
        if buf.tell() <= CLAUDE_MAX_IMAGE_BYTES:
            return buf.getvalue(), "image/jpeg"
    return buf.getvalue(), "image/jpeg"


def audit_receipt_with_claude(
    image_bytes: bytes, mime_type: str = "image/jpeg", start_date: str = "", end_date: str = ""
) -> AuditOutput:
    import anthropic

    data, media_type = _prepare_image_for_claude(image_bytes, mime_type)
    prompt = build_prompt(start_date, end_date) + "\nReturn ONLY the JSON object. No markdown fences, no commentary.\n"
    model = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5")

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"].strip(), timeout=120.0)
    kwargs = dict(
        model=model,
        max_tokens=8000,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": media_type,
                                             "data": base64.standard_b64encode(data).decode("ascii")}},
                {"type": "text", "text": prompt},
            ],
        }],
    )
    try:
        message = client.messages.create(temperature=0.0, **kwargs)
    except anthropic.BadRequestError as e:
        if "temperature" not in str(e).lower():
            raise
        message = client.messages.create(**kwargs)  # model does not accept a temperature setting

    logger.info(f"Backup audit succeeded with Claude model={model}.")
    text = "".join(block.text for block in message.content if getattr(block, "type", "") == "text")
    return AuditOutput(text=text, provider="claude", model=model)


def audit_receipt(
    image_bytes: bytes, mime_type: str = "image/jpeg", start_date: str = "", end_date: str = ""
) -> AuditOutput:
    """Audit with Gemini; if every Gemini model/key is unavailable, fall back to Claude."""
    try:
        return audit_receipt_with_gemini(image_bytes, mime_type, start_date, end_date)
    except ProviderBusyError as gemini_error:
        if not claude_available():
            raise
        logger.warning("Gemini unavailable (%s). Falling back to Claude...", str(gemini_error)[:200])
        try:
            return audit_receipt_with_claude(image_bytes, mime_type, start_date, end_date)
        except Exception as claude_error:
            raise ProviderBusyError(f"{gemini_error} | Backup AI (Claude) also failed: {claude_error}")
