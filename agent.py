# ============================================================
# ExamGenius Agent — Agentverse Hosted Agent
# LLM: ASI:ONE (api.asi1.ai)  |  Zero Google dependencies
# Compatible with: uAgents Chat Protocol (ASI:One discoverable)
# ============================================================

import asyncio
import base64
import hashlib
import io
import json
import os
import re
from datetime import datetime
from uuid import uuid4

import httpx
from uagents import Agent, Context, Protocol
from uagents_core.contrib.protocols.chat import (
    ChatAcknowledgement,
    ChatMessage,
    EndSessionContent,
    TextContent,
    chat_protocol_spec,
)

# ── ASI:ONE config ──────────────────────────────────────────
ASI1_API_URL  = "https://api.asi1.ai/v1/chat/completions"
ASI1_MODEL    = "asi1-mini"
ASI1_API_KEY  = os.environ.get("ASI1_API_KEY", "")   # set in Agentverse secrets

# ── Agent instance (Agentverse manages seed/name/address) ──
agent = Agent()
protocol = Protocol(spec=chat_protocol_spec)

# ── In-memory usage quota (resets per process restart) ─────
DAILY_FREE_LIMIT = 5   # questions per user per day (free tier)


# ================================================================
# UTILITY: call ASI:ONE with fallback error handling
# ================================================================
async def call_asi1(system_prompt: str, user_content: str, max_tokens: int = 1200) -> str:
    """Call ASI:ONE LLM. Returns response text or error string."""
    if not ASI1_API_KEY:
        return "ERROR: ASI1_API_KEY not configured. Add it in Agentverse agent secrets."

    headers = {
        "Authorization": f"Bearer {ASI1_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": ASI1_MODEL,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_content},
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(ASI1_API_URL, headers=headers, json=payload)
            r.raise_for_status()
            data = r.json()
            return data["choices"][0]["message"]["content"].strip()
    except httpx.TimeoutException:
        return "ERROR: ASI:ONE timeout. Please retry."
    except Exception as exc:
        return f"ERROR: LLM call failed — {exc}"


# ================================================================
# UTILITY: extract text from base64-encoded PDF (pypdf)
# ================================================================
def extract_pdf_text(b64_data: str) -> str:
    """Decode base64 PDF and extract plain text using pypdf."""
    try:
        from pypdf import PdfReader
        pdf_bytes = base64.b64decode(b64_data)
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages_text = []
        for i, page in enumerate(reader.pages):
            if i >= 20:
                pages_text.append("\n[... truncated at 20 pages ...]")
                break
            text = page.extract_text() or ""
            if text.strip():
                pages_text.append(text.strip())
        full = "\n\n".join(pages_text)
        return full[:3000] if len(full) > 3000 else full
    except Exception as exc:
        return f"PDF_ERROR: {exc}"


# ================================================================
# NEW: extract PDF base64 from ChatMessage content blocks
# ================================================================
def extract_pdf_from_blocks(msg: ChatMessage, ctx: Context) -> str | None:
    """
    Inspect all content blocks in a ChatMessage for an attached PDF.
    Returns base64-encoded PDF string if found, else None.

    The uAgents chat protocol may deliver file attachments as blocks
    with various attribute names depending on SDK version. We probe
    all known patterns defensively.
    """
    for block in msg.content:
        block_type = getattr(block, "type", "") or ""
        media_type = getattr(block, "media_type", "") or ""

        # Log block structure once so you can see what the SDK gives you
        try:
            ctx.logger.info(f"[Block] type={type(block).__name__} attrs={vars(block)}")
        except Exception:
            pass

        is_pdf_block = (
            "pdf" in str(media_type).lower()
            or str(block_type).lower() in ("file", "document", "attachment", "media")
        )

        if not is_pdf_block:
            continue

        # Try every known attribute name for the raw data
        for attr in ("data", "content", "bytes", "body", "file_data", "base64"):
            raw = getattr(block, attr, None)
            if raw and isinstance(raw, (str, bytes)):
                if isinstance(raw, bytes):
                    raw = base64.b64encode(raw).decode()
                ctx.logger.info(f"[PDF] Found attachment via attr='{attr}', len={len(raw)}")
                return raw

    return None


# ================================================================
# PARSE: detect mode, content type, and extract raw question text
# ================================================================
def parse_user_message(text: str, pdf_base64: str | None = None) -> dict:
    """
    Parse free-form chat message into structured task dict.

    Now accepts an optional pdf_base64 argument — populated when
    the PDF arrived as a file attachment block (not inline PDF:<b64>).

    Supported formats:
      • Plain text question
      • PDF:<base64data>  inline (legacy / manual paste)
      • File attachment  → pdf_base64 is passed directly
      • IMAGE:<base64data>  (OCR via ASI:ONE vision)
      • MODE:exam  or  MODE:predict  prefix

    Returns dict with keys: mode, content_type, raw_content, subject
    """
    result = {
        "mode": "normal",
        "content_type": "text",
        "raw_content": text.strip(),
        "subject": "",
    }

    # ── Detect mode prefix  e.g.  [EXAM] or mode:exam ──────
    mode_match = re.search(r'\b(mode|m)\s*[:=]\s*(exam|predict|normal)\b', text, re.I)
    if mode_match:
        result["mode"] = mode_match.group(2).lower()
        text = re.sub(r'\b(mode|m)\s*[:=]\s*(exam|predict|normal)\b', '', text, flags=re.I).strip()

    if re.search(r'\[exam\]', text, re.I) or text.lower().startswith("exam:"):
        result["mode"] = "exam"
        text = re.sub(r'\[exam\]|^exam:', '', text, flags=re.I).strip()

    if re.search(r'\[predict\]', text, re.I):
        result["mode"] = "predict"
        text = re.sub(r'\[predict\]', '', text, flags=re.I).strip()

    # ── Subject hint  e.g.  subject:DBMS ───────────────────
    subj_match = re.search(r'\b(subject|sub)\s*[:=]\s*([A-Za-z0-9 ]+)', text, re.I)
    if subj_match:
        result["subject"] = subj_match.group(2).strip()
        text = text[:subj_match.start()] + text[subj_match.end():]

    # ── FIX: PDF arrived as a file attachment block ─────────
    # pdf_base64 is set by extract_pdf_from_blocks() in handle_message
    if pdf_base64:
        extracted = extract_pdf_text(pdf_base64)
        if extracted.startswith("PDF_ERROR"):
            result["raw_content"] = f"Could not read PDF attachment: {extracted}"
        else:
            result["content_type"] = "pdf"
            result["raw_content"] = extracted
        return result

    # ── Legacy: PDF pasted inline as PDF:<base64> ───────────
    if text.strip().upper().startswith("PDF:"):
        b64 = text.strip()[4:].strip()
        extracted = extract_pdf_text(b64)
        if extracted.startswith("PDF_ERROR"):
            result["raw_content"] = f"Could not read PDF: {extracted}"
        else:
            result["content_type"] = "pdf"
            result["raw_content"] = extracted
        return result

    # ── IMAGE OCR via ASI:ONE multimodal ────────────────────
    if text.strip().startswith("IMAGE:"):
        result["content_type"] = "image"
        result["raw_content"] = text.strip()
        return result

    result["raw_content"] = text.strip()
    return result


# ================================================================
# PIPELINE STAGE: OCR image via ASI:ONE
# ================================================================
async def ocr_via_asi1(raw_content: str) -> str:
    """Send base64 image to ASI:ONE for text extraction."""
    b64_data = raw_content[6:].strip()
    system = (
        "You are an OCR engine. Extract ALL visible text from this image exactly as written. "
        "Preserve question numbers, mathematical notation, and formatting. "
        "Output only the extracted text, nothing else."
    )
    headers = {
        "Authorization": f"Bearer {ASI1_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": ASI1_MODEL,
        "max_tokens": 800,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": system},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64_data}"},
                    },
                ],
            }
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(ASI1_API_URL, headers=headers, json=payload)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        return f"OCR failed: {exc}. Please retype the question as text."


# ================================================================
# PIPELINE STAGE: identify & split individual questions
# ================================================================
async def identify_questions(raw_text: str, subject: str) -> list[str]:
    """Ask ASI:ONE to split content into individual questions."""
    subj_hint = f" (subject: {subject})" if subject else ""
    system = (
        "You are a question parser. Given educational content, identify and extract "
        "individual questions. Return ONLY a JSON array of strings, each being one question. "
        "Example: [\"Q1: Define DBMS\", \"Q2: Explain normalization\"]. "
        "No preamble, no markdown, just valid JSON array."
    )
    user = f"Content{subj_hint}:\n{raw_text}"
    result = await call_asi1(system, user, max_tokens=600)

    try:
        cleaned = re.sub(r"```json|```", "", result).strip()
        questions = json.loads(cleaned)
        if isinstance(questions, list) and questions:
            return [str(q) for q in questions[:6]]
    except Exception:
        pass
    return [raw_text[:1500]]


# ================================================================
# PIPELINE STAGE: solve one question (4 parallel ASI:ONE calls)
# ================================================================
async def solve_question(question: str, mode: str, subject: str, q_num: int) -> dict:
    """Run 4 ASI:ONE prompts concurrently and assemble the answer block."""

    subj_ctx = f"for {subject} exam" if subject else "for university exams"

    sys_a = (
        f"You are an expert tutor {subj_ctx}. "
        "Explain the core concept behind the question in 2-3 simple sentences. "
        "Use a real-life analogy if helpful. No jargon without immediate definition."
    )

    sys_b = (
        f"You are an exam expert {subj_ctx}. Solve the question step-by-step. "
        "Rules: numbered steps, one move per step, show formula→substitution→result "
        "for numericals, end with '∴ Final Answer: [answer]'. Max 8 steps."
    )

    exam_len = "Concise exam answer (under 200 words)." if mode == "exam" else "Full exam answer (under 350 words)."
    sys_c = (
        f"You are an examiner {subj_ctx}. Write a model exam answer. "
        f"{exam_len} "
        "Rules: 1-line intro definition, bold **keywords** (3-5), structured headings, "
        "1-line conclusion. Add [+marks tip: ...] where useful."
    )

    sys_d = (
        "Create a concise text-based flowchart for the exam answer. "
        "Format: START ↓ [Step] ↓ [Step] ↓ END. Use ◇ for decisions. "
        "Max 7 nodes. If purely numerical with no logic flow, reply: NO_FLOWCHART."
    )

    tasks = [
        call_asi1(sys_a, question, max_tokens=200),
        call_asi1(sys_b, question, max_tokens=400),
        call_asi1(sys_c, question, max_tokens=500),
        call_asi1(sys_d, question, max_tokens=200),
    ]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    explanation   = str(results[0]) if not isinstance(results[0], Exception) else "Could not generate explanation."
    steps_raw     = str(results[1]) if not isinstance(results[1], Exception) else "Could not generate solution."
    exam_answer   = str(results[2]) if not isinstance(results[2], Exception) else "Could not format answer."
    flowchart_raw = str(results[3]) if not isinstance(results[3], Exception) else ""

    flowchart = None if (not flowchart_raw or "NO_FLOWCHART" in flowchart_raw.upper()) else flowchart_raw

    keywords = re.findall(r'\*\*([^*]+)\*\*', exam_answer)
    keywords = list(dict.fromkeys(keywords))[:6]

    steps = [s.strip() for s in re.split(r'\n(?=\d+[\.\)])', steps_raw) if s.strip()]
    if not steps:
        steps = [steps_raw.strip()]

    return {
        "q_num": q_num,
        "question": question,
        "explanation": explanation,
        "step_by_step": steps,
        "exam_answer": exam_answer,
        "flowchart": flowchart,
        "keywords": keywords,
    }


# ================================================================
# PIPELINE STAGE: predict questions from PDF content
# ================================================================
async def predict_questions(content: str, subject: str) -> str:
    """Generate predicted exam questions from PDF/notes content."""
    subj_hint = f"for {subject}" if subject else ""
    system = (
        f"You are an experienced professor who sets exam papers {subj_hint}. "
        "Based on the content, predict likely exam questions. "
        "Format your response as:\n"
        "HIGH PROBABILITY (>70%):\n1. ...\n2. ...\n3. ...\n4. ...\n5. ...\n\n"
        "MEDIUM PROBABILITY (40-70%):\n1. ...\n2. ...\n3. ...\n\n"
        "For each question, add — Why likely: [1 sentence reason]"
    )
    return await call_asi1(system, f"Content:\n{content[:2500]}", max_tokens=700)


# ================================================================
# QUOTA: simple per-sender daily counter using agent.storage
# ================================================================
def check_and_update_quota(ctx: Context, sender: str) -> tuple[bool, int]:
    """Returns (is_allowed, remaining_count)."""
    today = datetime.utcnow().strftime("%Y-%m-%d")
    key = f"quota_{hashlib.md5(sender.encode()).hexdigest()[:12]}_{today}"
    used = ctx.storage.get(key) or 0
    if used >= DAILY_FREE_LIMIT:
        return False, 0
    ctx.storage.set(key, used + 1)
    return True, DAILY_FREE_LIMIT - used - 1


# ================================================================
# FORMAT: render full response as clean markdown string
# ================================================================
def format_response(parsed: dict, solved_questions: list[dict], predictions: str = "") -> str:
    mode = parsed["mode"]
    lines = []

    header_emoji = "📝" if mode == "exam" else "🎓"
    lines.append(f"{header_emoji} **ExamGenius — {'Exam Mode' if mode == 'exam' else 'Study Mode'}**\n")

    if parsed["subject"]:
        lines.append(f"📚 Subject: **{parsed['subject']}**\n")

    lines.append("---\n")

    for q in solved_questions:
        lines.append(f"## Q{q['q_num']}: {q['question']}\n")

        lines.append("### 💡 Concept Explanation")
        lines.append(q["explanation"] + "\n")

        if mode != "exam":
            lines.append("### 🔢 Step-by-Step Solution")
            for step in q["step_by_step"]:
                lines.append(step)
            lines.append("")

        lines.append("### ✍️ Exam-Ready Answer")
        lines.append(q["exam_answer"] + "\n")

        if q["flowchart"]:
            lines.append("### 📊 Flowchart")
            lines.append("```")
            lines.append(q["flowchart"])
            lines.append("```\n")

        if q["keywords"]:
            kw_str = "  •  ".join(f"**{k}**" for k in q["keywords"])
            lines.append(f"🔑 **Key Terms to Write:** {kw_str}\n")

        lines.append("---\n")

    if predictions:
        lines.append("## 🔮 Predicted Exam Questions\n")
        lines.append(predictions + "\n")
        lines.append("---\n")

    lines.append(
        "_Commands: `mode:exam` for concise answers · `mode:predict` for predictions · "
        "`subject:DBMS` to set subject · `PDF:<base64>` to upload PDF · `IMAGE:<base64>` for photo_"
    )

    return "\n".join(lines)


# ================================================================
# MAIN HANDLER: Chat Protocol on_message
# ================================================================
@protocol.on_message(ChatMessage)
async def handle_message(ctx: Context, sender: str, msg: ChatMessage):
    # ── 1. Acknowledge receipt ──────────────────────────────
    await ctx.send(sender, ChatAcknowledgement(
        timestamp=datetime.utcnow(),
        acknowledged_msg_id=msg.msg_id,
    ))

    # ── 2. Extract text AND file attachments from ChatMessage ──
    #
    # FIX: Previously only text blocks were read. Now we also call
    # extract_pdf_from_blocks() to detect any PDF file attachment
    # the user uploaded through the Agentverse / DeltaV chat UI.
    #
    user_text = ""
    for block in msg.content:
        if hasattr(block, "text"):
            user_text += block.text + " "
    user_text = user_text.strip()

    # Try to pull a PDF attachment from non-text blocks
    pdf_base64 = extract_pdf_from_blocks(msg, ctx)

    if not user_text and not pdf_base64:
        await ctx.send(sender, ChatMessage(
            timestamp=datetime.utcnow(), msg_id=uuid4(),
            content=[
                TextContent(type="text", text="Please send a question, paste `PDF:<base64>`, or attach a PDF file."),
                EndSessionContent(type="end-session"),
            ],
        ))
        return

    # ── 3. Help / info command ──────────────────────────────
    if user_text.lower().strip() in ("help", "hi", "hello", "start", "/start"):
        help_text = (
            "👋 **Welcome to ExamGenius!**\n\n"
            "I solve exam questions, format exam-ready answers, generate flowcharts, "
            "and predict questions from your notes — all powered by ASI:ONE.\n\n"
            "**How to use:**\n"
            "• Just type your question\n"
            "• `mode:exam Your question` — concise exam answer\n"
            "• `mode:predict` + attach a PDF — predict questions from notes\n"
            "• `subject:DBMS What is normalization?` — subject-aware answers\n"
            "• `IMAGE:<base64>` — photo of a question (OCR + solve)\n"
            "• Attach a PDF file directly via the chat UI\n\n"
            f"**Free tier:** {DAILY_FREE_LIMIT} questions/day per user.\n\n"
            "Try it: `What is normalization in DBMS?`"
        )
        await ctx.send(sender, ChatMessage(
            timestamp=datetime.utcnow(), msg_id=uuid4(),
            content=[
                TextContent(type="text", text=help_text),
                EndSessionContent(type="end-session"),
            ],
        ))
        return

    # ── 4. Quota check ──────────────────────────────────────
    allowed, remaining = check_and_update_quota(ctx, sender)
    if not allowed:
        await ctx.send(sender, ChatMessage(
            timestamp=datetime.utcnow(), msg_id=uuid4(),
            content=[
                TextContent(type="text", text=(
                    f"⚠️ **Daily limit reached** ({DAILY_FREE_LIMIT} questions/day on free tier).\n"
                    "Your quota resets at midnight UTC. Thank you for using ExamGenius!"
                )),
                EndSessionContent(type="end-session"),
            ],
        ))
        return

    # ── 5. Parse message ────────────────────────────────────
    #
    # FIX: Pass pdf_base64 into parse_user_message so it takes
    # priority over looking for an inline "PDF:<b64>" text prefix.
    #
    parsed = parse_user_message(user_text, pdf_base64=pdf_base64)

    # ── 6. OCR if image ─────────────────────────────────────
    if parsed["content_type"] == "image":
        ctx.logger.info("OCR: extracting text from image via ASI:ONE")
        parsed["raw_content"] = await ocr_via_asi1(parsed["raw_content"])
        parsed["content_type"] = "text"

    # ── 7. Guard: nothing to work with ──────────────────────
    if not parsed["raw_content"].strip():
        await ctx.send(sender, ChatMessage(
            timestamp=datetime.utcnow(), msg_id=uuid4(),
            content=[
                TextContent(type="text", text="I couldn't find any content to process. Please type a question or attach a PDF."),
                EndSessionContent(type="end-session"),
            ],
        ))
        return

    # ── 8. Send a "processing" acknowledgement ──────────────
    await ctx.send(sender, ChatMessage(
        timestamp=datetime.utcnow(), msg_id=uuid4(),
        content=[TextContent(type="text", text="⚙️ Processing your request with ASI:ONE... please wait.")],
    ))

    # ── 9. Identify questions ───────────────────────────────
    questions = await identify_questions(parsed["raw_content"], parsed["subject"])
    ctx.logger.info(f"Found {len(questions)} question(s)")

    # ── 10. Predictions mode ────────────────────────────────
    predictions = ""
    if parsed["mode"] == "predict":
        predictions = await predict_questions(parsed["raw_content"], parsed["subject"])
        questions = questions[:2]

    # ── 11. Solve questions concurrently ────────────────────
    solve_tasks = [
        solve_question(q, parsed["mode"], parsed["subject"], i + 1)
        for i, q in enumerate(questions[:4])
    ]
    solved = await asyncio.gather(*solve_tasks)

    # ── 12. Format and send response ────────────────────────
    response_text = format_response(parsed, list(solved), predictions)

    if remaining == 0:
        response_text += f"\n\n_⚠️ You've used all {DAILY_FREE_LIMIT} free questions for today. Resets at midnight UTC._"
    else:
        response_text += f"\n\n_You have **{remaining}** free question(s) remaining today._"

    await ctx.send(sender, ChatMessage(
        timestamp=datetime.utcnow(), msg_id=uuid4(),
        content=[
            TextContent(type="text", text=response_text),
            EndSessionContent(type="end-session"),
        ],
    ))

    ctx.logger.info(f"ExamGenius: responded to {sender[:20]}... | mode={parsed['mode']} | q={len(solved)}")


# ── ACK handler ─────────────────────────────────────────────
@protocol.on_message(ChatAcknowledgement)
async def handle_ack(ctx: Context, sender: str, msg: ChatAcknowledgement):
    pass


# ── Attach protocol and publish manifest ────────────────────
agent.include(protocol, publish_manifest=True)

if __name__ == "__main__":
    agent.run()
