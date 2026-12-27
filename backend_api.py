"""
StudySphere Backend REST API
----------------------------
Separates all study-assistant backend logic (PDF extraction, TF-IDF summary,
cosine-similarity Q&A, quiz generation/grading, flashcards, and SQLite
persistence for tasks and quiz scores) from the frontend UI.

Reuses the existing `study_assistant.db` database schema so all historical
scores and tasks remain intact.

Run with:
    py backend_api.py
"""

from __future__ import annotations

import io
import json
import os
import random
import re
import sqlite3
import uuid
from datetime import date
from pathlib import Path
from typing import Any

import uvicorn
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

# ==================================================
# PATHS & CONSTANTS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("DB_PATH", str(BASE_DIR / "study_assistant.db")))
# Supports both monorepo layout (../frontend/dist) and standalone backend deploy
FRONTEND_DIST_DIR = BASE_DIR.parent / "frontend" / "dist"
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")
    if o.strip()
]

MAX_PREVIEW_CHARS = 12_000
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB


# ==================================================
# DATABASE HELPERS (preserves existing schema)
# ==================================================


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scores (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                quiz_date TEXT,
                score INTEGER,
                total INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task TEXT,
                due_date TEXT,
                completed INTEGER DEFAULT 0
            )
            """
        )
        # Lightweight key-value table for persisting active document/session
        # across server restarts without modifying existing tables.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS app_state (
                key TEXT PRIMARY KEY,
                value TEXT
            )
            """
        )


def state_get(key: str, default: Any = None) -> Any:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT value FROM app_state WHERE key = ?", (key,)
        ).fetchone()
    if row is None or row["value"] is None:
        return default
    try:
        return json.loads(row["value"])
    except (json.JSONDecodeError, TypeError):
        return default


def state_set(key: str, value: Any) -> None:
    encoded = json.dumps(value)
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO app_state (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, encoded),
        )


def state_delete(*keys: str) -> None:
    if not keys:
        return
    placeholders = ",".join("?" for _ in keys)
    with get_conn() as conn:
        conn.execute(
            f"DELETE FROM app_state WHERE key IN ({placeholders})", keys
        )


def db_get_scores() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, quiz_date, score, total FROM scores ORDER BY id ASC"
        ).fetchall()
    result = []
    for r in rows:
        total = int(r["total"] or 0)
        score = int(r["score"] or 0)
        pct = round((score / total) * 100, 1) if total > 0 else 0.0
        result.append(
            {
                "id": r["id"],
                "quiz_date": r["quiz_date"],
                "score": score,
                "total": total,
                "percentage": pct,
            }
        )
    return result


def db_save_score(score: int, total: int) -> dict[str, Any]:
    today = str(date.today())
    with get_conn() as conn:
        cursor = conn.execute(
            "INSERT INTO scores (quiz_date, score, total) VALUES (?, ?, ?)",
            (today, int(score), int(total)),
        )
        new_id = cursor.lastrowid
    pct = round((score / total) * 100, 1) if total > 0 else 0.0
    return {
        "id": new_id,
        "quiz_date": today,
        "score": int(score),
        "total": int(total),
        "percentage": pct,
    }


def _task_status(due_date: str, completed: int) -> str:
    if completed:
        return "completed"
    if due_date and due_date < str(date.today()):
        return "overdue"
    return "pending"


def db_get_tasks() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, task, due_date, completed FROM tasks ORDER BY due_date ASC, id DESC"
        ).fetchall()
    return [
        {
            "id": r["id"],
            "task": r["task"],
            "due_date": r["due_date"],
            "completed": bool(r["completed"]),
            "status": _task_status(r["due_date"] or "", int(r["completed"] or 0)),
        }
        for r in rows
    ]


def db_add_task(task: str, due_date: str) -> dict[str, Any]:
    with get_conn() as conn:
        cursor = conn.execute(
            "INSERT INTO tasks (task, due_date, completed) VALUES (?, ?, 0)",
            (task, due_date),
        )
        task_id = cursor.lastrowid
    return {
        "id": task_id,
        "task": task,
        "due_date": due_date,
        "completed": False,
        "status": _task_status(due_date, 0),
    }


def db_update_task(task_id: int, completed: bool) -> dict[str, Any] | None:
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id, task, due_date FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        if not existing:
            return None
        conn.execute(
            "UPDATE tasks SET completed = ? WHERE id = ?",
            (1 if completed else 0, task_id),
        )
    return {
        "id": existing["id"],
        "task": existing["task"],
        "due_date": existing["due_date"],
        "completed": bool(completed),
        "status": _task_status(existing["due_date"] or "", 1 if completed else 0),
    }


def db_delete_task(task_id: int) -> bool:
    with get_conn() as conn:
        cursor = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        return cursor.rowcount > 0


# ==================================================
# TEXT PROCESSING & STUDY ENGINES (from app.py)
# ==================================================


def clean_text(raw: str) -> str:
    return re.sub(r"[ \t]+", " ", re.sub(r"\r\n?", "\n", raw)).strip()


def get_sentences(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    return [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", normalized)
        if len(s.split()) >= 5
    ]


def summarize(text: str, count: int = 5) -> dict[str, Any]:
    sentences = get_sentences(text)
    if not sentences:
        return {
            "summary": "Not enough readable text to summarize.",
            "sentence_count": 0,
            "original_sentences": 0,
            "compression_ratio": 0,
            "highlights": [],
        }

    count = max(1, min(count, len(sentences)))
    if len(sentences) <= count:
        summary_text = " ".join(sentences)
        return {
            "summary": summary_text,
            "sentence_count": len(sentences),
            "original_sentences": len(sentences),
            "compression_ratio": 100,
            "highlights": sentences,
        }

    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(sentences)
        scores = matrix.sum(axis=1).A1
        selected_indices = sorted(scores.argsort()[-count:])
        chosen = [sentences[i] for i in selected_indices]
        original_words = max(1, len(text.split()))
        summary_words = len(" ".join(chosen).split())
        ratio = round((summary_words / original_words) * 100)
        return {
            "summary": " ".join(chosen),
            "sentence_count": len(chosen),
            "original_sentences": len(sentences),
            "compression_ratio": ratio,
            "highlights": chosen,
        }
    except ValueError:
        return {
            "summary": "Unable to summarize this document.",
            "sentence_count": 0,
            "original_sentences": len(sentences),
            "compression_ratio": 0,
            "highlights": [],
        }


def find_answer(text: str, question: str) -> dict[str, Any]:
    sentences = get_sentences(text)
    if not sentences:
        return {
            "answer": "No readable information found in your document.",
            "matches": [],
        }

    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(sentences + [question])
        similarities = cosine_similarity(matrix[-1], matrix[:-1])[0]
        best_indices = similarities.argsort()[-3:][::-1]

        matches = []
        for idx in best_indices:
            score = float(similarities[idx])
            if score > 0:
                matches.append(
                    {
                        "sentence": sentences[idx],
                        "relevance": round(min(score * 100, 100), 1),
                    }
                )

        if not matches:
            return {
                "answer": "I couldn't find closely matching information in your notes. Try rephrasing with keywords from the PDF.",
                "matches": [],
            }

        return {
            "answer": "\n\n".join(m["sentence"] for m in matches),
            "matches": matches,
        }
    except ValueError:
        return {
            "answer": "Unable to process this question with the current document.",
            "matches": [],
        }


def create_quiz(text: str, number: int = 5) -> list[dict[str, Any]]:
    sentences = get_sentences(text)
    quiz: list[dict[str, Any]] = []

    vocabulary = list(dict.fromkeys(re.findall(r"\b[A-Za-z]{5,}\b", text)))
    if len(vocabulary) < 4:
        return []

    candidates = sentences[:]
    random.shuffle(candidates)
    used_answers: set[str] = set()

    for sentence in candidates:
        words = re.findall(r"\b[A-Za-z]{5,}\b", sentence)
        possible = [
            w
            for w in words
            if w.lower() not in used_answers
            and len([x for x in vocabulary if x.lower() != w.lower()]) >= 3
        ]
        if not possible:
            continue

        answer = max(possible, key=len)
        distractors = list(
            {w for w in vocabulary if w.lower() != answer.lower()}
        )
        if len(distractors) < 3:
            continue

        options = random.sample(distractors, 3) + [answer]
        random.shuffle(options)

        question = re.sub(
            r"\b" + re.escape(answer) + r"\b",
            "________",
            sentence,
            count=1,
            flags=re.IGNORECASE,
        )

        quiz.append(
            {
                "question": question,
                "options": options,
                "answer": answer,
            }
        )
        used_answers.add(answer.lower())

        if len(quiz) >= number:
            break

    return quiz


def create_flashcards(text: str, count: int = 16) -> list[dict[str, Any]]:
    sentences = get_sentences(text)
    if not sentences:
        return []

    pool = sentences[:]
    random.shuffle(pool)
    selected = pool[: min(count, len(pool))]

    cards = []
    for idx, sentence in enumerate(selected, start=1):
        keywords = re.findall(r"\b[A-Za-z]{5,}\b", sentence)
        clue = max(keywords, key=len) if keywords else "Key Concept"
        prompt = re.sub(
            r"\b" + re.escape(clue) + r"\b",
            "________",
            sentence,
            count=1,
            flags=re.IGNORECASE,
        )
        cards.append(
            {
                "id": idx,
                "clue": clue.capitalize(),
                "front": prompt if prompt != sentence else "Recall the key insight from this section of your notes.",
                "back": sentence,
            }
        )
    return cards


def get_active_document() -> dict[str, Any]:
    return state_get(
        "active_document",
        {"file_name": "", "text": "", "page_count": 0, "uploaded_at": ""},
    )


def build_document_summary_payload(doc: dict[str, Any], include_preview: bool = True) -> dict[str, Any]:
    text = doc.get("text") or ""
    sentences = get_sentences(text) if text else []
    payload: dict[str, Any] = {
        "loaded": bool(text.strip()),
        "file_name": doc.get("file_name") or "",
        "page_count": int(doc.get("page_count") or 0),
        "uploaded_at": doc.get("uploaded_at") or "",
        "word_count": len(text.split()) if text else 0,
        "char_count": len(text),
        "sentence_count": len(sentences),
    }
    if include_preview:
        payload["preview"] = text[:MAX_PREVIEW_CHARS]
        payload["truncated"] = len(text) > MAX_PREVIEW_CHARS
    return payload


def extract_top_keywords(text: str, limit: int = 8) -> list[str]:
    if not text.strip():
        return []
    try:
        vec = TfidfVectorizer(stop_words="english", max_features=limit * 2)
        matrix = vec.fit_transform([text])
        terms = vec.get_feature_names_out()
        weights = matrix.toarray()[0]
        ranked = sorted(zip(terms, weights), key=lambda x: x[1], reverse=True)
        return [t.capitalize() for t, _ in ranked[:limit] if len(t) >= 4]
    except ValueError:
        return []


# ==================================================
# ROUTE HANDLERS
# ==================================================


async def health(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "service": "StudySphere API",
            "database": DB_PATH.name,
            "document_loaded": bool(get_active_document().get("text")),
        }
    )


async def overview(request: Request) -> JSONResponse:
    doc = get_active_document()
    text = doc.get("text") or ""
    scores = db_get_scores()
    tasks = db_get_tasks()

    total_quizzes = len(scores)
    total_scored = sum(s["score"] for s in scores)
    total_possible = sum(s["total"] for s in scores)
    average_score = (
        round((total_scored / total_possible) * 100, 1) if total_possible > 0 else 0.0
    )
    best_score = max((s["percentage"] for s in scores), default=0.0)

    pending_tasks = sum(1 for t in tasks if t["status"] == "pending")
    overdue_tasks = sum(1 for t in tasks if t["status"] == "overdue")
    completed_tasks = sum(1 for t in tasks if t["status"] == "completed")

    return JSONResponse(
        {
            "document": {
                **build_document_summary_payload(doc, include_preview=False),
                "keywords": extract_top_keywords(text, 8),
            },
            "metrics": {
                "documents_loaded": 1 if text.strip() else 0,
                "word_count": len(text.split()) if text else 0,
                "total_quizzes": total_quizzes,
                "average_score": average_score,
                "best_score": best_score,
                "pending_tasks": pending_tasks,
                "overdue_tasks": overdue_tasks,
                "completed_tasks": completed_tasks,
                "total_tasks": len(tasks),
            },
        }
    )


async def get_document(request: Request) -> JSONResponse:
    doc = get_active_document()
    payload = build_document_summary_payload(doc, include_preview=True)
    payload["keywords"] = extract_top_keywords(doc.get("text") or "", 10)
    return JSONResponse(payload)


async def upload_document(request: Request) -> JSONResponse:
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" not in content_type.lower():
        return JSONResponse(
            {"error": "Please upload a PDF file using multipart/form-data."},
            status_code=400,
        )

    form = await request.form()
    uploaded = form.get("file")
    if uploaded is None or not hasattr(uploaded, "read"):
        return JSONResponse({"error": "No file was provided."}, status_code=400)

    file_name = getattr(uploaded, "filename", "") or "document.pdf"
    if not file_name.lower().endswith(".pdf"):
        return JSONResponse(
            {"error": "Only PDF files are supported."},
            status_code=400,
        )

    raw_bytes = await uploaded.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        return JSONResponse(
            {"error": "File is too large. Please upload a PDF under 25 MB."},
            status_code=400,
        )

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        page_count = len(reader.pages)
        extracted = "\n\n".join(
            (page.extract_text() or "").strip() for page in reader.pages
        )
        extracted = clean_text(extracted)
    except Exception as exc:
        return JSONResponse(
            {"error": f"Could not read this PDF. Please try another file. ({exc})"},
            status_code=400,
        )

    if not extracted:
        return JSONResponse(
            {"error": "No readable text found in this PDF (it may be scanned images)."},
            status_code=400,
        )

    doc = {
        "file_name": file_name,
        "text": extracted,
        "page_count": page_count,
        "uploaded_at": str(date.today()),
    }
    state_set("active_document", doc)
    # Reset document-bound study state when a new file is loaded
    state_delete("chat_history", "last_summary", "active_quiz", "flashcards")

    payload = build_document_summary_payload(doc, include_preview=True)
    payload["keywords"] = extract_top_keywords(extracted, 10)
    payload["message"] = f"Loaded '{file_name}' successfully."
    return JSONResponse(payload, status_code=201)


async def delete_document(request: Request) -> JSONResponse:
    state_delete(
        "active_document", "chat_history", "last_summary", "active_quiz", "flashcards"
    )
    return JSONResponse({"loaded": False, "message": "Document cleared."})


async def load_sample_notes(request: Request) -> JSONResponse:
    """Loads built-in study notes so users can test every feature immediately."""
    sample_text = (
        "Natural Language Processing is a subfield of artificial intelligence that focuses on enabling computers "
        "to understand, interpret, and generate human language. Modern NLP pipelines combine statistical modeling "
        "with deep neural architectures such as transformers to solve tasks including translation, summarization, "
        "sentiment analysis, and question answering. Tokenization breaks raw text into manageable units called "
        "tokens, which can be words, subwords, or characters. Stop word removal filters high-frequency words that "
        "carry limited semantic value when computing classical retrieval features. Term Frequency Inverse Document "
        "Frequency measures how important a word is to a document relative to a collection of documents, assigning "
        "higher weights to distinctive keywords. Cosine similarity evaluates the angle between two numeric vectors, "
        "making it ideal for matching user questions against sentence embeddings regardless of sentence length. "
        "Extractive summarization selects the most informative sentences directly from source notes without altering "
        "their original factual meaning. Active recall and spaced repetition strengthen long-term memory by prompting "
        "learners to retrieve concepts from memory before checking the full answer. Flashcards support active recall "
        "when each prompt isolates one clear concept and encourages self-explanation. Regular practice quizzes reveal "
        "knowledge gaps early, allowing students to focus revision time on weaker topics. Tracking quiz scores over "
        "time transforms studying into a measurable feedback loop that builds confidence before examinations. "
        "Effective study planners break broad academic goals into dated milestones so revision stays consistent rather "
        "than becoming last-minute cramming."
    )
    doc = {
        "file_name": "StudySphere_Demo_NLP_Guide.pdf",
        "text": sample_text,
        "page_count": 3,
        "uploaded_at": str(date.today()),
    }
    state_set("active_document", doc)
    state_delete("chat_history", "last_summary", "active_quiz", "flashcards")
    payload = build_document_summary_payload(doc, include_preview=True)
    payload["keywords"] = extract_top_keywords(sample_text, 10)
    payload["message"] = "Sample NLP study guide loaded."
    return JSONResponse(payload, status_code=201)


async def chat_ask(request: Request) -> JSONResponse:
    doc = get_active_document()
    text = doc.get("text") or ""
    if not text.strip():
        return JSONResponse(
            {"error": "Please upload a PDF or load the sample notes first."},
            status_code=400,
        )

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    question = str(body.get("question", "")).strip()
    if not question:
        return JSONResponse({"error": "Please enter a question."}, status_code=400)

    result = find_answer(text, question)
    entry = {
        "id": str(uuid.uuid4())[:8],
        "question": question,
        "answer": result["answer"],
        "matches": result["matches"],
    }

    history = state_get("chat_history", [])
    history.append(entry)
    # Keep the latest 40 exchanges
    history = history[-40:]
    state_set("chat_history", history)

    return JSONResponse({"entry": entry, "history": history})


async def chat_history_get(request: Request) -> JSONResponse:
    return JSONResponse({"history": state_get("chat_history", [])})


async def chat_history_clear(request: Request) -> JSONResponse:
    state_delete("chat_history")
    return JSONResponse({"history": [], "message": "Chat history cleared."})


async def summary_get(request: Request) -> JSONResponse:
    return JSONResponse(state_get("last_summary", {"summary": "", "sentence_count": 0}))


async def summary_generate(request: Request) -> JSONResponse:
    doc = get_active_document()
    text = doc.get("text") or ""
    if not text.strip():
        return JSONResponse(
            {"error": "Please upload a PDF or load the sample notes first."},
            status_code=400,
        )

    try:
        body = await request.json()
    except Exception:
        body = {}

    try:
        count = int(body.get("sentences", 5))
    except (TypeError, ValueError):
        count = 5
    count = max(3, min(15, count))

    result = summarize(text, count)
    state_set("last_summary", result)
    return JSONResponse(result)


async def quiz_generate(request: Request) -> JSONResponse:
    doc = get_active_document()
    text = doc.get("text") or ""
    if not text.strip():
        return JSONResponse(
            {"error": "Please upload a PDF or load the sample notes first."},
            status_code=400,
        )

    try:
        body = await request.json()
    except Exception:
        body = {}

    try:
        count = int(body.get("count", 5))
    except (TypeError, ValueError):
        count = 5
    count = max(3, min(10, count))

    quiz = create_quiz(text, count)
    if not quiz:
        return JSONResponse(
            {
                "error": "Not enough suitable text to generate questions. Try a richer PDF."
            },
            status_code=400,
        )

    quiz_id = str(uuid.uuid4())[:10]
    state_set("active_quiz", {"quiz_id": quiz_id, "items": quiz})

    public_questions = [
        {
            "index": i,
            "question": q["question"],
            "options": q["options"],
        }
        for i, q in enumerate(quiz)
    ]
    return JSONResponse(
        {"quiz_id": quiz_id, "total": len(quiz), "questions": public_questions}
    )


async def quiz_submit(request: Request) -> JSONResponse:
    active_quiz = state_get("active_quiz")
    if not active_quiz or not active_quiz.get("items"):
        return JSONResponse(
            {"error": "No active quiz found. Please generate a new quiz first."},
            status_code=400,
        )

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    answers = body.get("answers", [])
    items = active_quiz["items"]
    if not isinstance(answers, list) or len(answers) != len(items):
        return JSONResponse(
            {"error": f"Please answer all {len(items)} questions before submitting."},
            status_code=400,
        )

    results = []
    score = 0
    for i, q in enumerate(items):
        selected = str(answers[i] or "").strip()
        correct = str(q["answer"]).strip()
        is_correct = selected.lower() == correct.lower()
        if is_correct:
            score += 1
        results.append(
            {
                "index": i,
                "question": q["question"],
                "selected": selected,
                "correct": correct,
                "is_correct": is_correct,
            }
        )

    saved = db_save_score(score, len(items))
    state_delete("active_quiz")

    return JSONResponse(
        {
            "score": score,
            "total": len(items),
            "percentage": saved["percentage"],
            "saved_record": saved,
            "results": results,
        }
    )


async def flashcards_get(request: Request) -> JSONResponse:
    cards = state_get("flashcards", [])
    return JSONResponse({"cards": cards, "total": len(cards)})


async def flashcards_generate(request: Request) -> JSONResponse:
    doc = get_active_document()
    text = doc.get("text") or ""
    if not text.strip():
        return JSONResponse(
            {"error": "Please upload a PDF or load the sample notes first."},
            status_code=400,
        )

    try:
        body = await request.json()
    except Exception:
        body = {}

    try:
        count = int(body.get("count", 16))
    except (TypeError, ValueError):
        count = 16
    count = max(1, min(20, count))

    cards = create_flashcards(text, count)
    if not cards:
        return JSONResponse(
            {"error": "Not enough readable sentences to build flashcards."},
            status_code=400,
        )

    state_set("flashcards", cards)
    return JSONResponse({"cards": cards, "total": len(cards)})


async def tasks_list(request: Request) -> JSONResponse:
    tasks = db_get_tasks()
    return JSONResponse({"tasks": tasks, "total": len(tasks)})


async def tasks_create(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    task_text = str(body.get("task", "")).strip()
    due_date = str(body.get("due_date", str(date.today()))).strip() or str(date.today())

    if not task_text:
        return JSONResponse({"error": "Please enter a study task."}, status_code=400)

    created = db_add_task(task_text, due_date)
    return JSONResponse(created, status_code=201)


async def tasks_update(request: Request) -> JSONResponse:
    task_id = int(request.path_params["task_id"])
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    completed = bool(body.get("completed", True))
    updated = db_update_task(task_id, completed)
    if updated is None:
        return JSONResponse({"error": "Task not found."}, status_code=404)
    return JSONResponse(updated)


async def tasks_delete(request: Request) -> JSONResponse:
    task_id = int(request.path_params["task_id"])
    deleted = db_delete_task(task_id)
    if not deleted:
        return JSONResponse({"error": "Task not found."}, status_code=404)
    return JSONResponse({"deleted": True, "id": task_id})


async def progress_get(request: Request) -> JSONResponse:
    scores = db_get_scores()
    total_quizzes = len(scores)
    if total_quizzes:
        avg = round(sum(s["percentage"] for s in scores) / total_quizzes, 1)
        best = round(max(s["percentage"] for s in scores), 1)
        latest = round(scores[-1]["percentage"], 1)
    else:
        avg = best = latest = 0.0

    return JSONResponse(
        {
            "total_quizzes": total_quizzes,
            "average_score": avg,
            "best_score": best,
            "latest_score": latest,
            "scores": scores,
        }
    )


async def not_found_api(request: Request) -> Response:
    return JSONResponse({"error": "API endpoint not found."}, status_code=404)


# ==================================================
# APPLICATION SETUP
# ==================================================

init_db()

routes = [
    Route("/api/health", health, methods=["GET"]),
    Route("/api/overview", overview, methods=["GET"]),
    Route("/api/document", get_document, methods=["GET"]),
    Route("/api/document/upload", upload_document, methods=["POST"]),
    Route("/api/document/sample", load_sample_notes, methods=["POST"]),
    Route("/api/document", delete_document, methods=["DELETE"]),
    Route("/api/chat", chat_ask, methods=["POST"]),
    Route("/api/chat/history", chat_history_get, methods=["GET"]),
    Route("/api/chat/history", chat_history_clear, methods=["DELETE"]),
    Route("/api/summary", summary_get, methods=["GET"]),
    Route("/api/summary", summary_generate, methods=["POST"]),
    Route("/api/quiz/generate", quiz_generate, methods=["POST"]),
    Route("/api/quiz/submit", quiz_submit, methods=["POST"]),
    Route("/api/flashcards", flashcards_get, methods=["GET"]),
    Route("/api/flashcards/generate", flashcards_generate, methods=["POST"]),
    Route("/api/tasks", tasks_list, methods=["GET"]),
    Route("/api/tasks", tasks_create, methods=["POST"]),
    Route("/api/tasks/{task_id:int}", tasks_update, methods=["PATCH"]),
    Route("/api/tasks/{task_id:int}", tasks_delete, methods=["DELETE"]),
    Route("/api/progress", progress_get, methods=["GET"]),
    Route("/api/{rest:path}", not_found_api, methods=["GET", "POST", "PUT", "PATCH", "DELETE"]),
]

_static_dir = FRONTEND_DIST_DIR if FRONTEND_DIST_DIR.exists() else None
if _static_dir is not None:
    routes.append(
        Mount("/", app=StaticFiles(directory=str(_static_dir), html=True), name="frontend")
    )

middleware = [
    Middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS or ["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
]

app = Starlette(debug=False, routes=routes, middleware=middleware)

if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    print(f"StudySphere API starting on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")
