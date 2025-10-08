# backend/app.py
from __future__ import annotations
import os
import time
import logging
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path
from urllib.parse import urlparse

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from flask_bcrypt import Bcrypt
from werkzeug.utils import secure_filename

from dotenv import load_dotenv
from sqlalchemy.orm import Session
from sqlalchemy import func

# Google Login deps
from google.oauth2 import id_token
from google.auth.transport import requests as g_requests

# Local modules
import models
import database

# Optional text extraction deps
import fitz  # PyMuPDF
import docx
from PIL import Image
import pytesseract

# New deps for URL importing
import requests
from bs4 import BeautifulSoup

# ---- Load env early ----
load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

# ---- App setup ----
app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "dev-secret")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# CORS
CORS(app, resources={
    r"/api/*": {"origins": ["http://localhost:5173", "http://127.0.0.1:5173"]},
    r"/uploads/*": {"origins": "*"},
}, supports_credentials=True)

logging.basicConfig(level=logging.DEBUG)
bcrypt = Bcrypt(app)

# ---- DB: ensure tables exist ----
models.Base.metadata.create_all(bind=database.engine)

# ---- AI toggles / config ----
AI_ENABLED = os.getenv("AI_ENABLED", "true").lower() == "true"
TESTING_MODE_ON_RATE_LIMIT = os.getenv("TESTING_MODE_ON_RATE_LIMIT", "true").lower() == "true"
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-1.5-flash")
try:
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
except Exception:
    TEMPERATURE = 0.2

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Import google.generativeai only if enabled+key present
genai = None
if AI_ENABLED and GOOGLE_API_KEY:
    try:
        import google.generativeai as genai  # type: ignore
        genai.configure(api_key=GOOGLE_API_KEY)
        app.logger.info(f"AI is ENABLED. Using model: {MODEL_NAME}")
    except Exception as e:
        app.logger.error(f"Failed to init Google Generative AI SDK: {e}")
        genai = None
else:
    app.logger.info("AI is DISABLED (no calls will be made).")

# =========================
# Utilities
# =========================
def get_db():
    db = database.SessionLocal()
    try:
        yield db
    finally:
        db.close()

def jwt_encode(payload: dict, secret: str) -> str:
    import jwt  # PyJWT
    return jwt.encode(payload, secret, algorithm="HS256")

def jwt_decode(token: str, secret: str) -> dict:
    import jwt  # PyJWT
    return jwt.decode(token, secret, algorithms=["HS256"])

def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = None
        if "Authorization" in request.headers:
            parts = request.headers["Authorization"].split(" ")
            if len(parts) == 2 and parts[0].lower() == "bearer":
                token = parts[1]

        if not token:
            return jsonify({"message": "Token is missing!"}), 401

        try:
            data = jwt_decode(token, app.config["SECRET_KEY"])
            db: Session = next(get_db())
            current_user = db.query(models.User).filter_by(email=data["email"]).first()
            if not current_user:
                return jsonify({"message": "User not found!"}), 401
        except Exception as e:
            return jsonify({"message": "Token is invalid!", "error": str(e)}), 401

        return f(current_user, *args, **kwargs)
    return decorated

def extract_text_from_pdf(filepath: str) -> str:
    """Extract text from PDF; OCR each page if needed."""
    text = ""
    with fitz.open(filepath) as doc:
        for page in doc:
            page_text = page.get_text()
            if not page_text.strip():
                # page looks like a scan -> OCR the rendered image
                pix = page.get_pixmap()
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                page_text = pytesseract.image_to_string(img)
            text += page_text + "\n"
    return text

def extract_text_from_docx(filepath: str) -> str:
    d = docx.Document(filepath)
    return "\n".join(p.text for p in d.paragraphs)

def extract_text_from_image(filepath: str) -> str:
    img = Image.open(filepath).convert("RGB")
    return pytesseract.image_to_string(img)

def extract_text_from_url(url: str) -> str:
    """Fetch HTML and return readable text (basic boilerplate removal)."""
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [ln.strip() for ln in text.splitlines()]
    chunks = [ln for ln in lines if ln]
    return "\n".join(chunks)

def safe_answer_mock(reason: str) -> dict:
    return {
        "answer": f"(mock) AI disabled or unavailable: {reason}",
        "_used_model": None,
        "_mode": "mock"
    }

# =========================
# Auth Routes
# =========================
@app.post("/api/register")
def register():
    db: Session = next(get_db())
    data = request.get_json() or {}
    try:
        email = (data.get("email") or "").strip().lower()
        password = data.get("password") or ""
        name = data.get("name") or None

        if not email or not password:
            return jsonify({"message": "Missing data"}), 400

        if db.query(models.User).filter(models.User.email == email).first():
            return jsonify({"message": "User already exists!"}), 409

        hashed_password = bcrypt.generate_password_hash(password).decode("utf-8")
        new_user = models.User(name=name, email=email, hashed_password=hashed_password)
        db.add(new_user)
        db.commit()
        db.refresh(new_user)
        return jsonify({"message": "Registered successfully!"}), 201
    except Exception as e:
        db.rollback()
        app.logger.exception("Error in /api/register")
        return jsonify({"message": "Server error during registration", "error": str(e)}), 500
    finally:
        db.close()

@app.post("/api/login")
def login():
    db: Session = next(get_db())
    data = request.get_json() or {}
    try:
        email = (data.get("email") or "").strip().lower()
        password = data.get("password") or ""
        user = db.query(models.User).filter(models.User.email == email).first()

        if not user or not user.hashed_password or not bcrypt.check_password_hash(user.hashed_password, password):
            return jsonify({"message": "Invalid credentials!"}), 401

        token = jwt_encode(
            {"email": user.email, "exp": datetime.now(timezone.utc) + timedelta(hours=24)},
            app.config["SECRET_KEY"],
        )
        return jsonify({"token": token})
    finally:
        db.close()

@app.post("/api/google-login")
def google_login():
    db: Session = next(get_db())
    data = request.get_json() or {}
    token_from_frontend = data.get("credential")
    try:
        info = id_token.verify_oauth2_token(
            token_from_frontend,
            g_requests.Request(),
            os.getenv("VITE_GOOGLE_CLIENT_ID"),
        )
        email = info["email"].lower()
        name = info.get("name")

        user = db.query(models.User).filter(models.User.email == email).first()
        if not user:
            user = models.User(name=name, email=email, hashed_password=None)
            db.add(user)
            db.commit()
            db.refresh(user)

        app_token = jwt_encode(
            {"email": user.email, "exp": datetime.now(timezone.utc) + timedelta(hours=24)},
            app.config["SECRET_KEY"],
        )
        return jsonify({"token": app_token})
    except Exception as e:
        db.rollback()
        app.logger.exception("Error in /api/google-login")
        return jsonify({"message": "Google Sign-In failed.", "error": str(e)}), 401
    finally:
        db.close()

# =========================
# Document Routes
# =========================
@app.post("/api/documents")
@token_required
def upload_and_process_document(current_user):
    """
    Accepts either:
      - multipart/form-data with 'file' (pdf/docx/txt/png/jpg/jpeg/tiff/bmp/webp)
      - application/json with { "url": "https://..." } to import a web page
      - application/json with { "note": "..." } to save a note
    """
    db: Session = next(get_db())
    try:
        # ---- 1) FILE UPLOAD PATH (multipart/form-data) ----
        if "file" in request.files:
            file = request.files["file"]
            if not file or file.filename.strip() == "":
                return jsonify({"error": "No file selected"}), 400

            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)
            app.logger.info(f"Saved uploaded file to {filepath}")

            extracted_text = ""
            ext = os.path.splitext(filename)[1].lower()
            if ext == ".pdf":
                extracted_text = extract_text_from_pdf(filepath)
            elif ext == ".docx":
                extracted_text = extract_text_from_docx(filepath)
            elif ext == ".txt":
                with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                    extracted_text = f.read()
            elif ext in [".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"]:
                extracted_text = extract_text_from_image(filepath)
            else:
                return jsonify({"error": f"Unsupported file type: {ext}"}), 400

            new_document = models.Document(
                filename=filename,
                text=extracted_text,
                user_id=getattr(current_user, "id", None),
            )
            db.add(new_document)
            db.commit()
            db.refresh(new_document)
            return jsonify({"message": "Document processed successfully", "doc_id": new_document.id}), 200

        # ---- 2) JSON PATH (application/json) ----
        if request.is_json:
            data = request.get_json() or {}
            url = (data.get("url") or "").strip()
            note = data.get("note")

            if url:
                try:
                    parsed = urlparse(url)
                    if not parsed.scheme or not parsed.netloc:
                        return jsonify({"error": "Invalid URL"}), 400
                    text = extract_text_from_url(url)
                    filename = f"web_{parsed.netloc}.txt"
                    new_document = models.Document(
                        filename=filename,
                        text=text,
                        user_id=getattr(current_user, "id", None),
                    )
                    db.add(new_document)
                    db.commit()
                    db.refresh(new_document)
                    return jsonify({"message": "Web page imported", "doc_id": new_document.id}), 200
                except Exception as e:
                    db.rollback()
                    return jsonify({"error": f"Failed to fetch URL: {str(e)}"}), 500

            if isinstance(note, str) and note.strip():
                filename = f"note_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                new_document = models.Document(
                    filename=filename,
                    text=note.strip(),
                    user_id=getattr(current_user, "id", None),
                )
                db.add(new_document)
                db.commit()
                db.refresh(new_document)
                return jsonify({"message": "Note saved", "doc_id": new_document.id}), 200

            return jsonify({"error": "Provide either 'file', 'url', or 'note'"}), 400

        # ---- 3) No file and not JSON ----
        return jsonify({"error": "No file part and no JSON body"}), 400

    except Exception as e:
        db.rollback()
        app.logger.exception("Error in upload_and_process_document")
        return jsonify({"message": "Error processing document", "error": str(e)}), 500
    finally:
        db.close()

@app.get("/api/documents/<int:doc_id>")
@token_required
def get_document_details(current_user, doc_id: int):
    db: Session = next(get_db())
    try:
        document = db.query(models.Document).filter(models.Document.id == doc_id).first()
        if not document:
            return jsonify({"error": "Document not found"}), 404

        messages = (
            db.query(models.Message)
            .filter(models.Message.document_id == doc_id)
            .order_by(models.Message.created_at.asc())
            .all()
        )

        # include message_id so the frontend can show thumbs on history too
        return jsonify({
            "filename": document.filename,
            "text": document.text,
            "conversation": [
                {
                    "id": m.id,
                    "message_id": m.id if m.role == "assistant" else None,
                    "role": m.role,
                    "content": m.content,
                    "time": m.created_at.strftime("%H:%M") if getattr(m, "created_at", None) else None
                } for m in messages
            ],
        })
    finally:
        db.close()

@app.get("/api/documents")
@token_required
def list_documents(current_user):
    db: Session = next(get_db())
    try:
        q = db.query(models.Document)
        if hasattr(models.Document, "user_id") and getattr(current_user, "id", None):
            q = q.filter(models.Document.user_id == current_user.id)
        docs = q.order_by(models.Document.created_at.desc()).all()
        return jsonify([
            {
                "id": d.id,
                "filename": d.filename,
                "created_at": d.created_at.isoformat() if getattr(d, "created_at", None) else None,
                "text": (d.text or "")[:300],
            } for d in docs
        ])
    finally:
        db.close()

@app.delete("/api/documents/<int:doc_id>")
@token_required
def delete_document(current_user, doc_id: int):
    db: Session = next(get_db())
    try:
        document = db.query(models.Document).filter(models.Document.id == doc_id).first()
        if not document:
            return jsonify({"error": "Document not found"}), 404

        if hasattr(models.Document, "user_id") and getattr(current_user, "id", None):
            if document.user_id != current_user.id:
                return jsonify({"error": "Not authorized to delete this document"}), 403

        try:
            if document.filename:
                path = os.path.join(app.config["UPLOAD_FOLDER"], document.filename)
                if os.path.exists(path):
                    os.remove(path)
        except Exception:
            pass

        db.delete(document)
        db.commit()
        return jsonify({"message": "Document deleted"}), 200
    except Exception as e:
        db.rollback()
        return jsonify({"error": f"Failed to delete document: {str(e)}"}), 500
    finally:
        db.close()

@app.route("/uploads/<path:filename>")
def serve_file(filename: str):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

# =========================
# Feedback Routes (match your Feedback model: message_id, rating, note)
# =========================
@app.post("/api/feedback")
@token_required
def create_feedback(current_user):
    """
    Body: { "message_id": number, "rating": "up" | "down", "note"?: string }
    Creates a feedback row (no per-user uniqueness; matches your Feedback schema).
    """
    db: Session = next(get_db())
    data = request.get_json() or {}
    try:
        message_id = data.get("message_id")
        rating = (data.get("rating") or "").lower()
        note = data.get("note")

        try:
            message_id = int(message_id)
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid message_id"}), 400

        if rating not in ("up", "down"):
            return jsonify({"error": "rating must be 'up' or 'down'"}), 400

        # Ensure message exists
        msg = db.query(models.Message).filter(models.Message.id == message_id).first()
        if not msg:
            return jsonify({"error": "Message not found"}), 404

        fb = models.Feedback(message_id=message_id, rating=rating, note=note)
        db.add(fb)
        db.commit()
        db.refresh(fb)

        return jsonify({
            "message": "Feedback saved",
            "feedback": {
                "id": fb.id,
                "message_id": fb.message_id,
                "rating": fb.rating,
                "note": fb.note
            }
        }), 200
    except Exception as e:
        db.rollback()
        return jsonify({"error": f"Failed to save feedback: {str(e)}"}), 500
    finally:
        db.close()

@app.get("/api/feedback/<int:message_id>")
@token_required
def get_feedback_summary(current_user, message_id: int):
    """
    Returns counts for a message_id.
    """
    db: Session = next(get_db())
    try:
        if not db.query(models.Message.id).filter(models.Message.id == message_id).first():
            return jsonify({"error": "Message not found"}), 404

        up_count = db.query(func.count(models.Feedback.id)).filter(
            models.Feedback.message_id == message_id,
            models.Feedback.rating == "up"
        ).scalar() or 0

        down_count = db.query(func.count(models.Feedback.id)).filter(
            models.Feedback.message_id == message_id,
            models.Feedback.rating == "down"
        ).scalar() or 0

        return jsonify({
            "message_id": message_id,
            "counts": {"up": up_count, "down": down_count}
        }), 200
    finally:
        db.close()

# =========================
# Q&A Route (Gemini guarded)
# =========================
@app.post("/api/ask")
@token_required
def ask_question(current_user):
    db: Session = next(get_db())
    data = request.get_json() or {}

    # guard: doc id format
    raw_doc_id = data.get("doc_id")
    try:
        doc_id = int(raw_doc_id)
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid doc_id; must be an integer."}), 400

    # guard: non-empty question
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Empty question"}), 400

    # optional header to force mock path from frontend
    force_mock = request.headers.get("x-ai-mock", "").lower() == "true"

    try:
        # Save user message
        user_msg = models.Message(role="user", content=question, document_id=doc_id)
        db.add(user_msg)
        db.commit()

        # Fetch context
        document = db.query(models.Document).filter(models.Document.id == doc_id).first()
        if not document:
            return jsonify({"error": "Document context not found"}), 404

        # If AI disabled or no SDK, return mock immediately — include message_id
        if force_mock or (not AI_ENABLED) or (genai is None):
            payload = safe_answer_mock("AI disabled or not initialized")
            assistant_msg = models.Message(
                role="assistant", content=payload["answer"], document_id=doc_id
            )
            db.add(assistant_msg)
            db.commit()
            db.refresh(assistant_msg)
            payload["message_id"] = assistant_msg.id
            return jsonify(payload), 200

        # ---- Live Gemini AI ----
        from prompts import build_prompt, parse_llm_json
        safe_context = (document.text or "")[:6000]
        prompt = build_prompt(context=safe_context, question=question)
        model = genai.GenerativeModel(MODEL_NAME)

        response = model.generate_content(prompt, generation_config={"temperature": TEMPERATURE})
        response_text = getattr(response, "text", "") or ""

        try:
            parsed = parse_llm_json(response_text)
        except Exception:
            parsed = {"answer": response_text}

        assistant_msg = models.Message(
            role="assistant", content=parsed.get("answer") or "", document_id=doc_id
        )
        db.add(assistant_msg)
        db.commit()
        db.refresh(assistant_msg)

        parsed["_used_model"] = MODEL_NAME
        parsed["_mode"] = "live"
        parsed["message_id"] = assistant_msg.id
        return jsonify(parsed), 200

    except Exception as e:
        db.rollback()
        fail_text = f"Failed to get response: {str(e)}"
        assistant_msg = models.Message(
            role="assistant", content=fail_text, document_id=doc_id
        )
        db.add(assistant_msg)
        db.commit()
        db.refresh(assistant_msg)
        return jsonify({"error": fail_text, "message_id": assistant_msg.id}), 500

    finally:
        db.close()

# # ---------- AUTH UTILS ----------
# def get_db():
#     db = database.SessionLocal()
#     try:
#         yield db
#     finally:
#         db.close()

# def jwt_encode(payload: dict, secret: str) -> str:
#     import jwt
#     return jwt.encode(payload, secret, algorithm="HS256")

# def jwt_decode(token: str, secret: str) -> dict:
#     import jwt
#     return jwt.decode(token, secret, algorithms=["HS256"])

# def token_required(f):
#     from functools import wraps
#     @wraps(f)
#     def decorated(*args, **kwargs):
#         token = None
#         if "Authorization" in request.headers:
#             parts = request.headers["Authorization"].split(" ")
#             if len(parts) == 2 and parts[0].lower() == "bearer":
#                 token = parts[1]
#         if not token:
#             return jsonify({"message": "Token missing!"}), 401
#         try:
#             data = jwt_decode(token, app.config["SECRET_KEY"])
#             db: Session = next(get_db())
#             current_user = db.query(models.User).filter_by(email=data["email"]).first()
#             if not current_user:
#                 return jsonify({"message": "User not found"}), 401
#         except Exception as e:
#             return jsonify({"message": "Token invalid", "error": str(e)}), 401
#         return f(current_user, *args, **kwargs)
#     return decorated

# # ---------- UPLOAD ROUTE ----------
# @app.post("/api/documents")
# @token_required
# def upload_and_process_document(current_user):
#     db: Session = next(get_db())
#     try:
#         # 1️⃣ If file upload
#         if "file" in request.files:
#             file = request.files["file"]
#             if not file or file.filename.strip() == "":
#                 return jsonify({"error": "No file selected"}), 400
#             filename = secure_filename(file.filename)
#             filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
#             file.save(filepath)

#             ext = os.path.splitext(filename)[1].lower()
#             extracted_text = ""
#             if ext == ".pdf":
#                 extracted_text = extract_text_from_pdf(filepath)
#             elif ext == ".docx":
#                 extracted_text = extract_text_from_docx(filepath)
#             elif ext == ".txt":
#                 with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
#                     extracted_text = f.read()
#             elif ext in [".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"]:
#                 extracted_text = extract_text_from_image(filepath)
#             else:
#                 return jsonify({"error": f"Unsupported file type: {ext}"}), 400

#             doc = models.Document(filename=filename, text=extracted_text, user_id=current_user.id)
#             db.add(doc)
#             db.commit()
#             db.refresh(doc)
#             return jsonify({"message": "Document processed successfully", "doc_id": doc.id}), 200

#         # 2️⃣ If JSON input (URL or Note)
#         if request.is_json:
#             data = request.get_json() or {}
#             url = (data.get("url") or "").strip()
#             note = (data.get("note") or "").strip()

#             if url:
#                 parsed = urlparse(url)
#                 if not parsed.scheme or not parsed.netloc:
#                     return jsonify({"error": "Invalid URL"}), 400
#                 try:
#                     text = extract_text_from_url(url)
#                 except Exception as e:
#                     return jsonify({"error": f"Failed to fetch URL: {str(e)}"}), 500
#                 filename = f"web_{parsed.netloc}.txt"
#                 doc = models.Document(filename=filename, text=text, user_id=current_user.id)
#                 db.add(doc)
#                 db.commit()
#                 db.refresh(doc)
#                 return jsonify({"message": "Web page imported", "doc_id": doc.id}), 200

#             if note:
#                 filename = f"note_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
#                 doc = models.Document(filename=filename, text=note, user_id=current_user.id)
#                 db.add(doc)
#                 db.commit()
#                 db.refresh(doc)
#                 return jsonify({"message": "Note saved", "doc_id": doc.id}), 200

#             return jsonify({"error": "Provide either 'file', 'url', or 'note'"}), 400

#         # 3️⃣ Fallback if neither
#         return jsonify({"error": "No file or JSON provided"}), 400

#     except Exception as e:
#         db.rollback()
#         app.logger.exception("Error in upload_and_process_document")
#         return jsonify({"message": "Error processing document", "error": str(e)}), 500
#     finally:
#         db.close()

# -------------------------------
# (keep your feedback + ask_question routes exactly as in your current version)
# -------------------------------

if __name__ == "__main__":
    import jwt  # noqa: F401
    app.run(host="0.0.0.0", port=5001, debug=True)
