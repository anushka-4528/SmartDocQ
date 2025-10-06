# from flask import Flask, request, jsonify
# from flask_cors import CORS
# from flask_bcrypt import Bcrypt
# import os
# from dotenv import load_dotenv
# import jwt
# from datetime import datetime, timedelta, timezone
# from functools import wraps
# from flask import send_from_directory
# # --- Google Auth & DB Imports ---
# from google.oauth2 import id_token
# from google.auth.transport import requests
# from sqlalchemy.orm import Session
# import models
# import database

# # --- Your other imports ---
# import google.generativeai as genai
# from prompts import build_prompt, parse_llm_json

# # This command creates your tables in the database if they don't exist
# models.Base.metadata.create_all(bind=database.engine)

# # =========================================================
# # Config
# # =========================================================
# load_dotenv()
# app = Flask(__name__)
# UPLOAD_FOLDER = 'uploads'
# app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
# os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# app.config['SECRET_KEY'] = 'your-super-secret-key-that-no-one-knows'
# bcrypt = Bcrypt(app)
# CORS(app)

# # --- AI Config ---
# GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
# genai.configure(api_key=GOOGLE_API_KEY)
# MODEL_NAME = os.getenv("MODEL_NAME", "gemini-1.5-flash")
# TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))

# # =========================================================
# # Dependency to get a DB session for each request
# # =========================================================
# def get_db():
#     db = database.SessionLocal()
#     try:
#         yield db
#     finally:
#         db.close()

# # =========================================================
# # Authentication Decorator
# # =========================================================
# def token_required(f):
#     @wraps(f)
#     def decorated(*args, **kwargs):
#         token = None
#         if 'Authorization' in request.headers:
#             token = request.headers['Authorization'].split(" ")[1]
        
#         if not token:
#             return jsonify({'message': 'Token is missing!'}), 401
        
#         try:
#             data = jwt.decode(token, app.config['SECRET_KEY'], algorithms=["HS256"])
#             db: Session = next(get_db())
#             current_user = db.query(models.User).filter_by(email=data['email']).first()
#             if not current_user:
#                  return jsonify({'message': 'User not found!'}), 401
#         except Exception as e:
#             return jsonify({'message': 'Token is invalid!', 'error': str(e)}), 401
        
#         # Pass the user object to the decorated function
#         return f(current_user, *args, **kwargs)
#     return decorated

# # =========================================================
# # Routes
# # =========================================================

# # @app.post('/api/register')
# # def register():
# #     db: Session = next(get_db())
# #     data = request.get_json()
    
# #     try:
# #         if not data or not data.get('email') or not data.get('password'):
# #             return jsonify({'message': 'Missing data'}), 400

# #         db_user = db.query(models.User).filter(models.User.email == data['email']).first()
# #         if db_user:
# #             return jsonify({'message': 'User already exists!'}), 409

# #         hashed_password = bcrypt.generate_password_hash(data['password']).decode('utf-8')
# #         new_user = models.User(
# #             name=data.get('name'),
# #             email=data['email'],
# #             hashed_password=hashed_password
# #         )
        
# #         db.add(new_user)
# #         db.commit()
# #         db.refresh(new_user)
        
# #         return jsonify({'message': 'Registered successfully!'}), 201
# #     except Exception as e:
# #         db.rollback()
# #         print(f"ERROR in /api/register: {e}")
# #         return jsonify({'message': 'Server error during registration'}), 500

# # @app.post('/api/register')
# # def register():
# #     db: Session = next(get_db())
# #     data = request.get_json()
# #     print(f"--- REGISTER: Received data: {data} ---")

# #     try:
# #         # ... validation checks ...

# #         hashed_password = bcrypt.generate_password_hash(data['password']).decode('utf-8')
# #         new_user = models.User(
# #             name=data.get('name'),
# #             email=data['email'],
# #             hashed_password=hashed_password
# #         )
        
# #         print(f"--- REGISTER: Adding new user {new_user.email} to session... ---")
# #         db.add(new_user)
        
# #         print("--- REGISTER: Committing to database... ---")
# #         db.commit()
        
# #         db.refresh(new_user)
# #         print(f"--- REGISTER: User {new_user.email} committed successfully. ---")
        
# #         return jsonify({'message': 'Registered successfully!'}), 201
            
# #     except Exception as e:
# #         db.rollback()
# #         # This will print the exact database error to your terminal
# #         print(f"--- REGISTER: DATABASE ERROR: {e} ---") 
# #         return jsonify({'message': 'Server error during registration'}), 500
# # In backend/app.py

# @app.post('/api/register')
# def register():
#     db: Session = next(get_db())
#     data = request.get_json()
#     print(f"--- REGISTER: Received data: {data} ---")

#     try:
#         if not data or not data.get('email') or not data.get('password'):
#             return jsonify({'message': 'Missing data'}), 400

#         db_user = db.query(models.User).filter(models.User.email == data['email']).first()
#         if db_user:
#             return jsonify({'message': 'User already exists!'}), 409

#         hashed_password = bcrypt.generate_password_hash(data['password']).decode('utf-8')
#         new_user = models.User(
#             name=data.get('name'),
#             email=data['email'],
#             hashed_password=hashed_password
#         )

#         print(f"--- REGISTER: Adding new user {new_user.email} to session... ---")
#         db.add(new_user)

#         print("--- REGISTER: Committing to database... ---")
#         db.commit()

#         db.refresh(new_user)
#         print(f"--- REGISTER: User {new_user.email} committed successfully. ---")

#         return jsonify({'message': 'Registered successfully!'}), 201

#     except Exception as e:
#         db.rollback()
#         # This will print the exact database error to your terminal
#         print(f"--- REGISTER: DATABASE ERROR: {e} ---") 
#         return jsonify({'message': 'Server error during registration'}), 500
#     finally:
#         db.close() # CRITICAL: Ensure the session is closed

# @app.post('/api/google-login')
# def google_login():
#     db: Session = next(get_db())
#     data = request.get_json()
#     token_from_frontend = data.get('credential')
    
#     try:
#         idinfo = id_token.verify_oauth2_token(
#             token_from_frontend, 
#             requests.Request(), 
#             os.getenv("VITE_GOOGLE_CLIENT_ID")
#         )
#         email = idinfo['email']
#         name = idinfo['name']
        
#         user = db.query(models.User).filter(models.User.email == email).first()
#         if not user:
#             print(f"--- GOOGLE: Creating new user {email} ---")
#             user = models.User(name=name, email=email, hashed_password=None)
#             db.add(user)
#             db.commit()
#             db.refresh(user)
#             print(f"--- GOOGLE: User {email} committed successfully ---")

#         # ... create and return JWT ...
        
#     except Exception as e:
#         db.rollback()
#         print(f"--- GOOGLE: DATABASE ERROR: {e} ---")
#         return jsonify({'message': 'Invalid Google token!'}), 401

# @app.post('/api/login')
# def login():
#     db: Session = next(get_db())
#     data = request.get_json()
    
#     user = db.query(models.User).filter(models.User.email == data['email']).first()

#     if not user or not user.hashed_password or not bcrypt.check_password_hash(user.hashed_password, data['password']):
#         return jsonify({'message': 'Invalid credentials!'}), 401
    
#     token = jwt.encode({
#         'email': user.email, 
#         'role': user.role,
#         'exp': datetime.now(timezone.utc) + timedelta(hours=24)
#     }, app.config['SECRET_KEY'], algorithm="HS256")

#     return jsonify({'token': token})

# # @app.post('/api/google-login')
# # def google_login():
# #     db: Session = next(get_db())
# #     data = request.get_json()
# #     token_from_frontend = data.get('credential')
    
# #     try:
# #         idinfo = id_token.verify_oauth2_token(
# #             token_from_frontend, 
# #             requests.Request(), 
# #             os.getenv("VITE_GOOGLE_CLIENT_ID")
# #         )
        
# #         email = idinfo['email']
# #         name = idinfo['name']
        
# #         user = db.query(models.User).filter(models.User.email == email).first()
# #         if not user:
# #             user = models.User(name=name, email=email, hashed_password=None, role='student')
# #             db.add(user)
# #             db.commit()
# #             db.refresh(user)

# #         app_token = jwt.encode({
# #             'email': user.email,
# #             'role': user.role,
# #             'exp': datetime.now(timezone.utc) + timedelta(hours=24)
# #         }, app.config['SECRET_KEY'], algorithm="HS256")
        
# #         return jsonify({'token': app_token})
# #     except ValueError as e:
# #         print(f"ERROR in /api/google-login: {e}")
# #         return jsonify({'message': 'Invalid Google token!'}), 401

# # In backend/app.py

# @app.post('/api/ask')
# @token_required
# def ask_question(current_user):
#     db: Session = next(get_db())
#     data = request.get_json()
#     doc_id = data.get('doc_id')
#     question_text = data.get('question')

#     # 1. Save the user's question to the database
#     user_message = models.Message(role='user', content=question_text, document_id=doc_id)
#     db.add(user_message)
#     db.commit()

#     # 2. Get the document context and call the AI
#     document = db.query(models.Document).filter(models.Document.id == doc_id).first()
#     # ... logic to call Gemini API using document.text ...
#     ai_answer = "This is the AI's response." # Placeholder

#     # 3. Save the AI's answer to the database
#     assistant_message = models.Message(role='assistant', content=ai_answer, document_id=doc_id)
#     db.add(assistant_message)
#     db.commit()
    
#     return jsonify({"answer": ai_answer})
# # In backend/app.py
# # You will need to add your text extraction helper functions back to the backend

# @app.post('/api/documents')
# @token_required
# def upload_and_process_document(current_user):
#     db: Session = next(get_db())
#     if 'file' not in request.files:
#         return jsonify({"error": "No file part"}), 400
    
#     file = request.files['file']
#     # You would use a secure filename and save the file
#     # Then extract the text using your helper functions (like in your old app.py)
#     extracted_text = "..." # Placeholder for extracted text

#     new_document = models.Document(
#         text=extracted_text,
#         filename=file.filename,
#         # Associate with the user if you add a user_id to the Document model
#     )
#     db.add(new_document)
#     db.commit()
#     db.refresh(new_document)
    
#     return jsonify({"message": "Document processed", "doc_id": new_document.id})
# # In backend/app.py

# @app.get('/api/documents/<int:doc_id>')
# @token_required
# def get_document_details(current_user, doc_id):
#     db: Session = next(get_db())
    
#     document = db.query(models.Document).filter(models.Document.id == doc_id).first()
#     if not document:
#         return jsonify({"error": "Document not found"}), 404
        
#     # Query for all messages related to this document
#     messages = db.query(models.Message).filter(models.Message.document_id == doc_id).all()
    
#     return jsonify({
#         "text": document.text,
#         "conversation": [{"role": msg.role, "content": msg.content} for msg in messages]
#     })

# # =========================================================
# # Server Execution
# # =========================================================
# if __name__ == '__main__':
#     app.run(host="0.0.0.0", port=5001, debug=True)

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from flask_bcrypt import Bcrypt
import os
import uuid
from dotenv import load_dotenv
import jwt
from datetime import datetime, timedelta, timezone
from functools import wraps
from werkzeug.utils import secure_filename # Add this import
# --- Google Auth & DB Imports ---
from google.oauth2 import id_token
from google.auth.transport import requests
from sqlalchemy.orm import Session
import models
import database
from flask import send_from_directory
# --- Text Extraction & AI Imports ---
import google.generativeai as genai
from prompts import build_prompt, parse_llm_json
import fitz # PyMuPDF
import docx
from PIL import Image
import pytesseract
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os
import logging
# This command creates your tables in the database if they don't exist
models.Base.metadata.create_all(bind=database.engine)

# =========================================================
# Config
# =========================================================
load_dotenv()
app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv("SECRET_KEY", "a_default_secret_key")

app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
CORS(app, resources={r"/api/*": {"origins": ["http://localhost:5173", "http://127.0.0.1:5173"]}}, supports_credentials=True)
CORS(app, resources={r"/uploads/*": {"origins": "*"}})


# logging so exceptions show clearly in console
logging.basicConfig(level=logging.DEBUG)
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
bcrypt = Bcrypt(app)
CORS(app)

# --- AI Config ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=GOOGLE_API_KEY)
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-1.5-flash")

# =========================================================
# Dependency to get a DB session for each request
# =========================================================
def get_db():
    db = database.SessionLocal()
    try:
        yield db
    finally:
        db.close()

# =========================================================
# Authentication Decorator
# =========================================================
def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = None
        if 'Authorization' in request.headers:
            token = request.headers['Authorization'].split(" ")[1]
        if not token:
            return jsonify({'message': 'Token is missing!'}), 401
        try:
            data = jwt.decode(token, app.config['SECRET_KEY'], algorithms=["HS256"])
            db: Session = next(get_db())
            current_user = db.query(models.User).filter_by(email=data['email']).first()
            if not current_user:
                 return jsonify({'message': 'User not found!'}), 401
        except Exception as e:
            return jsonify({'message': 'Token is invalid!', 'error': str(e)}), 401
        return f(current_user, *args, **kwargs)
    return decorated

# =========================================================
# Text Extraction Helpers
# =========================================================
def extract_text_from_pdf(filepath):
    text = ""
    with fitz.open(filepath) as doc:
        for page in doc:
            page_text = page.get_text()
            if not page_text.strip():
                pix = page.get_pixmap()
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                page_text = pytesseract.image_to_string(img)
            text += page_text + "\n"
    return text

def extract_text_from_docx(filepath):
    doc = docx.Document(filepath)
    return "\n".join([p.text for p in doc.paragraphs])

# =========================================================
# Routes
# =========================================================

@app.post('/api/register')
def register():
    db: Session = next(get_db())
    data = request.get_json()
    try:
        db_user = db.query(models.User).filter(models.User.email == data['email']).first()
        if db_user:
            return jsonify({'message': 'User already exists!'}), 409
        hashed_password = bcrypt.generate_password_hash(data['password']).decode('utf-8')
        new_user = models.User(name=data.get('name'), email=data['email'], hashed_password=hashed_password)
        db.add(new_user)
        db.commit()
        db.refresh(new_user)
        return jsonify({'message': 'Registered successfully!'}), 201
    except Exception as e:
        db.rollback()
        return jsonify({'message': 'Server error during registration', 'error': str(e)}), 500
    finally:
        db.close()

@app.post('/api/login')
def login():
    db: Session = next(get_db())
    data = request.get_json()
    try:
        user = db.query(models.User).filter(models.User.email == data['email']).first()
        if not user or not user.hashed_password or not bcrypt.check_password_hash(user.hashed_password, data['password']):
            return jsonify({'message': 'Invalid credentials!'}), 401
        token = jwt.encode(
    {'email': user.email, 'exp': datetime.now(timezone.utc) + timedelta(hours=24)},
    app.config['SECRET_KEY'],
    algorithm="HS256"
)

        return jsonify({'token': token})
    finally:
        db.close()

@app.post('/api/google-login')
def google_login():
    db: Session = next(get_db())
    data = request.get_json()
    token_from_frontend = data.get('credential')
    try:
        idinfo = id_token.verify_oauth2_token(token_from_frontend, requests.Request(), os.getenv("VITE_GOOGLE_CLIENT_ID"))
        email = idinfo['email']
        name = idinfo['name']
        user = db.query(models.User).filter(models.User.email == email).first()
        if not user:
            user = models.User(name=name, email=email, hashed_password=None)
            db.add(user)
            db.commit()
            db.refresh(user)
        app_token = jwt.encode(
    {'email': user.email, 'exp': datetime.now(timezone.utc) + timedelta(hours=24)},
    app.config['SECRET_KEY'],
    algorithm="HS256"
)

        return jsonify({'token': app_token})
    except Exception as e:
        db.rollback()
        return jsonify({'message': 'Google Sign-In failed.', 'error': str(e)}), 401
    finally:
        db.close()

# @app.post('/api/documents')
# @token_required
# def upload_and_process_document(current_user):
#     db: Session = next(get_db())
#     if 'file' not in request.files:
#         return jsonify({"error": "No file part"}), 400
    
#     file = request.files['file']
#     filename = file.filename
#     filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
#     file.save(filepath)
    
#     try:
#         extracted_text = ""
#         ext = os.path.splitext(filename)[1].lower()
#         if ext == '.pdf':
#             extracted_text = extract_text_from_pdf(filepath)
#         elif ext == '.docx':
#             extracted_text = extract_text_from_docx(filepath)
#         elif ext == '.txt':
#             with open(filepath, 'r') as f:
#                 extracted_text = f.read()

#         new_document = models.Document(filename=filename, text=extracted_text)
#         db.add(new_document)
#         db.commit()
#         db.refresh(new_document)
        
#         return jsonify({"message": "Document processed successfully", "doc_id": new_document.id})
#     except Exception as e:
#         db.rollback()
#         return jsonify({'message': 'Error processing document', 'error': str(e)}), 500
#     finally:
#         db.close()
@app.post('/api/documents')
@token_required
def upload_and_process_document(current_user):
    db: Session = next(get_db())
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file part"}), 400

        file = request.files['file']
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        # save securely
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        app.logger.info(f"Saved uploaded file to {filepath}")

        # extract text
        extracted_text = ""
        ext = os.path.splitext(filename)[1].lower()
        if ext == '.pdf':
            extracted_text = extract_text_from_pdf(filepath)
        elif ext == '.docx':
            extracted_text = extract_text_from_docx(filepath)
        elif ext == '.txt':
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                extracted_text = f.read()

        # create DB document — include user_id if your model expects it
        # adjust field names if your models.Document has different column names
        new_document = models.Document(
            filename=filename,
            text=extracted_text,
            user_id=getattr(current_user, "id", None)  # safe assignment
        )
        db.add(new_document)
        db.commit()
        db.refresh(new_document)

        # return the db id as doc_id (frontend expects "doc_id")
        return jsonify({"message": "Document processed successfully", "doc_id": new_document.id}), 200

    except Exception as e:
        db.rollback()
        app.logger.exception("Error in upload_and_process_document")
        return jsonify({'message': 'Error processing document', 'error': str(e)}), 500
    finally:
        db.close()


@app.get('/api/documents/<int:doc_id>')
@token_required
def get_document_details(current_user, doc_id):
    db: Session = next(get_db())
    try:
        document = db.query(models.Document).filter(models.Document.id == doc_id).first()
        if not document:
            return jsonify({"error": "Document not found"}), 404
        
        messages = db.query(models.Message).filter(models.Message.document_id == doc_id).order_by(models.Message.created_at.asc()).all()
        
        return jsonify({
            "filename": document.filename,
            "text": document.text,
            "conversation": [{"role": msg.role, "content": msg.content, "time": msg.created_at.strftime("%H:%M")} for msg in messages]
        })
    finally:
        db.close()

# @app.get('/uploads/<filename>')
# def uploaded_file(filename):
#     return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.post('/api/ask')
@token_required
def ask_question(current_user):
    db: Session = next(get_db())
    data = request.get_json()
    doc_id = data.get('doc_id')
    question = data.get('question', '').strip()
    
    try:
        user_message = models.Message(role='user', content=question, document_id=doc_id)
        db.add(user_message)
        db.commit()

        document = db.query(models.Document).filter(models.Document.id == doc_id).first()
        if not document:
            return jsonify({"error": "Document context not found"}), 404

        prompt = build_prompt(context=document.text, question=question)
        model = genai.GenerativeModel(MODEL_NAME)
        response = model.generate_content(prompt)
        parsed = parse_llm_json(getattr(response, "text", ""))
        
        assistant_message = models.Message(role='assistant', content=parsed['answer'], document_id=doc_id)
        db.add(assistant_message)
        db.commit()

        return jsonify(parsed), 200
    except Exception as e:
        db.rollback()
        return jsonify({"error": f"Failed to get response: {str(e)}"}), 500
    finally:
        db.close()
@app.route('/uploads/<path:filename>')
def serve_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5001, debug=True)