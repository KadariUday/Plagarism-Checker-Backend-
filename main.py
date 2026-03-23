from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from agents import run_agentic_pipeline
import uuid
import PyPDF2
from io import BytesIO

import os
import re
import asyncio
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

load_dotenv()

app = FastAPI(title="Smart Originality & Research Suite API")

raw_keys = os.getenv("GEMINI_API_KEYS", "")
if raw_keys:
    API_KEYS = [k.strip() for k in raw_keys.split(",") if k.strip()]
else:
    single_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    API_KEYS = [single_key] if single_key else [""]

current_key_idx = 0

class ToolRequest(BaseModel):
    text: str

allowed_origins = os.getenv("ALLOWED_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory store for MVP since database was removed
scan_results_store = {}

@app.get("/")
def read_root():
    return {"status": "ok", "message": "API Gateway Running (Stateless Mode)"}

def background_agent_task(document_id: str, filename: str, chunks: list):
    """Helper for kicking off the slow agentic loop in bg."""
    scan_results_store[document_id]["status"] = "processing"
    
    # Run pipeline
    pipeline_result = run_agentic_pipeline(document_id, chunks)
    flags = pipeline_result.get("flags", [])
    
    total_chunks = len(chunks) if chunks else 1
    plagiarized_chunks = len(flags)
    
    # Simple scoring logic: 
    plagiarism_score = round(min(100.0, (plagiarized_chunks / total_chunks) * 100), 2)
    unique_score = round(100.0 - plagiarism_score, 2)

    scan_results_store[document_id]["status"] = "completed"
    scan_results_store[document_id]["unique_score"] = unique_score
    scan_results_store[document_id]["plagiarism_score"] = plagiarism_score
    scan_results_store[document_id]["flags"] = flags

    try:
        from pdf_generator import inject_highlights_and_cover
        doc_data = scan_results_store[document_id]
        pdf_bytes = inject_highlights_and_cover(
            doc_data.get("original_bytes"),
            doc_data.get("content", ""),
            doc_data
        )
        scan_results_store[document_id]["report_pdf"] = pdf_bytes
    except Exception as e:
        print(f"PDF Gen Error: {e}")

@app.post("/api/v1/scan")
async def extract_and_scan(
    background_tasks: BackgroundTasks, 
    file: UploadFile = File(None),
    text: str = Form(None)
):
    if not file and not text:
        raise HTTPException(status_code=400, detail="Must provide either a file or text content.")

    document_id = str(uuid.uuid4())
    filename = (file.filename if file and file.filename else "Pasted Text Analysis")
    
    scan_results_store[document_id] = {
        "id": document_id,
        "filename": filename,
        "status": "pending",
        "unique_score": 0.0,
        "plagiarism_score": 0.0,
        "flags": [],
        "original_bytes": None
    }

    content = ""
    if file:
        content_bytes = await file.read()
        scan_results_store[document_id]["original_bytes"] = content_bytes
        if file.filename and file.filename.lower().endswith(".pdf"):
            try:
                reader = PyPDF2.PdfReader(BytesIO(content_bytes))
                content = " ".join([page.extract_text() for page in reader.pages if page.extract_text()])
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"PDF reading error: {str(e)}")
        else:
            # Fallback to plain text decoding
            content = content_bytes.decode("utf-8", errors="ignore")
    else:
        content = text or ""

    # Simple Chunking (e.g. 50 words per chunk to feed into vectors)
    words = content.split()
    mock_chunks = [" ".join(words[i:i+50]) for i in range(0, len(words), 50)]
    if not mock_chunks:
        mock_chunks = ["Empty"]

    # Save original text for the full report export
    scan_results_store[document_id]["content"] = content

    # Kickoff Agentic process in Background
    background_tasks.add_task(background_agent_task, document_id, filename, mock_chunks)

    return {"message": "Scan initialized", "document_id": document_id}

@app.get("/api/v1/scan/{document_id}")
def get_scan_report(document_id: str):
    if document_id not in scan_results_store:
        return {"error": "Document not found"}
        
    doc_data = scan_results_store[document_id]
    
    return {
        "document": {
            "id": doc_data["id"],
            "filename": doc_data["filename"],
            "status": doc_data["status"],
            "unique_score": doc_data["unique_score"],
            "plagiarism_score": doc_data["plagiarism_score"],
            "content": doc_data.get("content", "")
        },
        "flags": doc_data.get("flags", [])
    }

@app.get("/api/v1/scan/{document_id}/report.pdf")
def download_report_pdf(document_id: str):
    """Serve the natively highlighted PDF report."""
    if document_id not in scan_results_store:
        raise HTTPException(status_code=404, detail="Document not found")
    
    pdf_bytes = scan_results_store[document_id].get("report_pdf")
    if not pdf_bytes:
        raise HTTPException(status_code=404, detail="PDF not generated yet or failed")
        
    return Response(content=pdf_bytes, media_type="application/pdf")

@app.post("/api/v1/tools/remove-plagiarism")
async def remove_plagiarism(request: ToolRequest):
    """Ethically rephrases text to maintain meaning while ensuring high uniqueness."""
    global current_key_idx
    if len(request.text) > 5000:
        raise HTTPException(status_code=400, detail="Text too long (max 5000 characters)")
        
    try:
        prompt = (
            "You are an Elite Academic AI. Your absolute priority is to rewrite the following text so drastically "
            "that it achieves exactly 0% plagiarism when run through any originality scanner. "
            "You MUST maintain the core meaning and facts, but you MUST completely change the sentence structure, "
            "vocabulary, idioms, and flow. Do not leave any original phrase of more than 3 words intact. "
            "Output ONLY the rephrased text with 100% uniqueness.\n\n"
            f"TEXT TO REPHRASE:\n{request.text}"
        )
        for attempt in range(max(4, len(API_KEYS) + 1)):
            try:
                key_to_use = API_KEYS[current_key_idx] if API_KEYS else ""
                llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3, max_retries=1, timeout=60, google_api_key=key_to_use)
                response = await llm.ainvoke(prompt)
                return {"output": response.content}
            except Exception as e:
                error_str = str(e)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    if len(API_KEYS) > 1:
                        print(f"Key {current_key_idx+1} exhausted. Rotating API Key immediately...")
                        current_key_idx = (current_key_idx + 1) % len(API_KEYS)
                        continue # Retry instantly with next key
                    
                    if attempt < 3:
                        match = re.search(r"retry in (\d+\.?\d*)s", error_str)
                        wait_time = float(match.group(1)) + 1.5 if match else 15.0
                        print(f"Rate limited. Single key mode. Waiting {wait_time}s...")
                        await asyncio.sleep(wait_time)
                    else:
                        raise e
                else:
                    raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/tools/rewrite-article")
async def rewrite_article(request: ToolRequest):
    """Creatively rewrites an article for total uniqueness."""
    global current_key_idx
    if len(request.text) > 8000:
        raise HTTPException(status_code=400, detail="Article too long (max 8000 characters)")

    try:
        prompt = (
            "You are a Professional Creative Writer. Take the following article and rewrite it completely from scratch. "
            "The goal is 100% uniqueness. Use a fresh perspective, unique analogies, and an engaging flow. "
            "Maintain the core message but use an entirely different voice and structure. "
            "Output ONLY the rewritten article.\n\n"
            f"SOURCE ARTICLE:\n{request.text}"
        )
        for attempt in range(max(4, len(API_KEYS) + 1)):
            try:
                key_to_use = API_KEYS[current_key_idx] if API_KEYS else ""
                llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.8, max_retries=1, timeout=60, google_api_key=key_to_use)
                response = await llm.ainvoke(prompt)
                return {"output": response.content}
            except Exception as e:
                error_str = str(e)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    if len(API_KEYS) > 1:
                        print(f"Key {current_key_idx+1} exhausted. Rotating API Key immediately...")
                        current_key_idx = (current_key_idx + 1) % len(API_KEYS)
                        continue
                    
                    if attempt < 3:
                        match = re.search(r"retry in (\d+\.?\d*)s", error_str)
                        wait_time = float(match.group(1)) + 1.5 if match else 15.0
                        print(f"Rate limited. Single key mode. Waiting {wait_time}s...")
                        await asyncio.sleep(wait_time)
                    else:
                        raise e
                else:
                    raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
