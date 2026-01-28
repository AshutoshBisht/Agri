from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.responses import JSONResponse, StreamingResponse
from dotenv import load_dotenv
import os
import fitz  # pymupdf
import tempfile
from pinecone_service import upsert_document, query_index
from audio_service import transcribe_audio
import google.generativeai as genai

app = FastAPI()

origins = [
    "http://localhost:3000",
    "http://localhost:3001",
    "http://localhost:3002"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)


from typing import List, Optional

class Message(BaseModel):
    sender: str
    text: str
    sources: Optional[list] = None

class ChatRequest(BaseModel):
    question: str
    history: Optional[List[Message]] = None


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...), doc_url: str = Form(...)):
    if not file.filename.lower().endswith('.pdf'):
        return JSONResponse(status_code=400, content={"error": "Only PDF files are supported."})

    try:
        # Save uploaded file to a temporary location for pymupdf
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        doc = fitz.open(tmp_path)
        total_chunks = 0
        batch_pages = 20
        num_pages = doc.page_count
        for start in range(0, num_pages, batch_pages):
            end = min(start + batch_pages, num_pages)
            print(f"Processing pages {start+1} to {end} of {num_pages}...")
            text = "\n".join(doc.load_page(i).get_text("text") or "" for i in range(start, end))
            if text.strip():
                print(f"Upserting batch for pages {start+1}-{end}...")
                num = await upsert_document(
                    text,
                    metadata={
                        "doc_name": file.filename,
                        "doc_url": doc_url
                    },
                    chunk_offset=total_chunks
                )
                total_chunks += num
                print(f"Batch upserted: {num} chunks (total so far: {total_chunks})")
        doc.close()
        os.remove(tmp_path)
        return {"message": f"PDF uploaded and {total_chunks} chunks upserted to Pinecone."}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})



@app.post("/api/transcribe")
async def transcribe_endpoint(
    audio: UploadFile = File(...),
    language: str = Form(None)
):
    """
    Transcribe audio to text
    
    Args:
        audio: Audio file (wav, mp3, m4a, etc.)
        language: Optional language code (hi, en, mr) for forced language detection
    
    Returns:
        JSON with 'text' and 'language' fields
    """
    try:
        result = await transcribe_audio(audio, language)
        return JSONResponse(content={
            "text": result["text"],
            "language": result["language"],
            "success": True
        })
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e), "success": False}
        )


@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    try:
        matches = await query_index(request.question, top_k=5, return_metadata=True)
        context = "\n".join([m["metadata"]["text"] for m in matches])

        # Format chat history for prompt
        history_str = ""
        if request.history:
            for msg in request.history:
                role = "User" if msg.sender == "user" else "Bot"
                history_str += f"{role}: {msg.text}\n"
        if history_str:
            history_str = f"--- CHAT HISTORY ---\n{history_str}\n"

        prompt = (
            "You are AgriSolve, a helpful AI agricultural assistant. "
            "Based *only* on the context provided, answer the user's question. "
            "Format your answer clearly using Markdown for readability. "
            "Use bullet points, bold text, and paragraphs where helpful. "
            "Add an extra blank line after each heading, list, or paragraph for clarity. "
            "Do not make up information. Keep the response size adequate for conversation along with markdown text and heading highlights and lists for visual seperation. "
            "If the user's message is a greeting, acknowledgment, or a very short/unclear query, reply concisely (1-2 sentences) and do not repeat the context or sources.\n\n"
            f"{history_str}"
            f"--- CONTEXT ---\n{context}\n\n"
            f"--- QUESTION ---\n{request.question}\n\n"
            "--- ANSWER (in Markdown) ---"
        )
        sources = [m["metadata"] for m in matches]
        if not GOOGLE_API_KEY:
            def fallback_stream():
                yield "[LLM not configured] Retrieved context: " + context
                yield "\n[[SOURCES]]" + JSONResponse(content={"sources": sources}).body.decode()
            return StreamingResponse(fallback_stream(), media_type="text/plain")

        model = genai.GenerativeModel("gemini-2.5-flash")
        def stream_generator():
            response_stream = model.generate_content(prompt, stream=True)
            for chunk in response_stream:
                if chunk.text:
                    yield chunk.text
            # At the end, send a marker and the sources as JSON
            yield "\n[[SOURCES]]" + JSONResponse(content={"sources": sources}).body.decode()
        return StreamingResponse(stream_generator(), media_type="text/plain")
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
