import os
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
from backend.chatbot import handle_user   # using OpenAI version

load_dotenv()

PORT = int(os.getenv("PORT", 8000))

app = FastAPI(title="Finance LLM Chatbot - Serper + OpenAI")

# ---------------- Middleware ----------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Allow all frontend domains during development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- Request Model ----------------
class ChatRequest(BaseModel):
    session_id: str = "default"
    message: str

# ---------------- Routes ----------------
@app.get("/")
def root():
    return {"message": "Finance LLM Chatbot is running using OpenAI GPT-3.5-Turbo"}

@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    if not req.message or not req.message.strip():
        return {"error": "Empty message"}

    result = await handle_user(req.session_id, req.message)
    return result
