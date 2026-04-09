import os
import asyncio
import logging
from typing import Optional

import httpx
import yaml
from fastapi import FastAPI, Body, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# -----------------------------
# Logging
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("assistant")

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()

# -----------------------------
# FastAPI App
# -----------------------------
app = FastAPI()

# -----------------------------
# CORS
# -----------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Load config.yaml
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "config/config.yaml"), "r") as f:
    CONFIG = yaml.safe_load(f)

# -----------------------------
# Environment Variables
# -----------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
ASSISTANT_NAME = os.getenv("ASSISTANT_NAME", CONFIG["assistant_name"])

# -----------------------------
# Import RAG Router
# -----------------------------
from src.api.rag import router as rag_router
app.include_router(rag_router)

# -----------------------------
# Groq Chat Completion Helper
# -----------------------------
async def call_groq(messages):
    if not GROQ_API_KEY:
        logger.error("GROQ_API_KEY is missing or empty.")
        raise HTTPException(status_code=500, detail="Server misconfiguration: GROQ_API_KEY is missing.")

    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": 0.7,
    }

    try:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(url, headers=headers, json=payload)

        if response.status_code != 200:
            logger.error(f"Groq API error {response.status_code}: {response.text}")
            raise HTTPException(
                status_code=500,
                detail=f"Groq API error {response.status_code}: {response.text}"
            )

        data = response.json()
        return data["choices"][0]["message"]["content"]

    except httpx.TimeoutException:
        logger.error("Groq API request timed out.")
        raise HTTPException(status_code=504, detail="Groq API request timed out.")

    except httpx.RequestError as e:
        logger.error(f"Network error contacting Groq: {e}")
        raise HTTPException(status_code=503, detail="Network error contacting Groq.")

    except Exception as e:
        logger.exception(f"Unexpected error in call_groq: {e}")
        raise HTTPException(status_code=500, detail=f"Unexpected server error: {str(e)}")


# -----------------------------
# OpenWebUI-Compatible Endpoints
# -----------------------------
@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": GROQ_MODEL,
                "object": "model",
                "owned_by": "user",
            }
        ]
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages = body.get("messages", [])

    if not messages:
        raise HTTPException(status_code=400, detail="Missing 'messages' in request.")

    reply = await call_groq(messages)

    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": reply
                },
                "finish_reason": "stop"
            }
        ]
    }


# -----------------------------
# WebUI Chat Endpoint
# -----------------------------
@app.post("/api/chat")
async def chat(
    prompt: str = Body(..., embed=True),
    history: Optional[list] = Body(default=None),
):
    messages = [
        {"role": "system", "content": f"You are {ASSISTANT_NAME}, a helpful assistant running on a Raspberry Pi 4."}
    ]

    if history:
        for turn in history:
            if "user" in turn:
                messages.append({"role": "user", "content": turn["user"]})
            if "assistant" in turn:
                messages.append({"role": "assistant", "content": turn["assistant"]})

    messages.append({"role": "user", "content": prompt})

    reply = await call_groq(messages)
    return {"reply": reply}


# -----------------------------
# Streaming Chat Endpoint
# -----------------------------
@app.post("/api/chat/stream")
async def chat_stream(prompt: str = Body(..., embed=True)):
    async def event_stream():
        messages = [
            {"role": "system", "content": f"You are {ASSISTANT_NAME}, a helpful assistant running on a Raspberry Pi 4."},
            {"role": "user", "content": prompt},
        ]
        text = await call_groq(messages)
        for chunk in text.split():
            yield f"data: {chunk}\n\n"
            await asyncio.sleep(0.02)
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# -----------------------------
# Health Check
# -----------------------------
@app.get("/health")
async def health():
    return {"status": "ok", "assistant": ASSISTANT_NAME}


# -----------------------------
# Run (for local dev)
# -----------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000)
