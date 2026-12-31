import json
import re
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.templating import Jinja2Templates
from langchain_core.messages import AIMessageChunk, HumanMessage
from pydantic import BaseModel, Field

from agent import ALLOWED_MODELS, DEFAULT_MODEL, get_agent
from database import (create_or_update_conversation, get_chat_history, init_db,
                      list_conversations, save_chat_message)
from rag import add_document_to_rag

MAX_UPLOAD = 10 * 1024 * 1024
EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".py", ".csv"}
THREAD_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"

init_db()
app = FastAPI(title="FinWise AI")
templates = Jinja2Templates(directory="templates")


class ChatRequest(BaseModel):
    thread_id: str = Field(pattern=THREAD_PATTERN)
    message: str = Field(min_length=1, max_length=8000)
    model: str | None = None


def check_thread(thread_id: str):
    if not re.fullmatch(THREAD_PATTERN, thread_id):
        raise HTTPException(400, "Invalid thread id.")


@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/api/models")
def models():
    return {"default": DEFAULT_MODEL,
            "models": sorted(ALLOWED_MODELS | {DEFAULT_MODEL})}


@app.get("/api/conversations")
def conversations():
    return [{"thread_id": c.thread_id, "title": c.title} for c in list_conversations()]


@app.get("/api/conversations/{thread_id}/messages")
def messages(thread_id: str):
    check_thread(thread_id)
    return [{"role": m.role, "content": m.content} for m in get_chat_history(thread_id)]


@app.post("/api/upload")
def upload(thread_id: str = Form(...), file: UploadFile = File(...)):
    check_thread(thread_id)
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in EXTENSIONS:
        raise HTTPException(400, "Use a PDF, DOCX, TXT, MD, PY or CSV file.")
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "The file is larger than 10 MB.")
    folder = Path("uploads") / thread_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(data)
    try:
        return add_document_to_rag(str(path), thread_id)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/chat/stream")
def chat(body: ChatRequest):
    def events():
        def line(**data):
            return json.dumps(data) + "\n"

        answer = ""
        try:
            create_or_update_conversation(body.thread_id, body.message)
            save_chat_message(body.thread_id, "user", body.message)
            stream = get_agent(body.model).stream(
                {"messages": [HumanMessage(content=body.message)]},
                {"configurable": {"thread_id": body.thread_id}},
                stream_mode="messages",
            )
            for chunk, meta in stream:
                if meta.get("langgraph_node") != "chatbot" or not isinstance(chunk, AIMessageChunk):
                    continue
                for call in chunk.tool_call_chunks:
                    if call.get("name"):
                        yield line(type="tool", name=call["name"])
                if isinstance(chunk.content, str) and chunk.content:
                    answer += chunk.content
                    yield line(type="token", text=chunk.content)
            yield line(type="done")
        except Exception as e:
            print("Chat error:", repr(e))
            yield line(type="error", text="The answer failed. Check the server terminal.")
        finally:
            if answer:
                save_chat_message(body.thread_id, "assistant", answer)

    return StreamingResponse(events(), media_type="application/x-ndjson")