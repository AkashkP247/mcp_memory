# from fastapi import FastAPI
# from routers.insight_router import router as insight_router

# app = FastAPI()
# app.include_router(insight_router)
from fastapi import FastAPI
from pydantic import BaseModel
import asyncio
from rag_agent import chat_with_history

app = FastAPI()

class ChatRequest(BaseModel):
    tenant_id: str
    account_id: str
    question: str

@app.post("/ask")
async def ask(req: ChatRequest):
    return await chat_with_history(req.tenant_id, req.account_id, req.question)
