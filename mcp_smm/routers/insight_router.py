from fastapi import APIRouter
from models.query_model import QueryModel
from services.insight_service import process_question

router = APIRouter()

@router.post("/query")
async def query_insights(body: QueryModel):
    return await process_question(body.question, body.accountId)
