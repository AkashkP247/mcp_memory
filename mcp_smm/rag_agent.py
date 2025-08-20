import os
import psycopg2
from uuid import uuid4
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import PGVector
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document

load_dotenv()
VECTOR_DB_URL = os.getenv("VECTOR_DB_URL")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

MAX_HISTORY = 10
MODEL = "gpt-4o"
SUMMARY_MODEL = "gpt-4"

llm = ChatOpenAI(model=MODEL, temperature=0.3, api_key=OPENAI_API_KEY)
embedder = OpenAIEmbeddings(api_key=OPENAI_API_KEY)

SUMMARY_PROMPT = PromptTemplate(
    input_variables=["history_text"],
    template="Summarize this conversation briefly to retain important information:\n\n{history_text}"
)

def set_tenant(conn, tenant_id: str):
    with conn.cursor() as cur:
        cur.execute("SET app.tenant = %s", (tenant_id,))

def get_store(tenant_id: str, account_id: str):
    return PGVector(
        collection_name="vector.embeddings",
        connection_string=VECTOR_DB_URL,
        embedding_function=embedder,
        filter={"tenant_id": tenant_id, "account_id": account_id}
    )

def summarize_old(text: str) -> str:
    return ChatOpenAI(model=SUMMARY_MODEL, temperature=0.3, api_key=OPENAI_API_KEY).predict(
        SUMMARY_PROMPT.format(history_text=text)
    ).strip()

async def ask_via_mcp(prompt: str) -> str:
    client = MultiServerMCPClient({
        "rag": {"url": "http://localhost:8001/sse", "transport": "sse"}
    })
    tools = await client.get_tools()
    agent = await client.create_react_agent(llm=llm, tools=tools)
    response = ""
    async for chunk in agent.astream({"input": prompt}):
        if "agent" in chunk and "messages" in chunk["agent"]:
            for msg in chunk["agent"]["messages"]:
                response += msg.content
    return response.strip()

async def chat_with_history(tenant_id: str, account_id: str, question: str):
    conn = psycopg2.connect(VECTOR_DB_URL)
    try:
        set_tenant(conn, tenant_id)
        conn.commit()
    finally:
        conn.close()

    store = get_store(tenant_id, account_id)
    docs = store.similarity_search(query=question, k=MAX_HISTORY * 10,
                                   filter={"tenant_id": tenant_id, "account_id": account_id, "object_type": "chat"})
    full_hist = [d.page_content for d in docs]

    summary = ""
    recent = full_hist
    if len(full_hist) > MAX_HISTORY:
        overflow = len(full_hist) - MAX_HISTORY
        entries = full_hist[:overflow]
        summary = summarize_old("\n\n".join(entries))
        store.add_documents(
            [Document(page_content=summary)],
            metadata=[{"tenant_id": tenant_id, "account_id": account_id, "object_type": "summary", "object_id": str(uuid4())}]
        )
        recent = full_hist[overflow:]

    prompt_parts = []
    if summary:
        prompt_parts.append("Summary of earlier conversation:\n" + summary)
    prompt_parts += [f"• {msg}" for msg in recent]
    prompt_parts.append("User: " + question)
    final_prompt = "\n\n".join(prompt_parts)

    answer = await ask_via_mcp(final_prompt)

    store.add_documents(
        [Document(page_content=question), Document(page_content=answer)],
        metadata=[
            {"tenant_id": tenant_id, "account_id": account_id, "object_type": "chat", "object_id": str(uuid4())},
            {"tenant_id": tenant_id, "account_id": account_id, "object_type": "chat", "object_id": str(uuid4())}
        ]
    )

    return {"response": answer}
