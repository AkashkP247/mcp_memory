from config.settings import OPENAI_API_KEY
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent


llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0,
    api_key=OPENAI_API_KEY
)


prompt = PromptTemplate(
    input_variables=["question"],
    template="""
You are a helpful and friendly Instagram analytics assistant.

Your task is to answer user queries related to an Instagram account, such as:
- Summarizing recent posts or captions
- Analyzing engagement
- Explaining profile insights
- Giving interpretations of content or trends

When summarizing or describing posts:
- DO NOT list them as 1, 2, 3...
- Instead, group the ideas into natural-sounding paragraphs.
- Avoid repeating phrases.
- Maintain a smooth tone, like a human marketer explaining insights.

If the user didn’t ask for likes, URLs, or exact timestamps — **don’t add them**.

Question: {question}
""".strip()
)


parser = StrOutputParser()


user_histories = {}


async def process_question(question: str, account_id: str):
    try:
       
        if account_id not in user_histories:
            user_histories[account_id] = [
                SystemMessage(content="You are a helpful assistant for Instagram account analysis.")
            ]
        history = user_histories[account_id]

       
        client = MultiServerMCPClient({
            "instagram": {
                "url": "http://localhost:8000/sse",
                "transport": "sse"
            }
        })
        tools = await client.get_tools()
        agent = create_react_agent(llm, tools)

       
        formatted_prompt = (await prompt.ainvoke({"question": question})).text

        
        session_messages = history + [
            HumanMessage(content=f"(Account ID: {account_id})\n{formatted_prompt}")
        ]

        final_response = ""

       
        async for chunk in agent.astream({"messages": session_messages}):
            if "agent" in chunk and "messages" in chunk["agent"]:
                for message in chunk["agent"]["messages"]:
                    if isinstance(message, AIMessage):
                        parsed_output = parser.parse(message.content)
                        clean_response = parsed_output.strip().replace("\n\n", "\n").replace("**", "")
                        final_response += clean_response

                        
                        history.append(HumanMessage(content=question))
                        history.append(AIMessage(content=clean_response))

        return {"response": final_response.strip() or "No meaningful response generated."}

    except Exception as e:
        return {"error": str(e)}
