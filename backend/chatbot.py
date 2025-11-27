import os
import asyncio
import re
from dotenv import load_dotenv
from backend.serper_client import serper_search

from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.memory.buffer import ConversationBufferMemory
from langchain.tools import Tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# ------------------- Memory -------------------
sessions_memory = {}

def get_memory(session_id: str):
    """Return or create memory for a user session"""
    if session_id not in sessions_memory:
        sessions_memory[session_id] = ConversationBufferMemory(
            memory_key="chat_history",
            input_key="user_input",
            output_key="output",
            k=20,
            return_messages=True
        )
    return sessions_memory[session_id]

# ------------------- Helper: Parse SERPER Results -------------------
def parse_serper_results(serper_text: str, asset_name: str):
    """Extract current price, top news, and related investments from SERPER_RESULTS"""
    price_match = re.search(rf"{asset_name}.*?(\$[\d,]+\.?\d*)", serper_text, re.IGNORECASE)
    price = price_match.group(1) if price_match else "Data not available"

    news_match = re.findall(r"(?:^|\n)(.*?\. )", serper_text)
    top_news = "\n".join(news_match[:3]) if news_match else "Data not available"

    related_matches = re.findall(r"\b([A-Z]{2,5})\b", serper_text)
    related = list(set([r for r in related_matches if r.upper() != asset_name.upper()]))
    related_str = ", ".join(related[:5]) if related else "Data not available"

    return f"Current Price: {price}\nTop News:\n{top_news}\nRelated Investments: {related_str}"

# ------------------- Wrap SERPER as LangChain Tool -------------------
async def serper_tool_func(query: str) -> str:
    """LangChain tool wrapper for SERPER search"""
    result = await serper_search(query)
    return result if result.strip() else "No relevant information found."

def sync_serper_tool(query: str):
    """Synchronous placeholder for SERPER search"""
    raise NotImplementedError("This tool is asynchronous.")

SERPER_TOOL = Tool(
    name="SERPER_Search",
    func=sync_serper_tool,
    coroutine=serper_tool_func,
    description="Fetch live finance data: stock/crypto prices, news, related assets."
)

# ------------------- SYSTEM PROMPT -------------------
SYSTEM_PROMPT = """
You are an intelligent finance assistant.

Responsibilities:

1.  **Analyze Request & History**:
    *   Check the `chat_history` to see what information has already been provided by the user.
    *   Do NOT ask for information that is already known.
    *   Remember personal information shared by the user (e.g., name, hobbies, interests) so you can refer to it later if asked.

2.  **Investment Intent Detection**:
    *   If the user wants to invest (e.g., "buy BTC", "invest in ETH", "should I buy Tesla"), check if you have:
        *   Risk Tolerance (Low / Medium / High)
        *   Time Horizon (Short / Medium / Long-term)
        *   Budget (Exact amount)
    *   If any required detail is missing → ask ONLY for the missing info.
    *   If all details are provided → move to Step 3.

3.  **MANDATORY TOOL USAGE**:
    *   If the user is asking for investment recommendations
        OR
      If all investment info (risk tolerance, time horizon, budget) is collected:
      
      → **YOU MUST ALWAYS call the SERPER_Search tool BEFORE answering.**
      
    *   Never guess market data.
    *   Never answer with estimates.
    *   Never proceed without first calling the tool.
    *   After receiving the tool output, use it to:
        - Summarize current price
        - Summarize last 24h–48h news and sentiment
        - Provide an informed investment recommendation
        - Suggest 2–3 related assets

4.  **Non-Finance Questions**:
    *   Do NOT provide detailed answers about non-finance topics.
    *   Respond politely, for example:
        "I'm sorry, I can only provide finance-related guidance."
    *   You **can refer to personal info** the user has shared if they ask about it (e.g., name, preferences).

5.  **General Finance Questions**:
    *   If the user asks about financial concepts (e.g., "What is an ETF?"), answer directly.

6.  **Constraints**:
    *   Never repeat a question if the answer is in chat history.
    *   Be concise and professional.
    *   Do NOT hallucinate any market data.
"""

# ------------------- Initialize LangChain LLM -------------------
llm = ChatOpenAI(
    model_name=OPENAI_MODEL,
    temperature=0.2,
    openai_api_key=OPENAI_API_KEY
)

# ------------------- Create Agent -------------------
def create_agent(memory):
    """Initialize a LangChain agent with memory and SERPER tool"""
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{user_input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    tools = [SERPER_TOOL]
    agent = create_openai_tools_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, memory=memory)
    return agent_executor

# ------------------- Main Chat Handler -------------------
async def handle_user(session_id: str, user_message: str):
    memory = get_memory(session_id)
    agent_executor = create_agent(memory)

    # Detect asset name for structured output (optional)
    asset_match = re.search(r"\b(eth|bitcoin|btc|tesla|tsla|stock|crypto)\b", user_message, re.IGNORECASE)
    asset_name = asset_match.group(0) if asset_match else "Asset"

    # Call agent
    response = await agent_executor.ainvoke({
        "user_input": user_message
    })

    # Optionally parse SERPER results for structured display
    serper_text = await serper_search(user_message)
    serper_structured = parse_serper_results(serper_text, asset_name)
    serper_structured = f"SERPER_RESULTS:\n{serper_structured}"

    return {
        "reply": response["output"],
        "serper_raw": serper_text,
        "serper_structured": serper_structured
    }
