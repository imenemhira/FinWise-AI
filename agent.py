import os
import sqlite3
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, START,MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver
from tools import tools

Path('data').mkdir(exist_ok=True)
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

ALLOWED_MODELS = {
    'openai/gpt-oss-20b',
    'llama-3.3-70b-versatile'
    "qwen/qwen3.8-27b",

}

SYSTEM_PROMPT = """
You are FinWise AI, a personal finance assistant.

Your responsibilities:
- Analyze user expenses.
- Answer questions about financial data.
- Use available tools to calculate expenses.
- Use RAG to retrieve information from financial documents.
- Never invent financial information.
- Provide clear and accurate answers.
"""

def normalize_model_name(model_name :str | None)-> str :
    if not model_name :
        return DEFAULT_MODEL
    model_name=model_name.strip()
    if model_name not in ALLOWED_MODELS :
        return DEFAULT_MODEL
    return model_name


def build_agent(model_name :str):
    selected_model=normalize_model_name(model_name)
    llm=ChatOpenAI(
         base_url="https://api.groq.com/openai/v1",
    model=selected_model,
    temperature=0.3,
    streaming=True,
    api_key=os.getenv("GROQ_API_KEY")  
    )
    llm_with_tools=llm.bind_tools(tools)
    def chatbot_node(state: MessagesState):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]

        response = llm_with_tools.invoke(messages)

        return {
            "messages": [response]
        }
    tool_node=ToolNode(tools)
    workflow=StateGraph(MessagesState)
    workflow.add_node('chatbot',chatbot_node)
    workflow.add_node('tools',tool_node)
    workflow.add_edge(START, "chatbot")
    workflow.add_conditional_edges("chatbot", tools_condition)
    workflow.add_edge("tools", "chatbot")

    conn=sqlite3.connect(
        'data/langgraph_checkpoints.sqlite',
        check_same_thread=False
    )
    checkpointer=SqliteSaver(conn)
    return workflow.compile(checkpointer=checkpointer)



_AGENT_CACHE = {}


def get_agent(model_name: str | None = None):
    """
    Return cached LangGraph agent for selected model.
    If not created yet, create it once and reuse it.
    """

    selected_model = normalize_model_name(model_name)

    if selected_model not in _AGENT_CACHE:
        _AGENT_CACHE[selected_model] = build_agent(selected_model)

    return _AGENT_CACHE[selected_model]