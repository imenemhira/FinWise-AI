
import math
from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langchain_tavily import TavilySearch

from database import save_memory, search_memory
from rag import retrieve_from_rag


load_dotenv()


def get_thread_id(config: RunnableConfig) -> str:
    return config["configurable"]["thread_id"]


@tool
def financial_calculator(expression: str) -> str:
    """
    Calculate financial values such as total expenses,
    remaining budget, savings, percentages and averages.

    Examples:
    1000 - 350
    (500 / 2000) * 100
    250 + 150 + 300
    """

    try:
        allowed = {
            "math": math,
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum
        }

        result = eval(
            expression,
            {"__builtins__": {}},
            allowed
        )

        return str(result)

    except Exception as e:
        return f"Calculation error: {str(e)}"


@tool
def analyze_transactions(
    query: str,
    config: RunnableConfig
) -> str:
    """
    Analyze uploaded financial documents and retrieve relevant
    transaction information, including dates, amounts and categories.
    """

    thread_id = get_thread_id(config)

    return retrieve_from_rag(
        query=query,
        thread_id=thread_id
    )


@tool
def compare_monthly_spending(
    months: str,
    config: RunnableConfig
) -> str:
    """
    Retrieve transaction records to compare spending between months.
    """

    thread_id = get_thread_id(config)

    return retrieve_from_rag(
        query=f"Find transaction records for this monthly comparison: {months}",
        thread_id=thread_id
    )


@tool
def detect_recurring_payments(
    query: str,
    config: RunnableConfig
) -> str:
    """
    Find potentially recurring payments, subscriptions, rent and bills
    by retrieving relevant transaction records.
    """

    thread_id = get_thread_id(config)

    return retrieve_from_rag(
        query=f"Find potentially recurring payments: {query}",
        thread_id=thread_id
    )


@tool
def remember_financial_profile(
    information: str,
    config: RunnableConfig
) -> str:
    """
    Save financial information, budgets, savings goals
    and user preferences when requested.
    """

    thread_id = get_thread_id(config)

    return save_memory(
        thread_id=thread_id,
        memory=information
    )


@tool
def retrieve_financial_profile(
    query: str,
    config: RunnableConfig
) -> str:
    """
    Retrieve previously saved financial information,
    budgets, savings goals and user preferences.
    """

    thread_id = get_thread_id(config)

    return search_memory(
        thread_id=thread_id,
        query=query
    )


financial_web_search = TavilySearch(
    max_results=5,
    topic="general",
    search_depth="advanced"
)


tools = [
    financial_calculator,
    analyze_transactions,
    compare_monthly_spending,
    detect_recurring_payments,
    remember_financial_profile,
    retrieve_financial_profile,
    financial_web_search
]
