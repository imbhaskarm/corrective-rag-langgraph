import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_tavily import TavilySearch

load_dotenv()

_tavily_key = os.getenv("TAVILY_API_KEY")
if not _tavily_key:
    raise EnvironmentError(
        "TAVILY_API_KEY is not set.\n"
        "Copy .env.example to .env and add your Tavily API key.\n"
        "Free key at https://app.tavily.com"
    )

# ⚠️ Updated from deprecated include_raw_content='text' (invalid string value)
# → include_raw_content=True (correct boolean) (latest as of 2025)
tavily_search = TavilySearch(
    max_results=3,
    topic="general",
    include_raw_content=True,
    search_depth="advanced",
)


def web_search_tool(question: str) -> list:
    """
    Search the web using Tavily and return results as a list of Document objects.
    Prefers full raw page content; falls back to the short snippet if raw is empty.
    """
    # ⚠️ Updated from deprecated @tool-wrapped function returning raw strings
    # → plain function returning Document objects directly (latest as of 2025)
    search_response = tavily_search.invoke({"query": question})

    docs = []
    for result in search_response.get("results", []):
        content = result.get("raw_content") or result.get("content", "")
        if content and content.strip():
            docs.append(Document(page_content=content.strip()))

    return docs
