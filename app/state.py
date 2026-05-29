from typing import TypedDict, List
from langchain_core.documents import Document


class GraphState(TypedDict):
    question: str              # Original user question.
    rewritten_question: str    # Rewritten version optimised for web search (set only if needed).
    generation: str            # Final LLM-generated answer.
    web_search_needed: str     # Flag set by grade_documents: 'yes' or 'no'.
    documents: List[Document]  # Context docs from vector store and/or web search.
