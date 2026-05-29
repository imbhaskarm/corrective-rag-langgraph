from app.state import GraphState
from app.grader import retrieval_grader
from app.rag import rag_chain
from app.rewriter import question_rewriter
from app.web_search import web_search_tool

# Retriever is injected by graph.py after the FAISS index is built.
# Keeps nodes.py decoupled from vectorstore setup and avoids circular imports.
_retriever = None


def set_retriever(retriever):
    global _retriever
    _retriever = retriever


# ── Graph Nodes ────────────────────────────────────────────────────────────────

def retrieve(state: GraphState) -> dict:
    question = state["question"]
    documents = _retriever.invoke(question)
    print(f"  [retrieve] Got {len(documents)} doc(s) from vector store.")
    return {"documents": documents}


def grade_documents(state: GraphState) -> dict:
    """
    Grade each retrieved document for relevance.
    If fewer than 50 % are relevant, flag for web search.
    """
    question = state["question"]
    documents = state["documents"]

    if not documents:
        print("  [grader] No documents retrieved. Triggering web search.")
        return {"documents": [], "web_search_needed": "yes"}

    relevant_docs = []
    for doc in documents:
        score = retrieval_grader.invoke(
            {"question": question, "document": doc.page_content}
        )
        if score.binary_score == "yes":
            relevant_docs.append(doc)

    relevant_pct = (len(relevant_docs) / len(documents)) * 100

    if relevant_pct <= 50:
        print(f"  [grader] Only {relevant_pct:.0f}% relevant — triggering web search.")
        return {"documents": relevant_docs, "web_search_needed": "yes"}

    print(f"  [grader] {relevant_pct:.0f}% relevant — proceeding to generate.")
    return {"documents": relevant_docs, "web_search_needed": "no"}


def rewrite_query(state: GraphState) -> dict:
    question = state["question"]
    better_question = question_rewriter.invoke({"question": question})
    print(f"  [rewriter] Rewritten: {better_question}")
    return {"rewritten_question": better_question}


def web_search(state: GraphState) -> dict:
    # Use the rewritten question if available, else fall back to original.
    question = state.get("rewritten_question") or state["question"]
    existing_docs = list(state["documents"])

    web_docs = web_search_tool(question)
    existing_docs.extend(web_docs)

    print(f"  [web_search] {len(web_docs)} web doc(s) added. Total: {len(existing_docs)}.")
    return {"documents": existing_docs}


def generate_answer(state: GraphState) -> dict:
    question = state["question"]
    documents = state["documents"]

    generation = rag_chain.invoke({"question": question, "documents": documents})
    print("  [generate] Answer ready.")
    return {"generation": generation}


# ── Conditional Edge ───────────────────────────────────────────────────────────

def decide_to_generate(state: GraphState) -> str:
    """Router: checked after grade_documents. Decides next node."""
    return "rewrite_query" if state["web_search_needed"] == "yes" else "generate_answer"
