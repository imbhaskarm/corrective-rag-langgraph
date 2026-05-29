from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import FakeEmbeddings
from langgraph.graph import StateGraph, START, END

from app.state import GraphState
from app.nodes import (
    retrieve,
    grade_documents,
    rewrite_query,
    web_search,
    generate_answer,
    set_retriever,
    decide_to_generate,
)


def build_demo_retriever():
    """
    Builds a small in-memory FAISS vector store using three sample documents.
    FakeEmbeddings generates random fixed-size vectors — no embedding model or
    API key required. Fine for demos and testing the graph flow.

    To use your own documents:
      1. Replace sample_docs with PyPDFLoader / WebBaseLoader output.
      2. Swap FakeEmbeddings for HuggingFaceEmbeddings('sentence-transformers/all-MiniLM-L6-v2').
    """
    sample_docs = [
        Document(
            page_content=(
                "PEFT stands for Parameter-Efficient Fine-Tuning. It allows adapting large "
                "language models with far fewer trainable parameters than full fine-tuning, "
                "making it practical on consumer-grade hardware. Popular PEFT methods include "
                "LoRA, prefix tuning, and prompt tuning."
            )
        ),
        Document(
            page_content=(
                "Self-attention is the core mechanism in transformer models. It lets each token "
                "in a sequence attend to every other token, capturing long-range dependencies "
                "that recurrent models struggle with."
            )
        ),
        Document(
            page_content=(
                "Chain-of-thought prompting encourages a language model to reason through "
                "intermediate steps before giving a final answer. This improves accuracy on "
                "multi-step arithmetic and logical reasoning tasks."
            )
        ),
    ]
    embeddings = FakeEmbeddings(size=1536)
    vectorstore = FAISS.from_documents(sample_docs, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 3})


def build_graph():
    retriever = build_demo_retriever()
    set_retriever(retriever)  # Inject into nodes.py before the graph runs.

    workflow = StateGraph(GraphState)

    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("web_search", web_search)
    workflow.add_node("generate_answer", generate_answer)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade_documents")

    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "rewrite_query": "rewrite_query",
            "generate_answer": "generate_answer",
        },
    )

    workflow.add_edge("rewrite_query", "web_search")
    workflow.add_edge("web_search", "generate_answer")
    workflow.add_edge("generate_answer", END)

    return workflow.compile()


# Built once at module level — imported by main.py.
app = build_graph()
