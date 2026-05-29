from operator import itemgetter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from app.config import llm


rag_prompt = ChatPromptTemplate.from_template(
    """You are an assistant for question-answering tasks based on popular research topics.
Use the following retrieved context to answer the question.
If no context is present or you do not know the answer, just say you don't know.
Do not make up an answer not supported by the provided context.
Give a detailed but to-the-point answer.

Question:
{question}

Context:
{context}

Answer:"""
)


def format_docs(docs, max_chars_per_doc: int = 1200, max_docs: int = 3) -> str:
    """Trim and join Document objects into a single context string for the prompt."""
    trimmed = []
    for i, doc in enumerate(docs[:max_docs], start=1):
        content = doc.page_content[:max_chars_per_doc].strip()
        trimmed.append(f"[Document {i}]\n{content}")
    return "\n\n".join(trimmed)


rag_chain = (
    {
        "question": itemgetter("question"),
        "context": itemgetter("documents") | RunnableLambda(format_docs),
    }
    | rag_prompt
    | llm
    | StrOutputParser()
)
