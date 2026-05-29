from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from app.config import llm


class GradeDocuments(BaseModel):
    """Structured output schema for the relevance grader."""
    binary_score: str = Field(
        description="Whether the document is relevant to the question, 'yes' or 'no'"
    )


structured_llm_grader = llm.with_structured_output(GradeDocuments)

_system = """You are an expert grader assessing the relevance of a retrieved document to a user question.
If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant.
Focus on semantic meaning, not just exact word overlap.
Give a binary score 'yes' or 'no' to indicate whether the document is relevant to the question."""

grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _system),
        ("human", "Retrieved document:\n\n{document}\n\nUser question: {question}"),
    ]
)

retrieval_grader = grade_prompt | structured_llm_grader
