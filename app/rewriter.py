from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from app.config import llm


rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Act as a question rewriter.
Rewrite the input question into a better version optimised for web search.
Return only the rewritten question.
Do not explain your reasoning.
Do not add commentary, notes, or extra text.""",
        ),
        ("human", "Initial question:\n\n{question}\n\nRewritten question:"),
    ]
)

question_rewriter = rewrite_prompt | llm | StrOutputParser()
