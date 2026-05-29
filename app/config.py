import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

_groq_key = os.getenv("GROQ_API_KEY")
if not _groq_key:
    raise EnvironmentError(
        "GROQ_API_KEY is not set.\n"
        "Copy .env.example to .env and add your Groq API key.\n"
        "Free key at https://console.groq.com"
    )

# Single shared LLM instance — every module imports from here.
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    groq_api_key=_groq_key,
)
