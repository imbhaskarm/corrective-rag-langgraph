# Corrective RAG with LangGraph

A self-correcting RAG pipeline where the agent grades its own retrieved documents before answering. If retrieved context is not relevant enough, it rewrites the query and falls back to live web search before generating a response.

Built while learning how LangGraph's conditional edges enable branching agent workflows — something a standard LangChain chain can't express.

---

## How It Works

```
User question
      │
      ▼
  [retrieve]          ←─ FAISS vector store (demo: 3 sample docs)
      │
      ▼
  [grade_documents]   ── LLM scores each doc: relevant / not relevant
      │
      ├── ≥ 50% relevant ──► [generate_answer] ─► Answer
      │
      └── < 50% relevant ─► [rewrite_query]
                                    │
                                    ▼
                               [web_search]    ←─ Tavily
                                    │
                                    ▼
                               [generate_answer] ─► Answer
```

---

## Setup

```bash
git clone https://github.com/imbhaskarm/corrective-rag-langgraph.git
cd corrective-rag-langgraph
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and add both keys:

| Key | Where to get it |
|---|---|
| `GROQ_API_KEY` | https://console.groq.com (free) |
| `TAVILY_API_KEY` | https://app.tavily.com (free tier) |

---

## Run

```bash
python main.py
```

**Example — question in vector store (no web search):**
```
You: What is PEFT?
  [retrieve] Got 3 doc(s) from vector store.
  [grader] 100% relevant — proceeding to generate.
  [generate] Answer ready.

Answer:
PEFT stands for Parameter-Efficient Fine-Tuning...
```

**Example — question outside vector store (web search triggered):**
```
You: Who won the 2024 Nobel Prize in Physics?
  [retrieve] Got 3 doc(s) from vector store.
  [grader] Only 0% relevant — triggering web search.
  [rewriter] Rewritten: 2024 Nobel Prize Physics winner
  [web_search] 3 web doc(s) added. Total: 3.
  [generate] Answer ready.

Answer:
The 2024 Nobel Prize in Physics was awarded to...
```

---

## Project Structure

```
corrective-rag-langgraph/
├── app/
│   ├── __init__.py      # Package marker (empty)
│   ├── config.py        # LLM init — single shared ChatGroq instance
│   ├── state.py         # GraphState TypedDict
│   ├── grader.py        # Relevance grader with structured output
│   ├── rag.py           # RAG prompt + LCEL chain
│   ├── rewriter.py      # Query rewriter
│   ├── web_search.py    # Tavily web search → Document objects
│   ├── nodes.py         # All graph node functions + conditional router
│   └── graph.py         # Graph assembly + demo FAISS retriever
├── main.py              # Entry point — interactive CLI loop
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Bugs Fixed vs Original

| Bug | Original | Fix |
|---|---|---|
| `__init__.py` had full LLM init | Duplicate `ChatGroq` created on every import | Empty package marker; LLM lives only in `config.py` |
| `requirement.txt` (misspelled) | `pip install -r requirements.txt` would fail | Renamed to `requirements.txt` |
| All packages unpinned | Version conflicts over time | All packages pinned to exact working versions |
| `include_raw_content='text'` | Invalid string value — Tavily API error | Fixed to `include_raw_content=True` |
| `web_search_tool` was a `@tool` returning raw strings | Nodes expected `Document` objects, caused type errors | Plain function returning `Document` objects directly |
| No `.env.example` | Clone had no idea which keys were needed | Added with instructions for both keys |
| No `.gitignore` | `__pycache__` committed to repo | Added |
| No startup error on missing keys | `KeyError` mid-run, confusing traceback | Early `EnvironmentError` with clear message in `config.py` and `web_search.py` |
| Hardcoded single question in `main.py` | Not interactive | Interactive CLI loop with clean output formatting |

---

## Replacing the Demo Vector Store

The demo uses `FakeEmbeddings` and 3 hardcoded documents. To use your own corpus:

```python
# In app/graph.py, replace build_demo_retriever() with:
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

def build_demo_retriever():
    loader = PyPDFLoader("your_document.pdf")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(splits, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 3"})
```

---

## What I Learned

- LangGraph's `add_conditional_edges` is the key primitive for routing — the function it calls must return a string that matches one of the keys in the routing dict
- Structured output (`llm.with_structured_output(GradeDocuments)`) is much more reliable than asking the LLM to return "yes" or "no" in free text and parsing the string
- Injecting the retriever via `set_retriever()` after building the FAISS index — rather than importing it at module level — avoids a circular import between `graph.py` and `nodes.py`
- `FakeEmbeddings` is genuinely useful for testing graph flow without spending tokens or needing a real embedding model

---

## Tech Stack

| Tool | Purpose |
|---|---|
| LangGraph | Stateful agent graph with conditional branching |
| Groq (Llama 3.3 70B) | LLM inference — grading, rewriting, generating |
| FAISS | In-memory vector similarity search |
| Tavily | Web search API |
| LangChain | Prompt templates, LCEL chains, document types |

---

## GitHub Topics

`langgraph` `rag` `corrective-rag` `groq` `faiss`
