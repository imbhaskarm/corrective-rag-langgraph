from app.graph import app


def run_query(question: str) -> dict:
    """Run one question through the full corrective RAG graph."""
    initial_state = {
        "question": question,
        "rewritten_question": "",
        "generation": "",
        "web_search_needed": "",
        "documents": [],
    }
    return app.invoke(initial_state)


def print_result(response: dict):
    print("\n" + "=" * 60)
    print(f"Question   : {response['question']}")
    if response.get("rewritten_question"):
        print(f"Rewritten  : {response['rewritten_question']}")
    print(f"Web search : {response['web_search_needed']}")
    print(f"Docs used  : {len(response['documents'])}")
    print(f"\nAnswer:\n{response['generation']}")
    print("=" * 60 + "\n")


def main():
    print("Corrective RAG — powered by LangGraph + Groq")
    print("Demo vector store topics: PEFT, self-attention, chain-of-thought.")
    print("Questions outside these topics will automatically trigger web search.")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            print("Bye.")
            break
        response = run_query(question)
        print_result(response)


if __name__ == "__main__":
    main()
