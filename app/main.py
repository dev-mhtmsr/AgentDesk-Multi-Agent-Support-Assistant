"""
Interactive CLI for AgentDesk.

    python -m app.main

Type a question about warranty/shipping/product FAQs (routes to retrieval),
mention an order ID or issue (routes to ticketing), or ask to escalate a
ticket (routes to escalation). Type "exit" to quit.
"""
import uuid

from app.graph.build_graph import build_graph


def main() -> None:
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print("AgentDesk — Multi-Agent Support Assistant")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        if not user_input:
            continue

        result = graph.invoke({"user_query": user_input}, config=config)
        print(f"\n[intent: {result.get('intent')}]")
        print(f"AgentDesk: {result.get('response')}\n")


if __name__ == "__main__":
    main()
