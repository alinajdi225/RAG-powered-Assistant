"""Terminal chat with your notes.

Usage:
    python -m src.cli            # interactive chat
    python -m src.cli --debug    # also show the rewritten question and retrieved chunks

Commands inside the chat: /reset clears the conversation, /exit quits.
"""

import argparse

from src.rag import RAGAssistant, source_label


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with your notes in the terminal.")
    parser.add_argument("--debug", action="store_true", help="show rewritten question and retrieved chunks")
    args = parser.parse_args()

    print("Loading assistant ...")
    assistant = RAGAssistant()
    print(f"Indexed notes: {', '.join(assistant.indexed_files())}")
    print("Ask a question about your notes. Type /reset to start over, /exit to quit.\n")

    history: list[dict] = []
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        if question.lower() in {"/exit", "exit", "quit"}:
            break
        if question.lower() == "/reset":
            history.clear()
            print("(conversation cleared)\n")
            continue

        result = assistant.ask(question, history)

        if args.debug:
            print(f"\n  [rewritten question] {result.standalone_question}")
            for i, doc in enumerate(result.documents, 1):
                preview = " ".join(doc.page_content.split())[:150]
                print(f"  [chunk {i}] {source_label(doc)}: {preview}...")

        print(f"\nAssistant: {result.answer}")
        print(f"\nSources: {'; '.join(result.sources)}\n" if result.sources else "")

        history += [{"role": "user", "content": question}, {"role": "assistant", "content": result.answer}]


if __name__ == "__main__":
    main()
