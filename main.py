#!/usr/bin/env python3
"""
Smart Document Q&A — CLI
Usage examples:
    python main.py ingest --docs data/sample_docs
    python main.py ask "What is vector search?"
    python main.py ask "How does RAG work?" --sources
    python main.py interactive
"""

import argparse
import json
import sys
import os

# Allow running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from rag_pipeline import SmartDocQA


def cmd_ingest(args, qa: SmartDocQA):
    n = qa.ingest(args.docs)
    print(f"✅  Ingested {n} chunk(s) into Endee.")


def cmd_ask(args, qa: SmartDocQA):
    result = qa.ask(args.query, return_sources=args.sources)
    if isinstance(result, dict):
        print(f"\n📄 Answer:\n{result['answer']}")
        print(f"\n📂 Sources: {', '.join(result['sources'])}")
        print(f"⏱  Latency: {result['latency_ms']} ms")
    else:
        print(f"\n📄 Answer:\n{result}")


def cmd_interactive(args, qa: SmartDocQA):
    print("🔍  Smart Document Q&A — Interactive Mode")
    print("    Type your question and press Enter. Type 'quit' to exit.\n")
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not query or query.lower() in ("quit", "exit", "q"):
            break
        result = qa.ask(query, return_sources=True)
        print(f"\n🤖 Answer: {result['answer']}")
        print(f"   Sources: {', '.join(result['sources'])}")
        print(f"   ({result['latency_ms']} ms)\n")


def main():
    parser = argparse.ArgumentParser(
        description="Smart Document Q&A powered by Endee Vector DB"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ingest
    p_ingest = sub.add_parser("ingest", help="Index documents into Endee")
    p_ingest.add_argument("--docs", default="data/sample_docs", help="Path to documents directory")

    # ask
    p_ask = sub.add_parser("ask", help="Ask a single question")
    p_ask.add_argument("query", help="Your question")
    p_ask.add_argument("--sources", action="store_true", help="Show source filenames")

    # interactive
    sub.add_parser("interactive", help="Interactive Q&A session")

    args = parser.parse_args()

    qa = SmartDocQA()

    if args.command == "ingest":
        cmd_ingest(args, qa)
    elif args.command == "ask":
        cmd_ask(args, qa)
    elif args.command == "interactive":
        cmd_interactive(args, qa)


if __name__ == "__main__":
    main()
    