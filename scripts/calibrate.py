"""Calibrate the abstain threshold against real questions.

Runs a set of clearly-relevant and clearly-irrelevant questions through the real
retrieval and reranking stages and prints the top rerank score for each. If the
two groups separate cleanly around `RAG_MIN_RERANK_SCORE`, the threshold is doing
its job; if they overlap, it needs moving and the README should say so.

The point is not the number — it is having measured it. "It seemed to work" and
"irrelevant questions top out at -3.4 while relevant ones bottom out at -1.2" are
very different claims.

    docker compose run --rm app python scripts/calibrate.py
"""

from __future__ import annotations

import sys

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import session_scope
from app.logging_conf import configure_logging
from app.rag.embedder import Embedder, get_embedder
from app.rag.reranker import Reranker, get_reranker
from app.rag.retriever import retrieve

# Questions the corpus should answer. Phrased the way someone would actually type
# them, not as keyword queries.
RELEVANT = [
    "How can chain-of-thought monitoring be evaded?",
    "What methods improve reasoning in large language models?",
    "How is reinforcement learning used to train language models?",
    "What work is there on multi-agent systems for research tasks?",
    "How do models route between different internal skills?",
]

# Questions the corpus demonstrably cannot answer.
IRRELEVANT = [
    "What is the price of rice in Dhaka?",
    "Who won the 1994 football world cup?",
    "What is the best recipe for sourdough bread?",
    "How do I replace the brake pads on a Toyota Corolla?",
    "What are the visa requirements for visiting Japan?",
]


def best_score(
    session: Session, embedder: Embedder, reranker: Reranker, question: str, candidate_k: int
) -> tuple[float, str]:
    candidates = retrieve(
        session, embedder.embed_query(question), limit=candidate_k, model=embedder.model_name
    )
    if not candidates:
        return float("-inf"), "(index empty)"
    best = reranker.rerank(question, candidates, top_k=1)[0]
    assert best.rerank_score is not None  # the reranker scores everything it returns
    return best.rerank_score, best.title


def main() -> int:
    settings = get_settings()
    configure_logging("WARNING")  # the table is the output; suppress the chatter

    embedder = get_embedder()
    reranker = get_reranker()
    threshold = settings.rag_min_rerank_score

    print(f"embedding model : {settings.embedding_model}")
    print(f"rerank model    : {settings.rerank_model}")
    print(f"threshold       : {threshold}")
    print()

    results: dict[str, list[float]] = {"relevant": [], "irrelevant": []}

    with session_scope() as session:
        papers = session.execute(text("SELECT count(*) FROM paper_embeddings")).scalar_one()
        print(f"embedded papers : {papers}")
        if papers < 100:
            print()
            print("  WARNING: this corpus is too small for the numbers below to mean much.")
            print("  Separation on a handful of papers says little about separation on 1,200.")
        print()

        print(f"{'':<4}{'score':>9}  {'verdict':<9}  question")
        print("-" * 96)
        for label, questions in (("relevant", RELEVANT), ("irrelevant", IRRELEVANT)):
            for question in questions:
                score, title = best_score(
                    session, embedder, reranker, question, settings.rag_candidate_k
                )
                results[label].append(score)
                verdict = "answer" if score >= threshold else "abstain"
                flag = " " if (label == "relevant") == (score >= threshold) else "!"
                print(f"{flag:<4}{score:>+9.4f}  {verdict:<9}  {question}")
                print(f"{'':<4}{'':>9}  {'':<9}    -> {title[:64]}")
            print()

    return report(results, threshold)


def report(results: dict[str, list[float]], threshold: float) -> int:
    relevant, irrelevant = results["relevant"], results["irrelevant"]
    if not relevant or not irrelevant:
        return 1

    worst_relevant = min(relevant)
    best_irrelevant = max(irrelevant)

    print(f"lowest relevant score  : {worst_relevant:+.4f}")
    print(f"highest irrelevant     : {best_irrelevant:+.4f}")
    print(f"margin                 : {worst_relevant - best_irrelevant:+.4f}")
    print()

    if worst_relevant >= threshold > best_irrelevant:
        print(f"Clean separation around {threshold}. The threshold holds.")
        return 0

    print(f"NO clean separation at {threshold}.")
    midpoint = (worst_relevant + best_irrelevant) / 2
    print(f"A threshold near {midpoint:+.2f} would separate this sample.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
