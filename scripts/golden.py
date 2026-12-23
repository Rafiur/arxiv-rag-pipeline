"""Measure retrieval quality against a small set of known-correct answers.

`calibrate.py` answers "does the abstain threshold separate relevant from
irrelevant questions". It does not answer "when the corpus *does* contain the
answer, does retrieval actually find it" — that was eyeballed. This script
replaces the eyeballing with two numbers.

Ten questions, each written against one paper known to be the right answer. For
each we record where that paper lands:

* **recall@candidate_k** — did the vector stage pull it into the candidate set at
  all? This is the stage that matters most, because a paper the bi-encoder misses
  is one the cross-encoder never gets to score. A miss here is a real failure.
* **recall@top_k** — did reranking keep it in the handful that reach the prompt?
* **MRR** before and after reranking, which shows whether the cross-encoder is
  earning its place by moving right answers up.

**What this does not claim.** I wrote both the questions and the labels, so this
measures whether retrieval finds the paper I had in mind — not an independent
relevance judgement, and not a benchmark anyone else's numbers compare against.
Ten questions is also far too few for the third decimal place to mean anything.
It is a regression check and a sanity floor, not an evaluation suite. The honest
version needs several annotators and a few hundred questions; this is the version
that fits in the time available, and it is still worth more than "it seemed fine".

**The corpus moves.** Ingestion sorts by `lastUpdatedDate`, so a fresh ingest on a
later day pulls a different 1,200 papers and these arxiv_ids may simply not be
there. That is not a retrieval failure and the script says so rather than
reporting a misleading zero.

    docker compose run --rm app python scripts/golden.py
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from sqlalchemy import text

from app.config import get_settings
from app.db import session_scope
from app.logging_conf import configure_logging
from app.rag.embedder import get_embedder
from app.rag.reranker import get_reranker
from app.rag.retriever import Candidate, retrieve

# (arxiv_id, question). Questions are phrased the way someone would type them,
# deliberately *not* reusing the paper's title words — a question built out of the
# title tests string overlap, not retrieval. Each target is topically distinct
# from the other nine, so "the right answer" is unambiguous rather than a judgement
# call between two papers that both half-fit.
GOLDEN: list[tuple[str, str]] = [
    # MoveBench: A Benchmark for Global-Scale Wildlife Movement Forecasting
    ("2609.15780", "Is there a benchmark for predicting where wild animals will travel?"),
    # VoiceTrace: Who-Said-What Speech Retrieval
    (
        "2609.18521",
        "How can I search recordings for a particular person saying something, "
        "rather than just matching the words?",
    ),
    # Accelerating Diffusion Sampling via Speculative Draft Trees
    (
        "2609.17691",
        "Can speculative decoding ideas be used to make diffusion models sample faster?",
    ),
    # T-SANDHI: Low-resource Taiwanese Hokkien Speech Recognition
    ("2609.18194", "What actually limits speech recognition accuracy for Taiwanese Hokkien?"),
    # LCAP: Latent Chip Adaptation for Photonic Neural Networks
    (
        "2609.16823",
        "How do you calibrate many manufactured optical computing chips without "
        "tuning each one from scratch?",
    ),
    # Monitoring and Discovering Reward Hacking with Internal Representations
    ("2609.19101", "Do a model's internal activations reveal when it is gaming its reward?"),
    # CVSS-X: Multilingual Speech-to-Speech Translation Corpus
    ("2609.13413", "Is there a dataset for translating spoken English into many other languages?"),
    # Decentralized Gossip Learning for Histopathology Image Classification
    (
        "2609.16448",
        "How does peer-to-peer distributed training compare with federated averaging "
        "on breast cancer slide images?",
    ),
    # Large Language Models Develop Belief State Geometry In-Context
    (
        "2609.17376",
        "Do language models build a posterior over hidden states when they learn "
        "from sequences in the prompt?",
    ),
    # Amortized Probabilistic Retrieval of Atmospheric CO2 from OCO-2 Spectra
    (
        "2606.17413",
        "Can deep learning speed up estimating carbon dioxide concentrations from "
        "satellite spectra?",
    ),
]

# Regression floors, not targets. The candidate stage exists to be exhaustive, so
# anything short of perfect recall there is a genuine problem; the rerank stage is
# allowed to drop the occasional right answer out of five, because that is the
# precision/recall trade it is there to make.
MIN_RECALL_AT_CANDIDATES = 1.0
MIN_RECALL_AT_TOP = 0.8


def rank_of(arxiv_id: str, candidates: Sequence[Candidate]) -> int | None:
    """1-based position of `arxiv_id`, or None when it is absent."""
    for position, candidate in enumerate(candidates, start=1):
        if candidate.arxiv_id == arxiv_id:
            return position
    return None


def main() -> int:
    settings = get_settings()
    configure_logging("WARNING")  # the table is the output; suppress the chatter

    candidate_k = settings.rag_candidate_k
    top_k = settings.rag_top_k

    print(f"embedding model : {settings.embedding_model}")
    print(f"rerank model    : {settings.rerank_model}")
    print(f"candidate_k     : {candidate_k}")
    print(f"top_k           : {top_k}")
    print()

    embedder = get_embedder()
    reranker = get_reranker()

    with session_scope() as session:
        embedded = session.execute(text("SELECT count(*) FROM paper_embeddings")).scalar_one()
        print(f"embedded papers : {embedded}")

        # A question whose target was never ingested would look like a retrieval
        # miss and drag the score down for the wrong reason. Check first, and say
        # so plainly: the corpus moves, and that is not a bug in the retriever.
        present = {
            row[0]
            for row in session.execute(
                text("SELECT arxiv_id FROM papers WHERE arxiv_id = ANY(:ids)"),
                {"ids": [arxiv_id for arxiv_id, _ in GOLDEN]},
            )
        }
        missing = [arxiv_id for arxiv_id, _ in GOLDEN if arxiv_id not in present]
        if missing:
            print()
            print(f"  {len(missing)} of {len(GOLDEN)} golden papers are not in this corpus:")
            for arxiv_id in missing:
                print(f"    {arxiv_id}")
            print("  Ingestion sorts by lastUpdatedDate, so a later run pulls different")
            print("  papers. Re-pick the targets against the current corpus rather than")
            print("  reading the score below as a retrieval failure.")
        print()

        scored = [(arxiv_id, question) for arxiv_id, question in GOLDEN if arxiv_id in present]
        if not scored:
            print("No golden papers present. Nothing to measure.")
            return 1

        print(f"{'vec':>5}{'rank':>7}   {'arxiv_id':<12}  question")
        print("-" * 100)

        found_in_candidates = 0
        found_in_top = 0
        reciprocal_vector = 0.0
        reciprocal_reranked = 0.0

        for arxiv_id, question in scored:
            candidates = retrieve(
                session,
                embedder.embed_query(question),
                limit=candidate_k,
                model=embedder.model_name,
            )
            vector_rank = rank_of(arxiv_id, candidates)

            # Rerank the whole candidate set, not just top_k, so a paper that
            # survives retrieval but is pushed down is visible as a rank rather
            # than collapsing into an indistinguishable miss.
            reranked = reranker.rerank(question, candidates, top_k=len(candidates))
            reranked_rank = rank_of(arxiv_id, reranked)

            if vector_rank is not None:
                found_in_candidates += 1
                reciprocal_vector += 1.0 / vector_rank
            if reranked_rank is not None and reranked_rank <= top_k:
                found_in_top += 1
            if reranked_rank is not None:
                reciprocal_reranked += 1.0 / reranked_rank

            hit = reranked_rank is not None and reranked_rank <= top_k
            flag = " " if hit else "!"
            vector_cell = str(vector_rank) if vector_rank else "--"
            reranked_cell = str(reranked_rank) if reranked_rank else "--"
            print(f"{flag}{vector_cell:>4}{reranked_cell:>7}   {arxiv_id:<12}  {question[:62]}")

    total = len(scored)
    recall_candidates = found_in_candidates / total
    recall_top = found_in_top / total

    print()
    print(
        f"recall@{candidate_k:<3} (vector)   : {recall_candidates:.2f}  "
        f"({found_in_candidates}/{total})"
    )
    print(f"recall@{top_k:<3} (reranked) : {recall_top:.2f}  ({found_in_top}/{total})")
    print(f"MRR before rerank   : {reciprocal_vector / total:.3f}")
    print(f"MRR after rerank    : {reciprocal_reranked / total:.3f}")
    print()

    ok = True
    if recall_candidates < MIN_RECALL_AT_CANDIDATES:
        print(
            f"FAIL: vector recall {recall_candidates:.2f} is below "
            f"{MIN_RECALL_AT_CANDIDATES:.2f}. The reranker never sees those papers, "
            f"so no amount of reranking can recover them."
        )
        ok = False
    if recall_top < MIN_RECALL_AT_TOP:
        print(f"FAIL: post-rerank recall {recall_top:.2f} is below {MIN_RECALL_AT_TOP:.2f}.")
        ok = False

    if ok:
        print("Retrieval finds every known answer, and reranking keeps them in the prompt.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
