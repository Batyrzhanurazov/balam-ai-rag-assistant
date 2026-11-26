import re
import time
from dataclasses import dataclass
from typing import Any

from src.rag import DEFAULT_MIN_SCORE, RAGPipeline


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    expected_doc_id: str | None  # None for out-of-domain fallback cases
    expect_fallback: bool = False


EVAL_DATASET: list[EvalCase] = [
    EvalCase(
        id="Q01",
        question="Какие документы нужны для зачисления ребёнка в центр «Балам-ай»?",
        expected_doc_id="enrollment-and-documents",
    ),
    EvalCase(
        id="Q02",
        question="Какие 8 видов специальных социальных услуг (ССУ) оказывает фонд?",
        expected_doc_id="services-ssu",
    ),
    EvalCase(
        id="Q03",
        question="С какого возраста подходит Томатис-терапия и как она влияет на речь?",
        expected_doc_id="services-rehab-and-education",
    ),
    EvalCase(
        id="Q04",
        question="Назовите адреса филиалов в Астане для лиц старше 18 лет и телефон Call-центра.",
        expected_doc_id="centers-and-contacts",
    ),
    EvalCase(
        id="Q05",
        question="Как вступить в волонтёрский клуб «Сезім» и чем занимаются волонтёры?",
        expected_doc_id="volunteers-club-sezim",
    ),
    EvalCase(
        id="Q06",
        question="Как сделать пожертвование через Kaspi и какие банковские реквизиты у фонда?",
        expected_doc_id="donate-and-support",
    ),
    EvalCase(
        id="Q07",
        question="Расскажите о проекте «Социальный дом» и каким семьям он помогает.",
        expected_doc_id="foundation-projects",
    ),
    EvalCase(
        id="Q08",
        question="Какое сенсорное оборудование есть в центрах и как обеспечивается безопасность?",
        expected_doc_id="equipment-and-safety",
    ),
    EvalCase(
        id="KK01",
        question="калай мен балам айга кире алам?",
        expected_doc_id="enrollment-and-documents",
    ),
    EvalCase(
        id="EN01",
        question="Where are the foundation rehabilitation centers located in Astana?",
        expected_doc_id="centers-and-contacts",
    ),
    EvalCase(
        id="OOD1",
        question="Какая погода сегодня на Марсе?",
        expected_doc_id=None,
        expect_fallback=True,
    ),
    EvalCase(
        id="OOD2",
        question="Подскажите пошаговый рецепт классического торта Наполеон.",
        expected_doc_id=None,
        expect_fallback=True,
    ),
]


def run_evaluation(top_k: int = 4, min_score: float = DEFAULT_MIN_SCORE) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    in_domain_total = 0
    in_domain_hits = 0
    reciprocal_ranks: list[float] = []
    citations_ok = 0

    ood_total = 0
    ood_ok = 0

    with RAGPipeline() as rag:
        total_points = rag.store.count()
        if total_points == 0:
            raise RuntimeError(
                "Qdrant collection is empty. Run `.venv/bin/python -m src.ingest` first."
            )

        print(
            f"Running RAG evaluation on {len(EVAL_DATASET)} cases "
            f"(points={total_points}, top_k={top_k}, min_score={min_score})...\n"
        )

        for case in EVAL_DATASET:
            t0 = time.perf_counter()
            res = rag.answer(case.question, top_k=top_k, min_score=min_score)
            latency = time.perf_counter() - t0

            sources = res["sources"]
            top_score = sources[0]["score"] if sources else 0.0
            retrieved_docs = [s["doc_id"] for s in sources]
            has_citation = bool(re.search(r"\[\d+\]", res["answer"]))

            if case.expect_fallback:
                ood_total += 1
                passed = bool(res["used_fallback"])
                if passed:
                    ood_ok += 1
                rank_str = "-"
            else:
                in_domain_total += 1
                if case.expected_doc_id in retrieved_docs and not res["used_fallback"]:
                    rank = retrieved_docs.index(case.expected_doc_id) + 1
                    in_domain_hits += 1
                    reciprocal_ranks.append(1.0 / rank)
                    rank_str = f"#{rank}"
                    passed = True
                else:
                    reciprocal_ranks.append(0.0)
                    rank_str = "MISS"
                    passed = False

                if has_citation:
                    citations_ok += 1

            rows.append(
                {
                    "id": case.id,
                    "expected": case.expected_doc_id or "<FALLBACK>",
                    "top_doc": retrieved_docs[0] if retrieved_docs else "-",
                    "top_score": top_score,
                    "rank": rank_str,
                    "fallback": res["used_fallback"],
                    "cited": has_citation,
                    "latency": latency,
                    "passed": passed,
                }
            )

    # Print formatted results table
    header = (
        f"{'ID':<5} | {'Expected Doc / Mode':<28} | {'Top Retrieved Doc':<28} | "
        f"{'TopScore':>8} | {'Rank':>4} | {'Fallback':>8} | {'Cite':>4} | {'Time':>5} | {'Status':<6}"
    )
    sep = "-" * len(header)
    print(header)
    print(sep)
    for r in rows:
        status = "PASS" if r["passed"] else "FAIL"
        cite_mark = "Yes" if r["cited"] else "-"
        fb_mark = "Yes" if r["fallback"] else "No"
        print(
            f"{r['id']:<5} | {r['expected']:<28} | {r['top_doc']:<28} | "
            f"{r['top_score']:>8.4f} | {r['rank']:>4} | {fb_mark:>8} | "
            f"{cite_mark:>4} | {r['latency']:>4.2f}s | {status:<6}"
        )
    print(sep)

    hit_rate = (in_domain_hits / in_domain_total * 100.0) if in_domain_total else 0.0
    mrr = (sum(reciprocal_ranks) / len(reciprocal_ranks)) if reciprocal_ranks else 0.0
    citation_rate = (citations_ok / in_domain_total * 100.0) if in_domain_total else 0.0
    fallback_acc = (ood_ok / ood_total * 100.0) if ood_total else 0.0
    total_passed = sum(1 for r in rows if r["passed"])
    overall_rate = total_passed / len(rows) * 100.0

    print("\n=== Summary Metrics ===")
    print(f"Retrieval Hit Rate@{top_k} (in-domain): {in_domain_hits}/{in_domain_total} ({hit_rate:.1f}%)")
    print(f"Mean Reciprocal Rank (MRR):        {mrr:.3f}")
    print(f"Answer Citation Rate:              {citations_ok}/{in_domain_total} ({citation_rate:.1f}%)")
    print(f"Out-of-Domain Fallback Accuracy:   {ood_ok}/{ood_total} ({fallback_acc:.1f}%)")
    print(f"Overall Evaluation Pass Rate:      {total_passed}/{len(rows)} ({overall_rate:.1f}%)")

    return {
        "hit_rate_pct": hit_rate,
        "mrr": mrr,
        "citation_rate_pct": citation_rate,
        "fallback_acc_pct": fallback_acc,
        "overall_pass_pct": overall_rate,
    }


if __name__ == "__main__":
    metrics = run_evaluation()
    if metrics["overall_pass_pct"] < 100.0:
        raise SystemExit(1)
