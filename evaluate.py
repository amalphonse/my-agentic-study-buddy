#!/usr/bin/env python3
"""Score the Study Buddy against a question set and save a JSON report.

    python evaluate.py                                  # uses eval_questions_demo.json
    python evaluate.py --k 5 --out results_k5.json      # try a different setting
"""

import argparse

from buddy.cli import build_buddy, build_v2
from buddy.config import EMBEDDING_OPTIONS, Settings
from buddy.evaluation import evaluate, load_cases, report_settings, save_report


def main():
    d = Settings.from_env()
    p = argparse.ArgumentParser(description="Evaluate the Smart Study Buddy")
    p.add_argument("--questions", default="eval_questions_demo.json")
    p.add_argument("--out", default="eval_results.json")
    p.add_argument("--index", default=d.index_name)
    p.add_argument("--embeddings", choices=EMBEDDING_OPTIONS, default=d.embeddings)
    p.add_argument("--model", default=d.llm_model)
    p.add_argument("--k", type=int, default=d.k)
    p.add_argument(
        "--pipeline",
        choices=["v1", "v1_rerank", "v1_hybrid_rerank", "v2"],
        default="v1",
        help="v1 = dense top-k; v1_rerank = dense + rerank; v1_hybrid_rerank = BM25+dense (RRF) + rerank; v2 = router + agents (retrieval per --retrieval, default hybrid) + rerank",
    )
    p.add_argument("--retrieval", choices=["dense", "hybrid"], default=None, help="override retrieval for --pipeline v2")
    p.add_argument("--notes-dir", default=None, help="folder the index was built from (needed for hybrid)")
    args = p.parse_args()

    settings = d
    settings.index_name, settings.embeddings = args.index, args.embeddings
    settings.llm_model, settings.k = args.model, args.k
    if args.notes_dir:
        settings.notes_dir = args.notes_dir
    settings.reranker = "none" if args.pipeline == "v1" else "local"
    if args.pipeline == "v1_hybrid_rerank":
        settings.retrieval = "hybrid"
    elif args.pipeline in ("v1", "v1_rerank"):
        settings.retrieval = "dense"
    elif args.retrieval:  # v2: default comes from settings (hybrid); --retrieval dense ablates it
        settings.retrieval = args.retrieval

    cases = load_cases(args.questions)
    buddy = build_v2(settings) if args.pipeline == "v2" else build_buddy(settings)
    print(f"\nEvaluating {len(cases)} questions (pipeline={args.pipeline}, retrieval={settings.retrieval}, model={settings.llm_model})")
    summary, results = evaluate(buddy, cases)

    print("\nSummary")
    for key, value in summary.items():
        print(f"  {key:20} {value}")
    from buddy.observability import shutdown

    shutdown()
    save_report(args.out, summary, results, {**report_settings(settings), "pipeline": args.pipeline})
    print(f"\n[ok] Full report saved to {args.out}")


if __name__ == "__main__":
    main()
