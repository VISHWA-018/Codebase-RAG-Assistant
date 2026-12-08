"""
RAG Evaluation Module (Phase 6).

Measures genuine retrieval quality across strategies:
  - Precision@K
  - Recall@K
  - Mean Reciprocal Rank (MRR)
  - Retrieval latency (ms)
  - Citation accuracy
  - Answer faithfulness (optional, when LLM synthesis is enabled & API key present)
  - Retrieval failure diagnostics

Never fabricates evaluation metrics: all numbers come from executing the
actual retriever over a reproducible evaluation dataset.
"""

from __future__ import annotations

import os
import re
import time
import uuid
from typing import Any

from src.config import is_llm_configured, resolve_llm_provider
from src.indexing.vector_store import VectorStore
from src.parsing.chunker import CodeChunk
from src.retrieval.retriever import HybridRetriever
from src.retrieval.symbol_index import SymbolIndex
from src.storage.index_store import save_eval_run, utc_now_iso
from src.synthesis.llm import _sanitize_error_text, synthesize_answer

CITATION_PATTERN = re.compile(r"([\w./-]+\.(?:py|pyi|js|jsx|ts|tsx|go|java)):(\d+)(?:-(\d+))?")


def generate_benchmark_dataset(chunks: list[CodeChunk], max_cases: int = 12) -> list[dict[str, Any]]:
    """
    Build a deterministic, reproducible evaluation dataset grounded in the
    currently indexed repository's actual symbols, files, and call-graph edges.
    """
    non_preamble = [c for c in chunks if c.node_type != "module_preamble"]
    if not non_preamble:
        return []

    dataset: list[dict[str, Any]] = []
    seen_questions: set[str] = set()

    def add_case(case_id: str, category: str, question: str, exp_symbols: list[str], exp_files: list[str]) -> None:
        if question in seen_questions or len(dataset) >= max_cases:
            return
        seen_questions.add(question)
        dataset.append({
            "id": case_id,
            "category": category,
            "question": question,
            "expected_symbols": sorted(set(exp_symbols)),
            "expected_files": sorted(set(exp_files)),
        })

    # 1. Symbol lookup cases
    for idx, c in enumerate(sorted(non_preamble, key=lambda x: (len(x.docstring or ""), x.complexity), reverse=True)):
        if len([d for d in dataset if d["category"] == "symbol"]) >= max(2, max_cases // 4):
            break
        add_case(
            f"sym-{idx+1}",
            "symbol",
            f"Explain `{c.symbol_name}`",
            [c.symbol_path],
            [c.file_path],
        )

    # 2. Dependency cases (functions with known callers/callees)
    dep_candidates = [c for c in non_preamble if c.called_by]
    for idx, c in enumerate(sorted(dep_candidates, key=lambda x: len(x.called_by), reverse=True)):
        if len([d for d in dataset if d["category"] == "dependency"]) >= max(2, max_cases // 4):
            break
        add_case(
            f"dep-{idx+1}",
            "dependency",
            f"What calls `{c.symbol_name}`?",
            [c.symbol_path] + list(c.called_by),
            [c.file_path],
        )

    # 3. Module explanation cases
    files = sorted({c.file_path for c in non_preamble})
    for idx, fp in enumerate(files):
        if len([d for d in dataset if d["category"] == "module"]) >= max(2, max_cases // 4):
            break
        file_syms = [c.symbol_path for c in non_preamble if c.file_path == fp]
        add_case(
            f"mod-{idx+1}",
            "module",
            f"Explain the logic in {fp}",
            file_syms,
            [fp],
        )

    # 4. Conceptual cases derived from documented functions/classes
    doc_candidates = [c for c in non_preamble if c.docstring and len(c.docstring) > 12]
    for idx, c in enumerate(doc_candidates):
        if len(dataset) >= max_cases:
            break
        clean_doc = c.docstring.rstrip(".").strip()
        add_case(
            f"con-{idx+1}",
            "conceptual",
            f"Where is {clean_doc[0].lower() + clean_doc[1:]} implemented?",
            [c.symbol_path],
            [c.file_path],
        )

    # Fill remaining slots if needed with symbol-based conceptual questions
    for idx, c in enumerate(non_preamble):
        if len(dataset) >= max_cases:
            break
        words = c.symbol_name.replace("_", " ").strip()
        add_case(
            f"con-fill-{idx+1}",
            "conceptual",
            f"How does the codebase handle {words}?",
            [c.symbol_path],
            [c.file_path],
        )

    return dataset


def _is_hit_relevant(hit: dict[str, Any], expected_symbols: set[str], expected_files: set[str]) -> bool:
    meta = hit.get("metadata", {})
    sym_path = meta.get("symbol_path", "")
    sym_name = meta.get("symbol_name", "")
    file_path = meta.get("file_path", "")
    if sym_path in expected_symbols or sym_name in expected_symbols:
        return True
    if not expected_symbols and file_path in expected_files:
        return True
    # Also allow matching if expected_files is set and symbol belongs to expected file when category is module
    return False


def _verify_citations(answer: str, chunks: list[CodeChunk]) -> tuple[float | None, int, int]:
    """
    Verify file:line citations in an LLM answer against indexed chunks.
    Returns (accuracy_or_none, valid_count, total_count).
    """
    matches = CITATION_PATTERN.findall(answer)
    if not matches:
        return None, 0, 0
    by_file: dict[str, list[CodeChunk]] = {}
    for c in chunks:
        by_file.setdefault(c.file_path, []).append(c)

    valid = 0
    for fpath, start_s, end_s in matches:
        norm = fpath.replace("\\", "/").lstrip("./")
        start_i = int(start_s)
        end_i = int(end_s) if end_s else start_i
        # Match exact path or suffix
        matched_chunks = by_file.get(norm)
        if matched_chunks is None:
            matched_chunks = [c for fp, clist in by_file.items() if fp.endswith(f"/{norm}") or fp == norm for c in clist]
        if any(c.start_line <= end_i and c.end_line >= start_i for c in matched_chunks):
            valid += 1
    return round(valid / len(matches), 4), valid, len(matches)


def _compute_answer_faithfulness(answer: str, retrieved_chunks: list[dict[str, Any]]) -> float:
    """
    Compute lexical/identifier grounding ratio: fraction of backticked code
    identifiers in the answer that actually appear in the retrieved chunks.
    """
    cited_tokens = set(re.findall(r"`([A-Za-z_][A-Za-z0-9_./-]*)`", answer))
    if not cited_tokens:
        # Fall back to content-word overlap if no backticks were used
        ans_words = {w.lower() for w in re.findall(r"[A-Za-z_]{4,}", answer)}
        ctx_text = " ".join(c.get("code", "") + " " + c.get("metadata", {}).get("file_path", "") for c in retrieved_chunks).lower()
        ctx_words = {w for w in re.findall(r"[A-Za-z_]{4,}", ctx_text)}
        if not ans_words:
            return 0.0
        return round(len(ans_words & ctx_words) / len(ans_words), 4)

    ctx_blob = "\n".join(
        f"{c.get('metadata', {}).get('file_path', '')} {c.get('metadata', {}).get('symbol_path', '')} {c.get('code', '')}"
        for c in retrieved_chunks
    )
    grounded = sum(1 for tok in cited_tokens if tok in ctx_blob or tok.split(":")[0] in ctx_blob)
    return round(grounded / len(cited_tokens), 4)


def run_evaluation_experiment(
    vector_store: VectorStore,
    chunks: list[CodeChunk],
    persist_dir,
    dataset: list[dict[str, Any]] | None = None,
    strategies: list[str] | None = None,
    top_k: int = 6,
    evaluate_answers: bool = False,
    model: str | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    """
    Execute a reproducible RAG evaluation experiment across retrieval strategies
    and store the results in `eval_runs.json`.
    """
    eval_dataset = dataset if dataset else generate_benchmark_dataset(chunks, max_cases=12)
    if not eval_dataset:
        raise ValueError("Cannot run evaluation: no benchmark cases could be constructed from indexed chunks.")

    strategy_list = strategies or ["auto", "hybrid", "semantic", "bm25", "no_rerank"]
    symbol_index = SymbolIndex(chunks)
    retriever = HybridRetriever(vector_store, symbol_index)

    resolved_provider = resolve_llm_provider(provider)
    has_key = is_llm_configured(resolved_provider)
    should_eval_llm = bool(evaluate_answers and has_key)

    strategy_results: list[dict[str, Any]] = []
    all_failures: list[dict[str, Any]] = []
    total_llm_success = 0
    total_llm_errors = 0
    total_llm_skipped = 0

    for strat in strategy_list:
        precisions: list[float] = []
        recalls: list[float] = []
        rrs: list[float] = []
        latencies_ms: list[float] = []
        cit_scores: list[float] = []
        faith_scores: list[float] = []
        case_details: list[dict[str, Any]] = []
        strat_llm_success = 0
        strat_llm_errors = 0
        strat_llm_skipped = 0

        # Map `"hybrid"` to conceptual hybrid search (forces semantic+BM25+rerank)
        retriever_strategy = "conceptual" if strat == "hybrid" else strat

        for case in eval_dataset:
            question = case["question"]
            exp_symbols = set(case.get("expected_symbols") or [])
            exp_files = set(case.get("expected_files") or [])

            t0 = time.perf_counter()
            res = retriever.retrieve(question, top_k=top_k, strategy=retriever_strategy)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            top_hits = res.chunks[:top_k]
            retrieved_symbols = [h.get("metadata", {}).get("symbol_path", "") for h in top_hits]
            retrieved_files = [h.get("metadata", {}).get("file_path", "") for h in top_hits]

            # Match each expected symbol (or file if module query)
            matched_expected: set[str] = set()
            relevant_hit_count = 0
            first_rel_rank: int | None = None

            for rank_idx, hit in enumerate(top_hits, start=1):
                meta = hit.get("metadata", {})
                sp = meta.get("symbol_path", "")
                sn = meta.get("symbol_name", "")
                fp = meta.get("file_path", "")

                hit_is_rel = False
                if sp in exp_symbols or sn in exp_symbols:
                    hit_is_rel = True
                    matched_expected.add(sp if sp in exp_symbols else sn)
                elif fp in exp_files and case.get("category") == "module":
                    hit_is_rel = True
                    if sp in exp_symbols:
                        matched_expected.add(sp)
                elif not exp_symbols and fp in exp_files:
                    hit_is_rel = True
                    matched_expected.add(fp)

                if hit_is_rel:
                    relevant_hit_count += 1
                    if first_rel_rank is None:
                        first_rel_rank = rank_idx

            denom_p = max(1, min(top_k, len(top_hits))) if top_hits else 1
            precision = relevant_hit_count / denom_p if top_hits else 0.0
            denom_r = len(exp_symbols) if exp_symbols else max(1, len(exp_files))
            recall = min(1.0, len(matched_expected) / denom_r)
            rr = (1.0 / first_rel_rank) if first_rel_rank is not None else 0.0

            precisions.append(precision)
            recalls.append(recall)
            rrs.append(rr)

            # Citation accuracy: verify retrieved chunk metadata exists in index (and LLM citations if enabled)
            case_cit_acc: float | None = None
            case_faith: float | None = None
            case_llm_error: str | None = None
            if should_eval_llm:
                if not top_hits:
                    strat_llm_skipped += 1
                    total_llm_skipped += 1
                else:
                    try:
                        ans = synthesize_answer(question, top_hits, model=model, provider=resolved_provider)
                        c_acc, _, _ = _verify_citations(ans, chunks)
                        if c_acc is not None:
                            case_cit_acc = c_acc
                            cit_scores.append(c_acc)
                        case_faith = _compute_answer_faithfulness(ans, top_hits)
                        faith_scores.append(case_faith)
                        strat_llm_success += 1
                        total_llm_success += 1
                    except Exception as exc:
                        case_cit_acc = None
                        case_faith = None
                        case_llm_error = _sanitize_error_text(
                            str(exc),
                            os.getenv("GEMINI_API_KEY", ""),
                            os.getenv("ANTHROPIC_API_KEY", ""),
                            os.getenv("OPENAI_API_KEY", ""),
                        )
                        strat_llm_errors += 1
                        total_llm_errors += 1
            else:
                # Ground-truth citation validity of retrieved chunks themselves
                valid_chunks = sum(
                    1 for h in top_hits
                    if any(
                        c.file_path == h.get("metadata", {}).get("file_path")
                        and c.start_line == h.get("metadata", {}).get("start_line")
                        for c in chunks
                    )
                )
                case_cit_acc = round(valid_chunks / len(top_hits), 4) if top_hits else 0.0
                cit_scores.append(case_cit_acc)

            failed = rr == 0.0 or recall < 0.5
            detail = {
                "case_id": case["id"],
                "category": case.get("category", "custom"),
                "question": question,
                "precision_at_k": round(precision, 4),
                "recall_at_k": round(recall, 4),
                "reciprocal_rank": round(rr, 4),
                "latency_ms": round(elapsed_ms, 2),
                "citation_accuracy": case_cit_acc,
                "answer_faithfulness": case_faith,
                "llm_error": case_llm_error,
                "expected_symbols": sorted(exp_symbols),
                "retrieved_symbols": retrieved_symbols,
                "retrieved_files": retrieved_files,
                "failed": failed,
            }
            case_details.append(detail)
            if failed:
                all_failures.append({"strategy": strat, **detail})

        sorted_lat = sorted(latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
        strategy_results.append({
            "strategy": strat,
            "top_k": top_k,
            "num_cases": len(eval_dataset),
            "precision_at_k": round(sum(precisions) / len(precisions), 4),
            "recall_at_k": round(sum(recalls) / len(recalls), 4),
            "mrr": round(sum(rrs) / len(rrs), 4),
            "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
            "p95_latency_ms": round(sorted_lat[p95_idx], 2),
            "citation_accuracy": round(sum(cit_scores) / len(cit_scores), 4) if cit_scores else None,
            "answer_faithfulness": round(sum(faith_scores) / len(faith_scores), 4) if faith_scores else None,
            "llm_success_count": strat_llm_success,
            "llm_error_count": strat_llm_errors,
            "llm_skipped_count": strat_llm_skipped,
            "failure_count": sum(1 for d in case_details if d["failed"]),
            "cases": case_details,
        })

    if not evaluate_answers or resolved_provider == "retrieval_only":
        llm_status = "disabled"
        llm_note = "Answer evaluation disabled (retrieval-only mode)."
    elif not has_key:
        llm_status = "no_api_key"
        llm_note = f"No API key configured for provider '{resolved_provider}'; answer faithfulness not evaluated."
    elif total_llm_errors > 0:
        llm_status = "partial_error" if total_llm_success > 0 else "error"
        llm_note = (
            f"Partial LLM evaluation with {resolved_provider}: "
            f"{total_llm_success} succeeded, {total_llm_errors} failed due to rate limits or API errors."
        )
    else:
        llm_status = "completed"
        llm_note = f"Answer faithfulness evaluated with {resolved_provider} ({total_llm_success} call(s) succeeded)."

    run_record = {
        "run_id": uuid.uuid4().hex[:10],
        "timestamp": utc_now_iso(),
        "top_k": top_k,
        "dataset_size": len(eval_dataset),
        "llm_evaluated": should_eval_llm,
        "llm_provider": resolved_provider,
        "llm_status": llm_status,
        "llm_success_count": total_llm_success,
        "llm_error_count": total_llm_errors,
        "llm_skipped_count": total_llm_skipped,
        "llm_note": llm_note,
        "strategies": strategy_results,
        "failures": all_failures,
        "dataset": eval_dataset,
    }
    save_eval_run(persist_dir, run_record)
    return run_record
