"""Reproducible evaluation runner for the current delivery-operations-rag pipeline.

Loads and executes the exact pipeline definitions from ``rag_pipeline.ipynb``
(without modifying the notebook), runs the test questions defined in
``evaluation/test_questions.json``, measures retrieval and end-to-end latency,
and writes full auditable results to ``evaluation/raw_results.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import resource
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PIPELINE_CELL_MARKERS = (
    "knowledge_base =",
    "IndexFlatL2",
    "def retrieve_context(",
    "def generate_rag_response(",
)


def extract_rule_label(document: str) -> str | None:
    """Return the 'Regra N' prefix from a knowledge base document, if present."""
    match = re.match(r"^(Regra\s+\d+):", document.strip())
    return match.group(1) if match else None


def read_process_memory_mb() -> dict[str, float | None]:
    """Read current RSS and peak RSS (VmHWM) in MiB for this process."""
    rss_kb: int | None = None
    hwm_kb: int | None = None
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split(":", 1)[1].strip().split()
                if parts:
                    rss_kb = int(parts[0])
            elif line.startswith("VmHWM:"):
                parts = line.split(":", 1)[1].strip().split()
                if parts:
                    hwm_kb = int(parts[0])

    peak_rss_mb: float | None
    if hwm_kb is not None:
        peak_rss_mb = round(hwm_kb / 1024.0, 2)
    else:
        ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss_mb = round(ru_maxrss / 1024.0, 2) if ru_maxrss else None

    return {
        "rss_mb": round(rss_kb / 1024.0, 2) if rss_kb is not None else None,
        "peak_rss_mb": peak_rss_mb,
    }


def read_total_ram_mb() -> float | None:
    """Read total system RAM (MemTotal) in MiB from /proc/meminfo."""
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.exists():
        for line in meminfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split(":", 1)[1].strip().split()
                if parts:
                    return round(int(parts[0]) / 1024.0, 2)
    return None


def load_pipeline_from_notebook(
    notebook_path: Path,
) -> tuple[dict[str, Any], float, float]:
    """Execute the pipeline definition cells from rag_pipeline.ipynb."""
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    namespace: dict[str, Any] = {}
    generator_load_time_s = 0.0

    t0 = time.perf_counter()
    for idx, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if not any(marker in source for marker in PIPELINE_CELL_MARKERS):
            continue
        compiled = compile(source, f"{notebook_path.name}#cell_{idx}", "exec")
        is_generator_cell = "def generate_rag_response(" in source
        cell_t0 = time.perf_counter() if is_generator_cell else 0.0
        exec(compiled, namespace)
        if is_generator_cell:
            generator_load_time_s += time.perf_counter() - cell_t0
    load_time_s = time.perf_counter() - t0

    required_symbols = ("knowledge_base", "retrieve_context", "generate_rag_response")
    missing = [name for name in required_symbols if name not in namespace]
    if missing:
        raise RuntimeError(
            f"Pipeline symbols not found in {notebook_path}: {', '.join(missing)}"
        )

    return namespace, load_time_s, generator_load_time_s


def collect_environment_info(namespace: dict[str, Any]) -> dict[str, Any]:
    """Capture hardware and software versions for reproducibility."""
    import faiss
    import sentence_transformers
    import torch
    import transformers

    generator = namespace.get("generator")
    generator_device = str(getattr(generator, "device", "unknown"))
    generator_obj = getattr(generator, "model", None)
    generator_model = str(getattr(generator_obj, "name_or_path", "unknown"))
    generator_dtype = str(getattr(generator_obj, "dtype", "unknown"))
    generator_num_parameters = (
        int(sum(p.numel() for p in generator_obj.parameters()))
        if generator_obj is not None
        else None
    )

    cpu_model = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "ram_total_mb": read_total_ram_mb(),
        "cuda_available": torch.cuda.is_available(),
        "generator_device": generator_device,
        "generator_model": generator_model,
        "generator_dtype": generator_dtype,
        "generator_num_parameters": generator_num_parameters,
        "packages": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "sentence_transformers": sentence_transformers.__version__,
            "faiss": getattr(faiss, "__version__", "unknown"),
        },
    }


def run_evaluation(
    notebook_path: Path,
    questions_path: Path,
    output_path: Path,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Run all test questions against the notebook pipeline and persist raw results."""
    print(f"Carregando pipeline atual de {notebook_path}...")
    namespace, load_time_s, generator_load_time_s = load_pipeline_from_notebook(
        notebook_path
    )
    mem_after_load = read_process_memory_mb()
    print(
        f"Pipeline inicializado em {load_time_s:.2f}s "
        f"(gerador: {generator_load_time_s:.2f}s, RSS: {mem_after_load['rss_mb']} MiB).\n"
    )

    # Instrument retrieve_context non-invasively to split retrieval vs generation time
    original_retrieve = namespace["retrieve_context"]
    last_retrieval_time: dict[str, float] = {"seconds": 0.0}

    def timed_retrieve_context(query: str, top_k: int = 1) -> list[dict[str, Any]]:
        t_start = time.perf_counter()
        res = original_retrieve(query, top_k=top_k)
        last_retrieval_time["seconds"] = time.perf_counter() - t_start
        return res

    namespace["retrieve_context"] = timed_retrieve_context
    generate_rag_response = namespace["generate_rag_response"]

    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    effective_threshold: float | None = (
        threshold if threshold is not None else namespace.get("L2_DISTANCE_THRESHOLD")
    )

    for item in questions:
        qid = item["id"]
        query = item["query"]
        expected_rule = item.get("expected_rule")
        category = item.get("category", "geral")

        last_retrieval_time["seconds"] = 0.0
        t_start = time.perf_counter()
        if threshold is not None:
            response = generate_rag_response(query, max_l2_distance=threshold)
        else:
            response = generate_rag_response(query)
        total_time_s = time.perf_counter() - t_start

        retrieval_time_s = last_retrieval_time["seconds"]
        generation_time_s = max(0.0, total_time_s - retrieval_time_s)
        retrieved_rule = extract_rule_label(response["context"])
        retrieval_hit = (
            (retrieved_rule == expected_rule) if expected_rule is not None else None
        )
        abstained = bool(response.get("abstained", False))
        if "l2_threshold" in response:
            effective_threshold = response["l2_threshold"]

        record = {
            "id": qid,
            "category": category,
            "query": query,
            "expected_rule": expected_rule,
            "retrieved_rule": retrieved_rule,
            "retrieval_hit": retrieval_hit,
            "l2_distance": round(float(response["l2_distance"]), 4),
            "abstained": abstained,
            "context": response["context"],
            "answer": response["answer"].strip(),
            "retrieval_time_s": round(retrieval_time_s, 4),
            "generation_time_s": round(generation_time_s, 4),
            "total_time_s": round(total_time_s, 4),
        }
        results.append(record)

        print(
            f"[{qid}] ({category}) total={record['total_time_s']:.3f}s "
            f"(ret={record['retrieval_time_s']:.3f}s, gen={record['generation_time_s']:.3f}s) "
            f"| esperado={expected_rule} | recuperado={retrieved_rule} (L2={record['l2_distance']:.4f}) "
            f"| abstained={abstained}"
        )
        print(f"    Pergunta: {query}")
        print(f"    Resposta: {record['answer']}\n")

    mem_after_eval = read_process_memory_mb()
    total_times = [r["total_time_s"] for r in results]
    retrieval_times = [r["retrieval_time_s"] for r in results]
    generation_times = [r["generation_time_s"] for r in results]

    in_scope = [r for r in results if r["expected_rule"] is not None]
    out_of_scope = [r for r in results if r["expected_rule"] is None]
    retrieval_hits = sum(1 for r in in_scope if r["retrieval_hit"])

    llm_times = [r["total_time_s"] for r in results if not r["abstained"]]
    abstained_times = [r["total_time_s"] for r in results if r["abstained"]]

    summary = {
        "total_questions": len(results),
        "in_scope_questions": len(in_scope),
        "out_of_scope_questions": len(out_of_scope),
        "l2_threshold": effective_threshold,
        "abstentions_total": sum(1 for r in results if r["abstained"]),
        "abstentions_in_scope": sum(1 for r in in_scope if r["abstained"]),
        "abstentions_out_of_scope": sum(1 for r in out_of_scope if r["abstained"]),
        "llm_calls": len(llm_times),
        "retrieval_hits_top1": retrieval_hits,
        "retrieval_hit_rate_top1": round(retrieval_hits / len(in_scope), 4)
        if in_scope
        else None,
        "model_load_and_index_time_s": round(load_time_s, 4),
        "generator_load_time_s": round(generator_load_time_s, 4),
        "rss_after_load_mb": mem_after_load["rss_mb"],
        "rss_after_eval_mb": mem_after_eval["rss_mb"],
        "peak_rss_mb": mem_after_eval["peak_rss_mb"],
        "avg_response_time_s": round(statistics.mean(total_times), 4),
        "median_response_time_s": round(statistics.median(total_times), 4),
        "min_response_time_s": round(min(total_times), 4),
        "max_response_time_s": round(max(total_times), 4),
        "avg_retrieval_time_s": round(statistics.mean(retrieval_times), 4),
        "avg_generation_time_s": round(statistics.mean(generation_times), 4),
        "avg_response_time_llm_s": round(statistics.mean(llm_times), 4)
        if llm_times
        else None,
        "avg_response_time_abstained_s": round(statistics.mean(abstained_times), 4)
        if abstained_times
        else None,
    }

    env_info = collect_environment_info(namespace)
    payload = {
        "environment": env_info,
        "knowledge_base_size": len(namespace["knowledge_base"]),
        "summary": summary,
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("=== Resumo da Execução ===")
    print(
        f"Modelo gerador: {env_info['generator_model']} "
        f"(dtype={env_info['generator_dtype']}, device={env_info['generator_device']})"
    )
    print(
        f"Carregamento total + índice FAISS: {summary['model_load_and_index_time_s']:.3f}s "
        f"(gerador: {summary['generator_load_time_s']:.3f}s)"
    )
    print(
        f"Memória RSS após carga: {summary['rss_after_load_mb']} MiB | "
        f"Pico RSS (VmHWM): {summary['peak_rss_mb']} MiB"
    )
    print(f"Total de perguntas: {summary['total_questions']}")
    print(f"Limiar L2 efetivo: {summary['l2_threshold']}")
    print(
        f"Abstenções (L2 > limiar): {summary['abstentions_total']}/{summary['total_questions']} "
        f"(na base: {summary['abstentions_in_scope']}/{summary['in_scope_questions']}, "
        f"fora da base: {summary['abstentions_out_of_scope']}/{summary['out_of_scope_questions']})"
    )
    print(
        f"Acerto de recuperação (Top-1, perguntas na base): "
        f"{retrieval_hits}/{len(in_scope)} ({summary['retrieval_hit_rate_top1'] * 100:.1f}%)"
    )
    print(
        f"Tempo médio de resposta: {summary['avg_response_time_s']:.3f}s "
        f"(mediana: {summary['median_response_time_s']:.3f}s, "
        f"min: {summary['min_response_time_s']:.3f}s, "
        f"max: {summary['max_response_time_s']:.3f}s)"
    )
    print(
        f"  - Recuperação média (FAISS): {summary['avg_retrieval_time_s']:.4f}s\n"
        f"  - Geração média (LLM):       {summary['avg_generation_time_s']:.3f}s"
    )
    if summary["avg_response_time_llm_s"] is not None:
        print(
            f"  - Média chamadas ao LLM ({summary['llm_calls']}): "
            f"{summary['avg_response_time_llm_s']:.3f}s"
        )
    if summary["avg_response_time_abstained_s"] is not None:
        print(
            f"  - Média abstenções ({summary['abstentions_total']}): "
            f"{summary['avg_response_time_abstained_s']:.4f}s"
        )
    print(f"Resultados brutos salvos em: {output_path}")

    return payload


def parse_args(argv: list[str]) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Avaliação reproduzível do pipeline atual em rag_pipeline.ipynb."
    )
    parser.add_argument(
        "--notebook",
        type=Path,
        default=repo_root / "rag_pipeline.ipynb",
        help="Caminho para o notebook do pipeline RAG.",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=repo_root / "evaluation" / "test_questions.json",
        help="Caminho para o JSON de perguntas de teste.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "evaluation" / "raw_results.json",
        help="Caminho para salvar os resultados brutos em JSON.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Limiar máximo de distância L2 (usa o padrão do notebook se omitido).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    run_evaluation(
        args.notebook,
        args.questions,
        args.output,
        threshold=args.threshold,
    )
