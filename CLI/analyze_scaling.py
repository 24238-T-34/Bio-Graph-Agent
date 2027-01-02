#!/usr/bin/env python3
"""Offline multi-paper scaling curve & Naive cumulative baseline analyzer for Bio-Graph Agent.

Zero LLM API calls; reuses eval_logger.estimate_tokens and PyMuPDF/fitz (for .pdf papers only).
Handles real pipeline_*.json and llm_trace.jsonl schemas defensively, including inferring
semantic LLM stages from system_prompt when stage == "ask_llm".
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime
import glob
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Ensure repository root is importable regardless of cwd
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_logger import estimate_tokens  # noqa: E402


# =====================================================================
# 1. Normalization & Heuristic Stage Classification
# =====================================================================
_DASH_TABLE = str.maketrans({
    "\u2010": "-", "\u2011": "-", "\u2012": "-",
    "\u2013": "-", "\u2014": "-", "\u2212": "-",
})
_INFERRED_RE = re.compile(r"\s*\((?:inferred|infferd|总结)\)\s*$", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")

_REL_MAP = {
    "正作用": "正作用", "positive": "正作用",
    "负作用": "负作用", "negative": "负作用",
    "相关": "相关", "关联": "相关", "related": "相关",
    "包含": "包含", "contain": "包含", "include": "包含",
}


def _norm_entity(name: Any) -> str:
    s = str(name or "").translate(_DASH_TABLE).strip()
    s = _INFERRED_RE.sub("", s).strip()
    return _SPACE_RE.sub(" ", s).lower()


def _norm_rel(rel: Any) -> str:
    r = _norm_entity(rel)
    return _REL_MAP.get(r, r)


def _triple_key(rel: Dict[str, Any]) -> Tuple[str, str, str]:
    s = _norm_entity(rel.get("source"))
    t = _norm_entity(rel.get("target"))
    r = _norm_rel(rel.get("relation"))
    if r == "相关" and s > t:
        s, t = t, s
    return (s, t, r)


def _parse_iso(ts: Any) -> Optional[datetime.datetime]:
    if not ts:
        return None
    s = str(ts).strip()
    if s.endswith("Z"):
        s = s[:-1]
    try:
        return datetime.datetime.fromisoformat(s)
    except ValueError:
        return None


def infer_trace_stage(raw_stage: str, system_prompt: str, user_content: str) -> Tuple[str, bool]:
    """Return (effective_stage, was_inferred). Preserves non-generic stage values verbatim."""
    st = str(raw_stage or "").strip()
    if st and st != "ask_llm":
        return st, False
    sp = str(system_prompt or "")
    uc = str(user_content or "")
    if (
        "align_global_entities" in sp
        or "生物信息学图谱融合专家" in sp
        or ("【现有知识库实体】" in sp and "【新提取的实体】" in sp)
        or "跨文献实体对齐" in sp
        or ("已有主图谱" in uc and "新抽取" in uc)
        or "映射表" in sp
    ):
        return "align_global_entities", True
    if (
        "生物医学知识图谱关系核验专家" in sp
        or "Step 2.5b" in sp
        or "evidence 原句" in sp
        or "严格依据 `evidence` 原句" in sp
        or "关系核验" in sp
    ):
        return "verify_relations_step2_5b", True
    if (
        "生物医学知识图谱实体去重专家" in sp
        or "多个切块并发提取并汇总" in sp
        or "同篇重复" in sp
        or "deduplicate" in sp.lower()
    ):
        return "dedup_entities_step2_5a", True
    if (
        "待检查候选节点" in sp
        or "内在分子状态分化" in sp
        or "分子状态分化" in sp
        or "SPLIT_STATE" in sp
        or ("parent_node" in sp and "splits" in sp)
    ):
        return "diagnose_state_splits", True
    if "图谱洗树" in sp or "FOLD_SYMMETRIC" in sp:
        return "diagnose_graph", True
    if "图谱清理专家" in sp or ("risk_level" in sp and "核心研究方向" in sp):
        return "prune_nodes_by_intent", True
    if "自我反思" in sp or "外科手术级" in sp or "初次提取的实体字典" in sp or "初次提取" in uc:
        return "entity_reflection_step1_5", True
    if (
        ("确定的实体字典" in sp and "source" in sp.lower())
        or "实体关系" in sp
        or "调控关系" in sp
        or ("relation" in sp.lower() and "source" in sp.lower())
    ):
        return "extract_relations", True
    if "生物实体" in sp or "standard_name" in sp:
        return "extract_entities_step1", True
    return st or "ask_llm", False


def _read_paper_text(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Paper file not found: {path}")
    if p.suffix.lower() == ".pdf":
        import fitz  # PyMuPDF

        doc = fitz.open(str(p))
        try:
            return "\n".join(page.get_text() for page in doc)
        finally:
            doc.close()
    return p.read_text(encoding="utf-8", errors="ignore")


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _discover_pipeline_logs(metrics_dir: Optional[str], explicit_logs: Optional[Sequence[str]]) -> List[Tuple[str, Dict[str, Any]]]:
    paths: List[str] = []
    if explicit_logs:
        paths.extend(explicit_logs)
    elif metrics_dir:
        base = Path(metrics_dir)
        if base.is_dir():
            paths.extend(str(p) for p in sorted(base.rglob("pipeline_*.json")))
        else:
            paths.extend(sorted(glob.glob(metrics_dir)))
    loaded = [(p, _load_json(p)) for p in paths]
    loaded.sort(key=lambda pair: str(pair[1].get("timestamp", "")))
    return loaded


def _load_trace_entries(trace_path: Optional[str]) -> List[Dict[str, Any]]:
    if not trace_path:
        return []
    entries: List[Dict[str, Any]] = []
    with open(trace_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            usage = rec.get("usage") if isinstance(rec.get("usage"), dict) else {}
            sys_p = str(rec.get("system_prompt") or "")
            usr_c = str(rec.get("user_content") or "")
            raw_resp = rec.get("raw_response")
            if raw_resp is None:
                raw_resp = rec.get("response") or rec.get("assistant_content") or ""
            eff_stage, inferred = infer_trace_stage(str(rec.get("stage", "")), sys_p, usr_c)
            p_tok = int(usage.get("prompt") or 0)
            c_tok = int(usage.get("completion") or 0)
            t_tok = int(usage.get("total") or (p_tok + c_tok))
            entries.append({
                "timestamp": rec.get("timestamp"),
                "dt": _parse_iso(rec.get("timestamp")),
                "raw_stage": str(rec.get("stage", "")),
                "stage": eff_stage,
                "stage_inferred": inferred,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": t_tok,
                "estimated": bool(usage.get("estimated", False)),
                "ok": bool(rec.get("ok", True)),
                "response_len": len(str(raw_resp)),
            })
    entries.sort(key=lambda e: str(e.get("timestamp") or ""))
    return entries


def _summarize_trace_by_stage(entries: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, Any]], int]:
    grouped: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    global_peak = 0
    for e in entries:
        grouped[e["stage"]].append(e)
        if e["prompt_tokens"] > global_peak:
            global_peak = e["prompt_tokens"]
    summary: Dict[str, Dict[str, Any]] = {}
    for stg, items in sorted(grouped.items()):
        prompts = [x["prompt_tokens"] for x in items]
        totals = [x["total_tokens"] for x in items]
        summary[stg] = {
            "calls": len(items),
            "stage_inferred": any(x["stage_inferred"] for x in items),
            "avg_prompt_tokens": round(sum(prompts) / len(prompts), 1) if prompts else 0.0,
            "peak_prompt_tokens": max(prompts) if prompts else 0,
            "sum_prompt_tokens": sum(prompts),
            "sum_total_tokens": sum(totals),
        }
    return summary, global_peak


def _bucket_trace_to_steps(
    entries: Sequence[Dict[str, Any]],
    pipeline_logs: Sequence[Tuple[str, Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Bucket trace entries into pipeline steps using [end - elapsed_sec, end] with ±1s tolerance.

    Inter-step `align_global_entities` traces (which run after pipeline.run returns) are
    attributed to the preceding step k's `alignment_prompt_tokens` without double counting.
    """
    n = len(pipeline_logs)
    buckets: List[Dict[str, Any]] = [
        {"peak_prompt_tokens": 0, "alignment_prompt_tokens": 0, "alignment_total_tokens": 0, "trace_calls": 0}
        for _ in range(n)
    ]
    if not entries or n == 0:
        return buckets

    windows: List[Tuple[datetime.datetime, datetime.datetime]] = []
    for _, log in pipeline_logs:
        end_dt = _parse_iso(log.get("timestamp"))
        elapsed = float(log.get("elapsed_sec") or 0.0)
        if end_dt is None:
            windows = []
            break
        start_dt = end_dt - datetime.timedelta(seconds=max(0.0, elapsed))
        windows.append((start_dt, end_dt))

    if len(windows) != n:
        return buckets

    tol = datetime.timedelta(seconds=1.0)
    for e in entries:
        dt = e["dt"]
        if dt is None:
            continue
        assigned = None
        for k, (ws, we) in enumerate(windows):
            if (ws - tol) <= dt <= (we + tol):
                assigned = k
                break
        if assigned is None:
            # Post-pipeline alignment runs between round k end and round k+1 start
            for k in range(n):
                after_k = dt > (windows[k][1] + tol)
                before_next = (k == n - 1) or (dt < (windows[k + 1][0] - tol))
                if after_k and before_next and e["stage"] == "align_global_entities":
                    assigned = k
                    break
        if assigned is not None:
            b = buckets[assigned]
            b["trace_calls"] += 1
            if e["prompt_tokens"] > b["peak_prompt_tokens"]:
                b["peak_prompt_tokens"] = e["prompt_tokens"]
            if e["stage"] == "align_global_entities":
                b["alignment_prompt_tokens"] += e["prompt_tokens"]
                b["alignment_total_tokens"] += e["total_tokens"]
    return buckets


# =====================================================================
# 2. Formatting
# =====================================================================
def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}" if abs(v) <= 1.0 else f"{v:.2f}"
    return str(v)


def _render_md_table(rows: Sequence[Dict[str, Any]], cols: Sequence[str]) -> str:
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")
    return "\n".join(lines)


# =====================================================================
# 3. Main Scaling Analysis
# =====================================================================
def analyze_scaling(
    biokg_series: Sequence[str] = (),
    pipeline_logs: Sequence[Tuple[str, Dict[str, Any]]] = (),
    trace_entries: Sequence[Dict[str, Any]] = (),
    papers: Sequence[str] = (),
    early_gold_path: Optional[str] = None,
    naive_sys_tokens: int = 400,
    naive_prev_out_ratio: float = 0.25,
) -> Dict[str, Any]:
    # Preload optional early-gold triples
    early_triples: Set[Tuple[str, str, str]] = set()
    if early_gold_path:
        eg = _load_json(early_gold_path)
        rels = eg.get("relations") if isinstance(eg, dict) else eg
        for r in (rels or []):
            if isinstance(r, dict):
                early_triples.add(_triple_key(r))

    # Preload papers for Naive cumulative baseline
    paper_tokens: List[Tuple[str, int]] = []
    for p in papers:
        txt = _read_paper_text(p)
        paper_tokens.append((Path(p).name, estimate_tokens(txt)))

    total_steps = max(len(biokg_series), len(pipeline_logs), len(paper_tokens))
    trace_by_stage, global_peak_prompt = _summarize_trace_by_stage(trace_entries)
    trace_buckets = _bucket_trace_to_steps(trace_entries, pipeline_logs)

    rows: List[Dict[str, Any]] = []
    prev_ents: Set[str] = set()
    prev_rels: Set[Tuple[str, str, str]] = set()
    biokg_cum_tokens = 0
    biokg_cum_tokens_incl_align = 0
    naive_cum_prompt = 0
    naive_cum_nocarry = 0
    hist_paper_sum = 0
    prev_out_tok = 0

    for idx in range(total_steps):
        step = idx + 1
        row: Dict[str, Any] = {"step": step, "doc": ""}

        # A. Incremental .biokg snapshot stats
        graph_json_tok = 0
        if idx < len(biokg_series):
            bp = biokg_series[idx]
            bdata = _load_json(bp)
            ents = [e for e in (bdata.get("entities") or []) if isinstance(e, dict)]
            rels = [r for r in (bdata.get("relations") or []) if isinstance(r, dict)]
            ent_set = {_norm_entity(e.get("standard_name")) for e in ents if _norm_entity(e.get("standard_name"))}
            rel_set = {_triple_key(r) for r in rels}
            doc_sources: Set[str] = set()
            for r in rels:
                ds = str(r.get("doc_source") or "").strip()
                if ds:
                    for part in ds.split("|"):
                        if part.strip():
                            doc_sources.add(part.strip())
            graph_json_str = json.dumps({"entities": ents, "relations": rels}, ensure_ascii=False)
            graph_json_tok = estimate_tokens(graph_json_str)

            row.update({
                "doc": str(bdata.get("project_name") or Path(bp).parent.name or Path(bp).stem),
                "V": len(ent_set),
                "E": len(rels),
                "new_entities_added": len(ent_set - prev_ents),
                "new_relations_added": len(rel_set - prev_rels),
                "doc_source_count": len(doc_sources),
                "graph_json_chars": len(graph_json_str),
                "graph_json_est_tokens": graph_json_tok,
            })
            if early_triples:
                retained = len(early_triples & rel_set)
                row["early_retention"] = round(retained / len(early_triples), 4)
            prev_ents = ent_set
            prev_rels = rel_set

        # B. Pipeline metrics log stats
        if idx < len(pipeline_logs):
            _, plog = pipeline_logs[idx]
            tok = plog.get("tokens") or {}
            p_tok = int(tok.get("prompt") or 0)
            c_tok = int(tok.get("completion") or 0)
            t_tok = int(tok.get("total") or (p_tok + c_tok))
            biokg_cum_tokens += t_tok
            tb = trace_buckets[idx] if idx < len(trace_buckets) else {}
            align_p = int(tb.get("alignment_prompt_tokens") or 0)
            align_t = int(tb.get("alignment_total_tokens") or 0)
            biokg_cum_tokens_incl_align += (t_tok + align_t)

            if not row["doc"]:
                row["doc"] = str(plog.get("source") or f"step_{step}")
            row.update({
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": t_tok,
                "biokg_cum_tokens": biokg_cum_tokens,
                "alignment_prompt_tokens": align_p,
                "biokg_cum_tokens_incl_align": biokg_cum_tokens_incl_align,
                "biokg_peak_prompt": int(tb.get("peak_prompt_tokens") or 0) or None,
                "elapsed_sec": plog.get("elapsed_sec"),
                "llm_calls": (plog.get("llm_calls") or {}).get("total"),
            })

        # C. Zero-cost Naive cumulative chat baselines (estimated lower bounds)
        if idx < len(paper_tokens):
            pname, ptok = paper_tokens[idx]
            if not row["doc"]:
                row["doc"] = pname
            hist_paper_sum += ptok
            nocarry_prompt = naive_sys_tokens + hist_paper_sum
            carry_prompt = nocarry_prompt + prev_out_tok
            naive_cum_nocarry += nocarry_prompt
            naive_cum_prompt += carry_prompt
            row.update({
                "paper_est_tokens": ptok,
                "naive_peak_prompt": carry_prompt,
                "naive_cum_tokens": naive_cum_prompt,
                "naive_nocarry_peak_prompt": nocarry_prompt,
                "naive_nocarry_cum_tokens": naive_cum_nocarry,
            })
            # Carry over either real serialized .biokg tokens (when provided) or ratio of current paper
            prev_out_tok = graph_json_tok if graph_json_tok > 0 else int(round(ptok * naive_prev_out_ratio))

        rows.append(row)

    return {
        "metadata": {
            "steps": total_steps,
            "naive_is_estimated_lower_bound": True,
            "naive_sys_tokens": naive_sys_tokens,
            "naive_prev_out_ratio": naive_prev_out_ratio,
            "early_gold_triple_count": len(early_triples),
            "trace_entry_count": len(trace_entries),
            "global_peak_prompt_tokens": global_peak_prompt,
        },
        "trace_by_stage": trace_by_stage,
        "steps": rows,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline Bio-Graph Agent scaling & Naive baseline analyzer.")
    parser.add_argument("--biokg-series", nargs="+", default=[], help="Ordered .biokg snapshots for steps 1..N.")
    parser.add_argument("--metrics-dir", default=None, help="Directory (or glob) containing pipeline_*.json logs.")
    parser.add_argument("--pipeline-logs", nargs="+", default=None, help="Explicit ordered pipeline_*.json log files.")
    parser.add_argument("--trace-jsonl", default=None, help="Optional llm_trace.jsonl file.")
    parser.add_argument("--papers", nargs="+", default=[], help="Ordered .txt/.pdf papers for Naive cumulative baseline.")
    parser.add_argument("--early-gold", default=None, help="Optional early facts JSON for retention rate tracking.")
    parser.add_argument("--naive-sys-tokens", type=int, default=400, help="Fixed system prompt tokens for Naive baseline (default: 400).")
    parser.add_argument("--naive-prev-out-ratio", type=float, default=0.25, help="Fallback carried output token ratio when .biokg absent (default: 0.25).")
    parser.add_argument("--out-json", default=None, help="Optional output JSON path.")
    parser.add_argument("--out-csv", default=None, help="Optional output CSV path.")
    args = parser.parse_args(argv)

    p_logs = _discover_pipeline_logs(args.metrics_dir, args.pipeline_logs)
    t_entries = _load_trace_entries(args.trace_jsonl)

    report = analyze_scaling(
        biokg_series=args.biokg_series,
        pipeline_logs=p_logs,
        trace_entries=t_entries,
        papers=args.papers,
        early_gold_path=args.early_gold,
        naive_sys_tokens=args.naive_sys_tokens,
        naive_prev_out_ratio=args.naive_prev_out_ratio,
    )

    cols = [
        "step", "doc", "V", "E", "biokg_peak_prompt", "biokg_cum_tokens",
        "naive_peak_prompt", "naive_cum_tokens", "early_retention",
    ]
    print("### Scaling & Naive Baseline Summary\n")
    print(_render_md_table(report["steps"], cols))
    if args.papers:
        print("\n> Note: `naive_peak_prompt` and `naive_cum_tokens` are `estimated_lower_bound` (zero API cost).")

    if report["trace_by_stage"]:
        stage_rows = [{"stage": k, **v} for k, v in report["trace_by_stage"].items()]
        print("\n### Trace Breakdown by Stage\n")
        print(_render_md_table(
            stage_rows,
            ["stage", "calls", "stage_inferred", "avg_prompt_tokens", "peak_prompt_tokens", "sum_total_tokens"],
        ))

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.out_csv:
        out_c = Path(args.out_csv)
        out_c.parent.mkdir(parents=True, exist_ok=True)
        all_keys: List[str] = []
        for r in report["steps"]:
            for k in r:
                if k not in all_keys:
                    all_keys.append(k)
        with out_c.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys)
            writer.writeheader()
            writer.writerows(report["steps"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
