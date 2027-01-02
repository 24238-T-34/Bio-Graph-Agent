#!/usr/bin/env python3
"""Headless batch runner & benchmark orchestrator for Bio-Graph Agent (zero Streamlit).

Reuses BioGraphPipeline, BioBrainAgent, back_logic merge/pruning helpers, and eval_logger
without modifying any main business module.

Two modes:
- --mode matrix   : Run a matrix of (model, reasoning_effort, switch_set) configs over papers
- --mode scaling  : Incrementally ingest ordered papers [p1..pN], saving step_01..step_N snapshots

Core controllable post-steps:
- --clean-orphans {none,before,after,both}
- --prune-model <id> / --prune-same-model (auto-approves Smart Pruning with app.py anti-loss guards)
- --prune-actions MERGE,RESOLVE_CYCLE,HIERARCHY,FOLD_SYMMETRIC,DOWNGRADE,REMOVE,PURIFY

Cost & safety guardrails:
- --dry-run, --skip-existing, --max-runs, --max-steps
- Reads API key strictly from environment variables (never written to disk/logs).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

# Ensure repository root is importable regardless of cwd
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from LLM_SYS import BioBrainAgent  # noqa: E402
from back_logic import (  # noqa: E402
    BioGraphPipeline,
    consolidate_homogeneous_relations,
    ensure_state_hierarchy_relations,
    fold_symmetric_relations,
    is_mechanism_relation,
    merge_coarse_relation_into_target,
    merge_hierarchy_relation,
)
from eval_logger import create_pruning_audit, update_pruning_audit  # noqa: E402


# =====================================================================
# 1. Utilities: Natural Sort, Hashing, Env Isolation, .txt Adapter
# =====================================================================
ACTION_PRIORITY = {
    "MERGE": 10,
    "RESOLVE_CYCLE": 12,
    "HIERARCHY": 15,
    "FOLD_SYMMETRIC": 20,
    "DOWNGRADE": 40,
    "REMOVE": 50,
    "PURIFY": 100,
}
ALL_PRUNE_ACTIONS = list(ACTION_PRIORITY.keys())
_HIGH_COST_HINTS = ("astra", "opus", "gpt-6", "o1", "o3")


def natural_sort_key(path_str: str) -> List[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", os.path.basename(path_str))]


def discover_papers(folder: Optional[str], explicit_papers: Sequence[str]) -> List[str]:
    found: List[str] = []
    if explicit_papers:
        found.extend(str(Path(p)) for p in explicit_papers)
    if folder:
        fdir = Path(folder)
        if not fdir.is_dir():
            raise FileNotFoundError(f"Paper folder not found: {folder}")
        items = [
            str(p) for p in fdir.iterdir()
            if p.is_file() and p.suffix.lower() in {".pdf", ".txt"}
        ]
        items.sort(key=natural_sort_key)
        found.extend(items)
    # Deduplicate preserving order
    seen: Set[str] = set()
    ordered: List[str] = []
    for p in found:
        if p not in seen:
            seen.add(p)
            ordered.append(p)
    return ordered


def compute_doc_hash(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return f"sha256_{h.hexdigest()}"


def _slug(raw: str, max_len: int = 48) -> str:
    s = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", str(raw or "").strip()).strip("_")
    return (s or "run")[:max_len]


@contextlib.contextmanager
def scoped_eval_env(log_dir: str, trace_llm: bool = False) -> Iterator[None]:
    """Isolate eval_logger output to `log_dir` without touching global .eval_logs/."""
    keys = ("BIOGRAPH_METRICS", "BIOGRAPH_LOG_PRUNING", "BIOGRAPH_TRACE_LLM", "BIOGRAPH_LOG_DIR")
    prev = {k: os.environ.get(k) for k in keys}
    os.environ["BIOGRAPH_METRICS"] = "1"
    os.environ["BIOGRAPH_LOG_PRUNING"] = "1"
    os.environ["BIOGRAPH_TRACE_LLM"] = "1" if trace_llm else "0"
    os.environ["BIOGRAPH_LOG_DIR"] = str(log_dir)
    try:
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class _TxtProcessorAdapter:
    """Minimal adapter allowing BioGraphPipeline.run() to process .txt files without touching IO_SYS.py."""

    def __init__(self, chunk_size: int = 1200, overlap: int = 200):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def get_raw_text(self, path: str, start_page: int = 0, end_page: Optional[int] = None) -> str:
        return Path(path).read_text(encoding="utf-8", errors="ignore")

    def extract_abstract_regex(self, text: str) -> Optional[str]:
        m = re.search(
            r"(?i)(?:abstract|summary|摘要)\s*[:：\.\n]*\s*(.*?)(?=(?:\n\s*keywords|\bintroduction\b|1\.\s*introduction|\bbackground\b|关键词|引言|背景|1\.\s*引言))",
            text,
            re.DOTALL,
        )
        if m and len(m.group(1).strip()) > 50:
            return m.group(1).strip()
        return None

    def extract_chunks(self, path: str, start_page: int = 0, end_page: Optional[int] = None) -> List[str]:
        text = " ".join(self.get_raw_text(path).split())
        if not text:
            return []
        chunks: List[str] = []
        total_len = len(text)
        start = 0
        while start < total_len:
            raw_end = min(total_len, start + self.chunk_size)
            end = raw_end
            if raw_end < total_len:
                min_break = start + int(self.chunk_size * 0.6)
                window = text[min_break:raw_end]
                best_rel = -1
                for sep in (". ", "。", "；", "; ", "? ", "! "):
                    pos = window.rfind(sep)
                    if pos != -1 and pos + len(sep) > best_rel:
                        best_rel = pos + len(sep)
                if best_rel != -1:
                    end = min_break + best_rel
                else:
                    sp = window.rfind(" ")
                    if sp != -1:
                        end = min_break + sp + 1
            chunk_str = text[start:end].strip()
            if chunk_str:
                chunks.append(chunk_str)
            if end >= total_len:
                break
            next_start = max(start + 1, end - self.overlap)
            if 0 < next_start < total_len and not text[next_start - 1].isspace():
                sp_fwd = text.find(" ", next_start)
                if sp_fwd != -1 and sp_fwd < end:
                    next_start = sp_fwd + 1
            start = next_start
        return chunks

    def extract_figures(self, *args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
        return []


def stamp_doc_hash(entities: List[Dict[str, Any]], relations: List[Dict[str, Any]], doc_hash: str) -> None:
    if not doc_hash:
        return
    for ent in entities:
        if isinstance(ent, dict) and not ent.get("doc_hash"):
            ent["doc_hash"] = doc_hash
    for rel in relations:
        if isinstance(rel, dict) and not rel.get("doc_hash"):
            rel["doc_hash"] = doc_hash


# =====================================================================
# 2. Core Post-Processing: Orphan Cleaning, Auto-Pruning, Cross-Doc Merge
# =====================================================================
def clean_orphans(
    entities: List[Dict[str, Any]],
    relations: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int]:
    """Remove 0-degree nodes (matching app.py's btn_clear_isolated logic)."""
    connected: Set[str] = set()
    for rel in relations:
        if not isinstance(rel, dict):
            continue
        s = str(rel.get("source", "")).strip()
        t = str(rel.get("target", "")).strip()
        if s:
            connected.add(s)
        if t:
            connected.add(t)
    kept = [e for e in entities if isinstance(e, dict) and str(e.get("standard_name", "")).strip() in connected]
    removed = len(entities) - len(kept)
    return kept, removed


def apply_pruning_actions(
    entities: List[Dict[str, Any]],
    relations: List[Dict[str, Any]],
    suggestions: List[Dict[str, Any]],
    allowed_actions: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[int]]:
    """Auto-approve Smart Pruning directives in priority order with app.py's 3 anti-loss guards."""
    ents = copy.deepcopy(entities)
    rels = copy.deepcopy(relations)
    allow = {a.upper() for a in (allowed_actions or ALL_PRUNE_ACTIONS)}

    indexed = [
        (idx, sug) for idx, sug in enumerate(suggestions or [])
        if isinstance(sug, dict) and str(sug.get("action", "")).upper() in allow
    ]
    indexed.sort(key=lambda pair: ACTION_PRIORITY.get(str(pair[1].get("action", "")).upper(), 60))

    executed_indices: List[int] = []
    for orig_idx, act in indexed:
        action = str(act.get("action", "")).upper()
        if action == "MERGE":
            target = act.get("target_node")
            removes = act.get("nodes_to_remove", []) or []
            if not target or not removes:
                continue
            rem_set = set(removes)
            for r in rels:
                if r.get("source") in rem_set:
                    r["source"] = target
                if r.get("target") in rem_set:
                    r["target"] = target
            ents = [e for e in ents if e.get("standard_name") not in rem_set]
            executed_indices.append(orig_idx)

        elif action in ("HIERARCHY", "RESOLVE_CYCLE"):
            parent = act.get("parent")
            child = act.get("child")
            if not parent or not child:
                continue
            rels = merge_hierarchy_relation(rels, parent=parent, child=child, reason=act.get("reason", ""))
            executed_indices.append(orig_idx)

        elif action == "FOLD_SYMMETRIC":
            node_a = act.get("source") or act.get("node_a")
            node_b = act.get("target") or act.get("node_b")
            if not node_a or not node_b:
                continue
            rels = fold_symmetric_relations(rels, node_a=node_a, node_b=node_b, relation="相关")
            executed_indices.append(orig_idx)

        elif action == "PURIFY":
            src = act.get("source")
            tgt = act.get("target")
            if not src or not tgt:
                continue
            rels = merge_coarse_relation_into_target(
                rels, src, tgt, coarse_rel=act.get("relation", "相关"), target_rel=act.get("target_relation")
            )
            executed_indices.append(orig_idx)

        elif action == "REMOVE":
            src = act.get("source")
            tgt = act.get("target")
            rel_t = act.get("relation")
            has_mechanism = any(
                ((r.get("source") == src and r.get("target") == tgt) or (r.get("source") == tgt and r.get("target") == src))
                and is_mechanism_relation(r.get("relation"))
                for r in rels
            )
            has_opp_contain = (
                rel_t == "包含" and any(
                    r.get("source") == tgt and r.get("target") == src and r.get("relation") == "包含"
                    for r in rels
                )
            )
            has_opp_rel = (
                rel_t in ("相关", "关联") and any(
                    r.get("source") == tgt and r.get("target") == src and r.get("relation") == rel_t
                    for r in rels
                )
            )
            if rel_t in ("相关", "关联") and has_mechanism:
                rels = merge_coarse_relation_into_target(rels, src, tgt, coarse_rel=rel_t)
            elif has_opp_contain:
                rels = merge_hierarchy_relation(rels, parent=tgt, child=src, reason=act.get("reason", ""))
            elif has_opp_rel:
                rels = fold_symmetric_relations(rels, node_a=src, node_b=tgt, relation=rel_t)
            else:
                rels = [
                    r for r in rels
                    if not (r.get("source") == src and r.get("target") == tgt and r.get("relation") == rel_t)
                ]
            executed_indices.append(orig_idx)

        elif action == "DOWNGRADE":
            src = act.get("source")
            tgt = act.get("target")
            rel_t = act.get("relation")
            for r in rels:
                if r.get("source") == src and r.get("target") == tgt and r.get("relation") == rel_t:
                    r["is_shortcut"] = True
            executed_indices.append(orig_idx)

    rels = consolidate_homogeneous_relations(rels)
    return ents, rels, executed_indices


def merge_into_master(
    master_entities: List[Dict[str, Any]],
    master_relations: List[Dict[str, Any]],
    new_entities: List[Dict[str, Any]],
    new_relations: List[Dict[str, Any]],
    agent: BioBrainAgent,
    enable_state_splitting: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Cross-document alignment & merge mirroring app.py Stage 2."""
    m_ents = copy.deepcopy(master_entities)
    m_rels = copy.deepcopy(master_relations)
    n_ents = copy.deepcopy(new_entities)
    n_rels = copy.deepcopy(new_relations)

    if not m_ents:
        m_ents = n_ents
        m_rels = consolidate_homogeneous_relations(n_rels)
        if enable_state_splitting:
            m_ents, m_rels = ensure_state_hierarchy_relations(m_ents, m_rels)
        return m_ents, m_rels

    alignment_map = agent.align_global_entities(
        m_ents,
        n_ents,
        master_relations=m_rels,
        new_relations=n_rels,
        enable_state_splitting=enable_state_splitting,
    ) or {}

    master_by_name = {str(e.get("standard_name", "")).strip(): e for e in m_ents if isinstance(e, dict)}
    aligned_new: List[Dict[str, Any]] = []

    for ent in n_ents:
        if not isinstance(ent, dict):
            continue
        name = str(ent.get("standard_name", "")).strip()
        src = str(ent.get("doc_source", "")).strip()
        dhash = str(ent.get("doc_hash", "")).strip()
        target_name = alignment_map.get(name, name)
        if target_name in master_by_name:
            m_ent = master_by_name[target_name]
            aliases = m_ent.setdefault("aliases", [])
            if name and name != target_name and name not in aliases:
                aliases.append(name)
            for al in ent.get("aliases", []) or []:
                if al and al != target_name and al not in aliases:
                    aliases.append(al)
            old_src = str(m_ent.get("doc_source", "")).strip()
            if src and src not in old_src:
                m_ent["doc_source"] = f"{old_src} | {src}" if old_src else src
            old_hash = str(m_ent.get("doc_hash", "")).strip()
            if dhash and dhash not in old_hash:
                m_ent["doc_hash"] = f"{old_hash} | {dhash}" if old_hash else dhash
        else:
            aligned_new.append(ent)

    if alignment_map:
        for rel in n_rels:
            if not isinstance(rel, dict):
                continue
            if rel.get("source") in alignment_map:
                rel["source"] = alignment_map[rel["source"]]
            if rel.get("target") in alignment_map:
                rel["target"] = alignment_map[rel["target"]]

    m_ents.extend(aligned_new)
    m_rels = consolidate_homogeneous_relations(m_rels + n_rels)
    if enable_state_splitting:
        m_ents, m_rels = ensure_state_hierarchy_relations(m_ents, m_rels)
    return m_ents, m_rels


def save_biokg(
    path: Path,
    project_id: str,
    project_name: str,
    entities: List[Dict[str, Any]],
    relations: List[Dict[str, Any]],
    analyzed_files: Sequence[str],
    figure_transcriptions: Optional[Dict[str, Any]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "1.0",
        "project_id": project_id,
        "project_name": project_name,
        "entities": entities,
        "relations": relations,
        "analyzed_files": list(analyzed_files),
        "figure_transcriptions": figure_transcriptions or {},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


# =====================================================================
# 3. Pipeline Execution Wrapper (Injects .txt Adapter & Post-Steps)
# =====================================================================
def _extract_single_paper(
    paper_path: str,
    api_key: str,
    base_url: str,
    model: str,
    reasoning_effort: str,
    switches: Dict[str, Any],
    pipeline_factory: Optional[Callable[..., Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any], Any]:
    factory = pipeline_factory or BioGraphPipeline
    pipeline = factory(
        api_key=api_key,
        model=model,
        base_url=base_url,
        reasoning_effort=reasoning_effort,
    )
    if Path(paper_path).suffix.lower() == ".txt":
        pipeline.processor = _TxtProcessorAdapter()

    dhash = compute_doc_hash(paper_path)
    src_name = Path(paper_path).name
    ents, rels = pipeline.run(
        paper_path,
        start_page=0,
        end_page=None,
        is_summary_only=bool(switches.get("is_summary_only", False)),
        use_reflection=bool(switches.get("use_reflection", True)),
        source_name=src_name,
        entity_lang=str(switches.get("entity_lang", "关闭 (保持原文语言)")),
        output_lang=str(switches.get("output_lang", "zh")),
        concurrency=int(switches.get("concurrency", 4)),
        vision_strategy=str(switches.get("vision_strategy", "off")),
        vision_keyword=str(switches.get("vision_keyword", "")),
        vision_model=switches.get("vision_model"),
        enable_relation_grounding=bool(switches.get("enable_relation_grounding", True)),
        enable_abstract_entities=bool(switches.get("enable_abstract_entities", False)),
        enable_concept_synthesis=bool(switches.get("enable_concept_synthesis", False)),
        enable_state_splitting=bool(switches.get("enable_state_splitting", False)),
        enable_post_reflection=bool(switches.get("enable_post_reflection", False)),
        enable_edge_conditions=bool(switches.get("enable_edge_conditions", True)),
    )
    stamp_doc_hash(ents, rels, dhash)
    figs = getattr(pipeline, "last_figure_transcriptions", {}) or {}
    return ents, rels, figs, pipeline


def _run_post_steps(
    entities: List[Dict[str, Any]],
    relations: List[Dict[str, Any]],
    clean_mode: str,
    prune_model: Optional[str],
    prune_actions: Optional[Set[str]],
    api_key: str,
    base_url: str,
    reasoning_effort: str,
    project_id: str,
    output_lang: str = "zh",
    agent_factory: Optional[Callable[..., Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    ents = copy.deepcopy(entities)
    rels = copy.deepcopy(relations)
    summary: Dict[str, Any] = {
        "clean_orphans_mode": clean_mode,
        "orphans_removed_before": 0,
        "orphans_removed_after": 0,
        "pruned": False,
        "prune_model": prune_model,
        "prune_proposals": 0,
        "prune_executed": 0,
    }

    if clean_mode in ("before", "both"):
        ents, rem = clean_orphans(ents, rels)
        summary["orphans_removed_before"] = rem

    if prune_model:
        factory = agent_factory or BioBrainAgent
        prune_agent = factory(
            api_key=api_key,
            model=prune_model,
            base_url=base_url,
            reasoning_effort=reasoning_effort,
        )
        before_counts = {"entities": len(ents), "relations": len(rels)}
        suggestions = prune_agent.diagnose_graph(ents, rels, output_lang=output_lang) or []
        audit_ref = create_pruning_audit(
            kind="diagnose_graph",
            proposals=suggestions,
            meta={
                "project_id": project_id,
                "model": prune_model,
                "reasoning_effort": reasoning_effort,
                "entity_count": before_counts["entities"],
                "relation_count": before_counts["relations"],
                "auto_approved": True,
            },
        )
        ents, rels, exec_idxs = apply_pruning_actions(ents, rels, suggestions, allowed_actions=prune_actions)
        after_counts = {"entities": len(ents), "relations": len(rels)}
        update_pruning_audit(
            audit_ref,
            applied=bool(exec_idxs),
            executed_indices=exec_idxs,
            before_counts=before_counts,
            after_counts=after_counts,
        )
        summary.update({
            "pruned": True,
            "prune_proposals": len(suggestions),
            "prune_executed": len(exec_idxs),
        })

    if clean_mode in ("after", "both"):
        ents, rem = clean_orphans(ents, rels)
        summary["orphans_removed_after"] = rem

    return ents, rels, summary


# =====================================================================
# 4. Modes: Matrix & Scaling
# =====================================================================
def _load_dotenv_if_present(dotenv_path: Optional[Path] = None) -> None:
    """Load simple KEY=VALUE pairs from repo-root .env without overriding existing env vars."""
    p = dotenv_path or (REPO_ROOT / ".env")
    if not p.is_file():
        return
    try:
        for raw_line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            k, v = line.split("=", 1)
            key = k.strip()
            val = v.strip().strip('"').strip("'")
            if key and val and key not in os.environ:
                os.environ[key] = val
    except Exception:
        pass


def _resolve_api_key(api_key_env: str, base_url: str, dry_run: bool) -> str:
    if dry_run:
        return ""
    if "localhost" in base_url.lower() or "127.0.0.1" in base_url.lower():
        return "ollama"
    key = os.environ.get(api_key_env, "") or os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError(
            f"Missing API key in environment variable '{api_key_env}' (or 'OPENAI_API_KEY'). "
            "Export the key before running without --dry-run."
        )
    return key


def _parse_prune_actions(raw: Optional[str]) -> Optional[Set[str]]:
    if not raw:
        return None
    acts = {tok.strip().upper() for tok in raw.split(",") if tok.strip()}
    invalid = acts - set(ALL_PRUNE_ACTIONS)
    if invalid:
        raise ValueError(f"Unknown --prune-actions value(s): {sorted(invalid)}. Allowed: {ALL_PRUNE_ACTIONS}")
    return acts


def _warn_high_cost(model: str, concurrency: int) -> None:
    if concurrency > 1 and any(h in model.lower() for h in _HIGH_COST_HINTS):
        print(f"⚠️  [Cost Guard] Model '{model}' with concurrency={concurrency} may hit OpenRouter 402 in_flight_budget_exhausted. Consider concurrency=1.")


def run_matrix_mode(
    config: Dict[str, Any],
    out_dir: Path,
    papers_override: Sequence[str],
    api_key: str,
    base_url: str,
    cli_prune_model: Optional[str],
    prune_same_model: bool,
    clean_orphans_mode: str,
    prune_actions: Optional[Set[str]],
    trace_llm: bool,
    dry_run: bool,
    skip_existing: bool,
    max_runs: Optional[int],
    pipeline_factory: Optional[Callable[..., Any]] = None,
    agent_factory: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    if papers_override:
        cfg_papers = list(papers_override)
    else:
        cfg_papers = discover_papers(config.get("papers_folder"), config.get("papers", []))
    if not cfg_papers:
        raise ValueError("Matrix mode requires at least one paper in config ('papers'/'papers_folder') or --papers/--folder.")

    models = config.get("models") or [{"model": "google/gemini-3.5-flash-lite", "reasoning_effort": "auto"}]
    switch_sets = config.get("switch_sets") or [{"name": "default", "switches": {}}]

    tasks: List[Dict[str, Any]] = []
    for m_item in models:
        if isinstance(m_item, str):
            m_id, effort, m_label = m_item, "auto", _slug(m_item, 28)
        else:
            m_id = str(m_item["model"])
            effort = str(m_item.get("reasoning_effort", "auto"))
            m_label = _slug(m_item.get("label") or f"{m_id}_{effort}", 32)
        for sw_item in switch_sets:
            sw_name = _slug(sw_item.get("name", "default"), 24)
            sw_dict = dict(sw_item.get("switches", {}))
            if "concurrency" not in sw_dict and "concurrency" in config:
                sw_dict["concurrency"] = config["concurrency"]
            run_id = _slug(f"{m_label}__{sw_name}", 64)
            eff_prune = m_id if prune_same_model else (cli_prune_model or sw_item.get("prune_model") or config.get("prune_model"))
            tasks.append({
                "run_id": run_id,
                "model": m_id,
                "reasoning_effort": effort,
                "switches": sw_dict,
                "prune_model": eff_prune,
                "papers": cfg_papers,
            })

    if max_runs is not None:
        tasks = tasks[:max(0, max_runs)]

    manifest: Dict[str, Any] = {
        "mode": "matrix",
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "base_url": base_url,
        "clean_orphans_mode": clean_orphans_mode,
        "prune_actions": sorted(prune_actions) if prune_actions else ALL_PRUNE_ACTIONS,
        "dry_run": dry_run,
        "skip_existing": skip_existing,
        "runs": [],
    }

    print(f"📋 [Matrix] {len(tasks)} run(s) planned × {len(cfg_papers)} paper(s) = {len(tasks) * len(cfg_papers)} paper extraction(s).")
    for i, task in enumerate(tasks, 1):
        print(f"  {i:2d}. {task['run_id']} | model={task['model']} (effort={task['reasoning_effort']}) | prune={task['prune_model'] or 'off'} | orphans={clean_orphans_mode}")
        _warn_high_cost(task["model"], int(task["switches"].get("concurrency", 4)))

    if dry_run:
        manifest["runs"] = [{**t, "status": "dry_run"} for t in tasks]
        return manifest

    out_dir.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        run_dir = out_dir / task["run_id"]
        final_pkg = run_dir / "project.biokg"
        if skip_existing and final_pkg.exists():
            print(f"⏭️  [Skip] {task['run_id']} already has {final_pkg}")
            manifest["runs"].append({"run_id": task["run_id"], "status": "skipped", "project_biokg": str(final_pkg)})
            continue

        t0 = time.perf_counter()
        run_dir.mkdir(parents=True, exist_ok=True)
        master_ents: List[Dict[str, Any]] = []
        master_rels: List[Dict[str, Any]] = []
        all_figs: Dict[str, Any] = {}
        analyzed: List[str] = []

        with scoped_eval_env(str(run_dir), trace_llm=trace_llm):
            for paper in task["papers"]:
                ents, rels, figs, pipeline = _extract_single_paper(
                    paper_path=paper,
                    api_key=api_key,
                    base_url=base_url,
                    model=task["model"],
                    reasoning_effort=task["reasoning_effort"],
                    switches=task["switches"],
                    pipeline_factory=pipeline_factory,
                )
                analyzed.append(Path(paper).name)
                all_figs.update(figs)
                master_ents, master_rels = merge_into_master(
                    master_ents, master_rels, ents, rels,
                    agent=pipeline.agent,
                    enable_state_splitting=bool(task["switches"].get("enable_state_splitting", False)),
                )

            raw_pkg = run_dir / "raw.biokg"
            save_biokg(raw_pkg, task["run_id"], task["run_id"], master_ents, master_rels, analyzed, all_figs)

            final_ents, final_rels, post_info = _run_post_steps(
                entities=master_ents,
                relations=master_rels,
                clean_mode=clean_orphans_mode,
                prune_model=task["prune_model"],
                prune_actions=prune_actions,
                api_key=api_key,
                base_url=base_url,
                reasoning_effort=task["reasoning_effort"],
                project_id=task["run_id"],
                output_lang=str(task["switches"].get("output_lang", "zh")),
                agent_factory=agent_factory,
            )

            pruned_pkg = None
            if clean_orphans_mode != "none" or task["prune_model"]:
                pruned_pkg = run_dir / "pruned.biokg"
                save_biokg(pruned_pkg, task["run_id"], f"{task['run_id']}_pruned", final_ents, final_rels, analyzed, all_figs)

            save_biokg(final_pkg, task["run_id"], task["run_id"], final_ents, final_rels, analyzed, all_figs)

        manifest["runs"].append({
            "run_id": task["run_id"],
            "model": task["model"],
            "reasoning_effort": task["reasoning_effort"],
            "switches": task["switches"],
            "status": "completed",
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "raw_biokg": str(raw_pkg),
            "pruned_biokg": str(pruned_pkg) if pruned_pkg else None,
            "project_biokg": str(final_pkg),
            "raw_counts": {"entities": len(master_ents), "relations": len(master_rels)},
            "final_counts": {"entities": len(final_ents), "relations": len(final_rels)},
            "post_steps": post_info,
        })

    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def run_scaling_mode(
    papers: Sequence[str],
    out_dir: Path,
    model: str,
    reasoning_effort: str,
    switches: Dict[str, Any],
    api_key: str,
    base_url: str,
    cli_prune_model: Optional[str],
    prune_same_model: bool,
    clean_orphans_mode: str,
    prune_actions: Optional[Set[str]],
    trace_llm: bool,
    dry_run: bool,
    skip_existing: bool,
    max_steps: Optional[int],
    pipeline_factory: Optional[Callable[..., Any]] = None,
    agent_factory: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    if not papers:
        raise ValueError("Scaling mode requires --folder or --papers.")
    ordered = list(papers[:max(0, max_steps)]) if max_steps is not None else list(papers)
    eff_prune = model if prune_same_model else cli_prune_model

    manifest: Dict[str, Any] = {
        "mode": "scaling",
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "base_url": base_url,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "switches": switches,
        "prune_model": eff_prune,
        "clean_orphans_mode": clean_orphans_mode,
        "dry_run": dry_run,
        "skip_existing": skip_existing,
        "steps": [],
    }

    print(f"📋 [Scaling] {len(ordered)} step(s) planned | model={model} (effort={reasoning_effort}) | prune={eff_prune or 'off'} | orphans={clean_orphans_mode}")
    _warn_high_cost(model, int(switches.get("concurrency", 4)))
    for i, p in enumerate(ordered, 1):
        print(f"  step_{i:02d}: {p}")

    if dry_run:
        manifest["steps"] = [{"step": i, "paper": p, "status": "dry_run"} for i, p in enumerate(ordered, 1)]
        return manifest

    out_dir.mkdir(parents=True, exist_ok=True)
    master_ents: List[Dict[str, Any]] = []
    master_rels: List[Dict[str, Any]] = []
    all_figs: Dict[str, Any] = {}
    analyzed: List[str] = []
    proj_id = f"scaling_{_slug(model, 24)}"

    with scoped_eval_env(str(out_dir), trace_llm=trace_llm):
        for idx, paper in enumerate(ordered, 1):
            step_path = out_dir / f"step_{idx:02d}.biokg"
            raw_step_path = out_dir / f"raw_step_{idx:02d}.biokg"
            if skip_existing and step_path.exists():
                print(f"⏭️  [Skip] step_{idx:02d} exists ({step_path}); reloading state for continuation.")
                snap = json.loads(step_path.read_text(encoding="utf-8"))
                master_ents = snap.get("entities", [])
                master_rels = snap.get("relations", [])
                analyzed = snap.get("analyzed_files", analyzed)
                all_figs = snap.get("figure_transcriptions", all_figs)
                manifest["steps"].append({"step": idx, "paper": paper, "status": "skipped", "biokg": str(step_path)})
                continue

            t0 = time.perf_counter()
            ents, rels, figs, pipeline = _extract_single_paper(
                paper_path=paper,
                api_key=api_key,
                base_url=base_url,
                model=model,
                reasoning_effort=reasoning_effort,
                switches=switches,
                pipeline_factory=pipeline_factory,
            )
            analyzed.append(Path(paper).name)
            all_figs.update(figs)
            master_ents, master_rels = merge_into_master(
                master_ents, master_rels, ents, rels,
                agent=pipeline.agent,
                enable_state_splitting=bool(switches.get("enable_state_splitting", False)),
            )

            save_biokg(raw_step_path, proj_id, f"{proj_id}_step_{idx:02d}_raw", master_ents, master_rels, analyzed, all_figs)
            step_ents, step_rels, post_info = _run_post_steps(
                entities=master_ents,
                relations=master_rels,
                clean_mode=clean_orphans_mode,
                prune_model=eff_prune,
                prune_actions=prune_actions,
                api_key=api_key,
                base_url=base_url,
                reasoning_effort=reasoning_effort,
                project_id=proj_id,
                output_lang=str(switches.get("output_lang", "zh")),
                agent_factory=agent_factory,
            )
            # Carry forward post-processed state so subsequent steps accumulate cleanly
            master_ents, master_rels = step_ents, step_rels
            save_biokg(step_path, proj_id, f"{proj_id}_step_{idx:02d}", master_ents, master_rels, analyzed, all_figs)

            manifest["steps"].append({
                "step": idx,
                "paper": paper,
                "status": "completed",
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "raw_biokg": str(raw_step_path),
                "biokg": str(step_path),
                "counts": {"entities": len(master_ents), "relations": len(master_rels)},
                "post_steps": post_info,
            })

    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


# =====================================================================
# 5. CLI Entrypoint
# =====================================================================
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Headless batch runner for Bio-Graph Agent (zero Streamlit).")
    p.add_argument("--mode", choices=("matrix", "scaling"), required=True, help="Execution mode: matrix or scaling.")
    p.add_argument("--config", default=None, help="JSON config file (required for --mode matrix).")
    p.add_argument("--folder", default=None, help="Folder of .pdf/.txt papers (naturally sorted).")
    p.add_argument("--papers", nargs="+", default=[], help="Explicit ordered .pdf/.txt paper paths.")
    p.add_argument("--out-dir", required=True, help="Output directory for .biokg snapshots and isolated logs.")
    p.add_argument("--model", default="google/gemini-3.5-flash-lite", help="Model ID for scaling mode.")
    p.add_argument("--reasoning-effort", default="auto", help="OpenRouter reasoning effort (auto/none/minimal/low/medium/high).")
    p.add_argument("--auto-retry", action=argparse.BooleanOptionalAction, default=True, help="Enable auto-retry on empty responses, bad JSON, 5xx, and single in-flight 402 (default: True).")
    p.add_argument("--base-url", default="https://openrouter.ai/api/v1", help="OpenAI-compatible API base URL.")
    p.add_argument("--api-key-env", default="OPENROUTER_API_KEY", help="Environment variable holding the API key.")
    p.add_argument("--concurrency", type=int, default=4, help="Chunk concurrency workers (scaling mode).")
    p.add_argument("--use-reflection", action=argparse.BooleanOptionalAction, default=True, help="Enable Step 1.5 reflection.")
    p.add_argument("--enable-state-splitting", action="store_true", help="Enable [state] suffix splitting.")
    p.add_argument("--enable-post-reflection", action="store_true", help="Enable Step 2.5a/2.5b reflection.")
    p.add_argument("--enable-edge-conditions", action=argparse.BooleanOptionalAction, default=True, help="Extract edge conditions.")
    p.add_argument("--enable-relation-grounding", action=argparse.BooleanOptionalAction, default=True, help="Enable regex relation grounding.")
    p.add_argument("--vision-strategy", choices=("off", "match", "all"), default="off", help="Figure vision transcription strategy.")
    p.add_argument("--vision-keyword", default="", help="Figure keyword when --vision-strategy=match.")
    p.add_argument("--vision-model", default=None, help="Dedicated vision model override.")
    p.add_argument("--clean-orphans", choices=("none", "before", "after", "both"), default="none", help="Clear 0-degree nodes relative to Smart Pruning.")
    p.add_argument("--prune-model", default=None, help="Model ID for auto-approved Smart Pruning after extraction.")
    p.add_argument("--prune-same-model", action="store_true", help="Use each run's extraction model for Smart Pruning.")
    p.add_argument("--prune-actions", default=None, help="Comma-separated subset of pruning actions (default: all 7).")
    p.add_argument("--trace-llm", action="store_true", help="Also write full llm_trace.jsonl inside out-dir.")
    p.add_argument("--dry-run", action="store_true", help="Print planned runs/steps with zero API calls.")
    p.add_argument("--skip-existing", action="store_true", help="Resume safely by skipping completed .biokg outputs.")
    p.add_argument("--max-runs", type=int, default=None, help="Cap number of matrix runs.")
    p.add_argument("--max-steps", type=int, default=None, help="Cap number of scaling steps.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    _load_dotenv_if_present()
    args = build_parser().parse_args(argv)
    BioBrainAgent.default_auto_retry = bool(args.auto_retry)
    prune_actions = _parse_prune_actions(args.prune_actions)
    api_key = _resolve_api_key(args.api_key_env, args.base_url, args.dry_run)
    out_dir = Path(args.out_dir)

    if args.mode == "matrix":
        if not args.config:
            raise SystemExit("--mode matrix requires --config <matrix.json>.")
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        run_matrix_mode(
            config=cfg,
            out_dir=out_dir,
            papers_override=discover_papers(args.folder, args.papers) if (args.folder or args.papers) else (),
            api_key=api_key,
            base_url=args.base_url,
            cli_prune_model=args.prune_model,
            prune_same_model=args.prune_same_model,
            clean_orphans_mode=args.clean_orphans,
            prune_actions=prune_actions,
            trace_llm=args.trace_llm,
            dry_run=args.dry_run,
            skip_existing=args.skip_existing,
            max_runs=args.max_runs,
        )
    else:
        papers = discover_papers(args.folder, args.papers)
        switches = {
            "concurrency": args.concurrency,
            "use_reflection": args.use_reflection,
            "enable_state_splitting": args.enable_state_splitting,
            "enable_post_reflection": args.enable_post_reflection,
            "enable_edge_conditions": args.enable_edge_conditions,
            "enable_relation_grounding": args.enable_relation_grounding,
            "vision_strategy": args.vision_strategy,
            "vision_keyword": args.vision_keyword,
            "vision_model": args.vision_model,
        }
        run_scaling_mode(
            papers=papers,
            out_dir=out_dir,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            switches=switches,
            api_key=api_key,
            base_url=args.base_url,
            cli_prune_model=args.prune_model,
            prune_same_model=args.prune_same_model,
            clean_orphans_mode=args.clean_orphans,
            prune_actions=prune_actions,
            trace_llm=args.trace_llm,
            dry_run=args.dry_run,
            skip_existing=args.skip_existing,
            max_steps=args.max_steps,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
