#!/usr/bin/env python3
"""Offline knowledge graph scorer & multi-model comparison CLI for Bio-Graph Agent.

Zero LLM API calls; standard library only (uses PyMuPDF/fitz only when --source-text is a .pdf).
Supports scoring one or more project.biokg files with or without a --gold benchmark,
merging optional eval_logger metrics/pruning JSON logs, computing cross-prediction Jaccard
consensus, and exporting Markdown tables + JSON + CSV.
"""

from __future__ import annotations

import argparse
import collections
import csv
import difflib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# Ensure repository root is importable regardless of cwd
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# =====================================================================
# 1. Normalization Helpers
# =====================================================================
_DASH_TABLE = str.maketrans({
    "\u2010": "-",  # hyphen
    "\u2011": "-",  # non-breaking hyphen
    "\u2012": "-",  # figure dash
    "\u2013": "-",  # en dash
    "\u2014": "-",  # em dash
    "\u2212": "-",  # minus sign
})

_INFERRED_SUFFIX_RE = re.compile(r"\s*\((?:inferred|infferd|总结)\)\s*$", re.IGNORECASE)
_STATE_BRACKET_RE = re.compile(r"^(.+?)\s*\[([^\[\]]+)\]\s*$")
_MULTI_SPACE_RE = re.compile(r"\s+")
_STATE_COMPACT_RE = re.compile(r"[\s\-_]+")
_TOKEN_RE = re.compile(r"[a-z0-9\u4e00-\u9fff]+")

_REL_SYNONYMS = {
    "正作用": "正作用",
    "positive": "正作用",
    "activate": "正作用",
    "activates": "正作用",
    "activation": "正作用",
    "promote": "正作用",
    "promotes": "正作用",
    "upregulate": "正作用",
    "upregulation": "正作用",
    "负作用": "负作用",
    "negative": "负作用",
    "inhibit": "负作用",
    "inhibits": "负作用",
    "inhibition": "负作用",
    "suppress": "负作用",
    "repress": "负作用",
    "downregulate": "负作用",
    "downregulation": "负作用",
    "相关": "相关",
    "关联": "相关",
    "related": "相关",
    "associated": "相关",
    "association": "相关",
    "correlate": "相关",
    "correlation": "相关",
    "包含": "包含",
    "属于": "包含",
    "contain": "包含",
    "contains": "包含",
    "containment": "包含",
    "include": "包含",
    "includes": "包含",
    "part_of": "包含",
    "part of": "包含",
}


def normalize_text(text: Any) -> str:
    """Strip, normalize dashes, lowercase, strip inferred/总结 tag, collapse whitespace."""
    if text is None:
        return ""
    s = str(text).translate(_DASH_TABLE).strip()
    s = _INFERRED_SUFFIX_RE.sub("", s).strip()
    s = _MULTI_SPACE_RE.sub(" ", s).strip().lower()
    return s


def normalize_relation(rel: Any) -> str:
    raw = normalize_text(rel)
    if not raw:
        return "相关"
    if raw in _REL_SYNONYMS:
        return _REL_SYNONYMS[raw]
    if "负" in raw or "inhibit" in raw or "suppress" in raw or "negative" in raw:
        return "负作用"
    if "正" in raw or "activat" in raw or "promot" in raw or "positive" in raw:
        return "正作用"
    if "包含" in raw or "contain" in raw or "includ" in raw:
        return "包含"
    if "相关" in raw or "关联" in raw or "relat" in raw or "associat" in raw:
        return "相关"
    return raw


def split_raw_and_base(name: Any) -> Tuple[str, str, str]:
    """Return (raw_key, base_key, state_label_norm)."""
    norm = normalize_text(name)
    if not norm:
        return "", "", ""
    m = _STATE_BRACKET_RE.match(norm)
    if m:
        base = normalize_text(m.group(1))
        state = normalize_text(m.group(2))
        if base and state:
            return f"{base} [{state}]", base, state
    return norm, norm, ""


def _canon_pair(src: str, tgt: str, rel: str) -> Tuple[str, str]:
    if rel == "相关":
        return (src, tgt) if src <= tgt else (tgt, src)
    return (src, tgt)


def _tokenize(text: str) -> Set[str]:
    return set(_TOKEN_RE.findall(normalize_text(text)))


def _safe_div(num: float, den: float) -> Optional[float]:
    if den == 0:
        return None
    return num / den


def _prf(gold_set: Set[Any], pred_set: Set[Any]) -> Dict[str, Optional[float]]:
    tp = len(gold_set & pred_set)
    p = _safe_div(tp, len(pred_set))
    r = _safe_div(tp, len(gold_set))
    if p is not None and r is not None and (p + r) > 0:
        f1 = 2.0 * p * r / (p + r)
    elif len(gold_set) == 0 and len(pred_set) == 0:
        f1 = 1.0
    elif p is not None and r is not None:
        f1 = 0.0
    else:
        f1 = None
    return {
        "tp": tp,
        "gold": len(gold_set),
        "pred": len(pred_set),
        "precision": round(p, 4) if p is not None else None,
        "recall": round(r, 4) if r is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
    }


def _extract_source_text(path: Optional[str]) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Source text file not found: {path}")
    if p.suffix.lower() == ".pdf":
        import fitz  # PyMuPDF (already a project dependency)

        doc = fitz.open(str(p))
        try:
            return "\n".join(page.get_text() for page in doc)
        finally:
            doc.close()
    return p.read_text(encoding="utf-8", errors="ignore")


def _normalize_for_match(text: str) -> str:
    return _MULTI_SPACE_RE.sub(" ", str(text or "").translate(_DASH_TABLE).lower()).strip()


def _is_truthy_flag(val: Any) -> bool:
    return val is True or str(val).strip().lower() == "true"


# =====================================================================
# 2. Alias Map & Duplicate State Detection
# =====================================================================
def build_alias_map(
    gold: Optional[Dict[str, Any]],
    pred_entities: Sequence[Dict[str, Any]],
) -> Dict[str, str]:
    """Build safe alias->canonical raw_key map without collapsing distinct [state] tags to parent."""
    alias_map: Dict[str, str] = {}

    def _safe_register(alias_raw: Any, canon_raw: Any) -> None:
        a_raw, a_base, a_state = split_raw_and_base(alias_raw)
        c_raw, c_base, c_state = split_raw_and_base(canon_raw)
        if not a_raw or not c_raw or a_raw == c_raw:
            return
        # Guard: never force-collapse a specific [state] alias into a bare parent
        if a_state and not c_state:
            return
        # Guard: never collapse two distinctly named states on the same parent via pred aliases
        if a_base == c_base and a_state and c_state:
            a_cmp = _STATE_COMPACT_RE.sub("", a_state)
            c_cmp = _STATE_COMPACT_RE.sub("", c_state)
            if a_cmp != c_cmp and (alias_raw, canon_raw) not in _explicit_opt_pairs:
                return
        alias_map.setdefault(a_raw, c_raw)

    _explicit_opt_pairs: Set[Tuple[Any, Any]] = set()

    # 1. Explicit gold optional_alias_map (highest priority, allowed to map synonymous states)
    if gold and isinstance(gold.get("optional_alias_map"), dict):
        for k, v in gold["optional_alias_map"].items():
            k_raw, _, _ = split_raw_and_base(k)
            v_raw, _, _ = split_raw_and_base(v)
            if k_raw and v_raw:
                _explicit_opt_pairs.add((k, v))
                alias_map[k_raw] = v_raw

    # 2. Gold entity aliases
    gold_canon_keys: Set[str] = set()
    if gold:
        for ent in gold.get("entities", []) or []:
            if not isinstance(ent, dict):
                continue
            canon = ent.get("canonical") or ent.get("standard_name") or ""
            c_raw, _, _ = split_raw_and_base(canon)
            if not c_raw:
                continue
            gold_canon_keys.add(c_raw)
            alias_map[c_raw] = c_raw
            for al in ent.get("aliases", []) or []:
                _safe_register(al, canon)

    # 3. Pred entity aliases (only if alias itself is not a gold canonical node)
    for ent in pred_entities:
        if not isinstance(ent, dict):
            continue
        canon = ent.get("standard_name") or ent.get("canonical") or ""
        c_raw, _, _ = split_raw_and_base(canon)
        if not c_raw:
            continue
        # Resolve canon via gold map if already known
        target_canon = alias_map.get(c_raw, c_raw)
        for al in ent.get("aliases", []) or []:
            a_raw, _, _ = split_raw_and_base(al)
            if a_raw in gold_canon_keys:
                continue
            _safe_register(al, target_canon)

    # Chain-resolve (with cycle protection)
    resolved: Dict[str, str] = {}
    for k, v in alias_map.items():
        cur = v
        seen = {k}
        while cur in alias_map and cur not in seen and alias_map[cur] != cur:
            seen.add(cur)
            cur = alias_map[cur]
        resolved[k] = cur
    return resolved


def map_entity(name: Any, alias_map: Dict[str, str]) -> Tuple[str, str, str]:
    """Return (mapped_raw_key, mapped_base_key, state_label)."""
    raw, base, state = split_raw_and_base(name)
    if not raw:
        return "", "", ""
    mapped = alias_map.get(raw, raw)
    m_raw, m_base, m_state = split_raw_and_base(mapped)
    return m_raw, m_base, m_state


def count_duplicate_state_clusters(
    entity_names: Sequence[str],
    sim_threshold: float = 0.85,
) -> Tuple[int, List[List[str]]]:
    """Detect groups of distinct [state] nodes under the same base_key that look near-duplicate."""
    by_base: Dict[str, List[Tuple[str, str]]] = collections.defaultdict(list)
    seen_raw: Set[str] = set()
    for nm in entity_names:
        raw, base, state = split_raw_and_base(nm)
        if not state or raw in seen_raw:
            continue
        seen_raw.add(raw)
        by_base[base].append((raw, _STATE_COMPACT_RE.sub("", state)))

    clusters: List[List[str]] = []
    for _, items in by_base.items():
        if len(items) < 2:
            continue
        n = len(items)
        adj: Dict[int, Set[int]] = {i: set() for i in range(n)}
        for i in range(n):
            for j in range(i + 1, n):
                si, sj = items[i][1], items[j][1]
                if not si or not sj:
                    continue
                if si == sj or difflib.SequenceMatcher(None, si, sj).ratio() >= sim_threshold:
                    adj[i].add(j)
                    adj[j].add(i)
        visited: Set[int] = set()
        for i in range(n):
            if i in visited or not adj[i]:
                continue
            comp: List[str] = []
            stack = [i]
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                comp.append(items[cur][0])
                stack.extend(adj[cur] - visited)
            if len(comp) >= 2:
                clusters.append(sorted(comp))
    return len(clusters), clusters


def _connected_components(nodes: Set[str], edges: Sequence[Tuple[str, str]]) -> Tuple[int, int]:
    if not nodes:
        return 0, 0
    adj: Dict[str, Set[str]] = {n: set() for n in nodes}
    for s, t in edges:
        if s in adj and t in adj and s != t:
            adj[s].add(t)
            adj[t].add(s)
    visited: Set[str] = set()
    comps = 0
    largest = 0
    for n in nodes:
        if n in visited:
            continue
        comps += 1
        size = 0
        stack = [n]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            size += 1
            stack.extend(adj[cur] - visited)
        if size > largest:
            largest = size
    return comps, largest


# =====================================================================
# 3. Single Prediction Evaluation
# =====================================================================
def evaluate_prediction(
    biokg: Dict[str, Any],
    label: str,
    gold: Optional[Dict[str, Any]] = None,
    source_text_norm: str = "",
    strict_state: bool = False,
    dup_sim_threshold: float = 0.85,
) -> Dict[str, Any]:
    pred_entities = [e for e in (biokg.get("entities") or []) if isinstance(e, dict)]
    pred_relations = [r for r in (biokg.get("relations") or []) if isinstance(r, dict)]

    alias_map = build_alias_map(gold, pred_entities)

    raw_ent_names = [str(e.get("standard_name", "")).strip() for e in pred_entities if str(e.get("standard_name", "")).strip()]
    pred_raw_nodes: Set[str] = set()
    pred_base_nodes: Set[str] = set()
    pred_raw_to_orig: Dict[str, str] = {}
    state_split_count = 0

    for nm in raw_ent_names:
        r_raw, _, r_state = split_raw_and_base(nm)
        if r_state:
            state_split_count += 1
        m_raw, m_base, _ = map_entity(nm, alias_map)
        if m_raw:
            pred_raw_nodes.add(m_raw)
            pred_base_nodes.add(m_base)
            pred_raw_to_orig.setdefault(r_raw, m_raw)

    dup_cluster_cnt, dup_clusters = count_duplicate_state_clusters(raw_ent_names, sim_threshold=dup_sim_threshold)

    # Structural edge metrics
    pos_cnt = neg_cnt = corr_cnt = hier_cnt = 0
    shortcut_cnt = hypo_cnt = dangling_cnt = self_loop_cnt = 0
    doc_hash_nonempty = cond_nonempty = ev_present = 0
    hier_pairs: Set[Tuple[str, str]] = set()
    undir_edges: List[Tuple[str, str]] = []
    incident_nodes: Set[str] = set()

    # Normalized edge sets for accuracy & Jaccard
    pred_skel_all_raw: Set[Tuple[str, str]] = set()
    pred_pol_all_raw: Set[Tuple[str, str, str]] = set()
    pred_skel_nonh_raw: Set[Tuple[str, str]] = set()
    pred_pol_nonh_raw: Set[Tuple[str, str, str]] = set()

    pred_skel_all_base: Set[Tuple[str, str]] = set()
    pred_pol_all_base: Set[Tuple[str, str, str]] = set()
    pred_skel_nonh_base: Set[Tuple[str, str]] = set()
    pred_pol_nonh_base: Set[Tuple[str, str, str]] = set()

    pred_pols_by_pair_raw: Dict[Tuple[str, str], Set[str]] = collections.defaultdict(set)
    pred_pols_by_pair_base: Dict[Tuple[str, str], Set[str]] = collections.defaultdict(set)
    pred_edge_records_raw: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    pred_edge_records_base: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = collections.defaultdict(list)

    ev_sub_hits = 0
    ev_kw_hits = 0
    ev_checked_against_src = 0

    raw_orig_set = {split_raw_and_base(nm)[0] for nm in raw_ent_names}

    for rel in pred_relations:
        s_orig_raw, _, _ = split_raw_and_base(rel.get("source", ""))
        t_orig_raw, _, _ = split_raw_and_base(rel.get("target", ""))
        s_raw, s_base, _ = map_entity(rel.get("source", ""), alias_map)
        t_raw, t_base, _ = map_entity(rel.get("target", ""), alias_map)
        r_norm = normalize_relation(rel.get("relation", ""))

        if not s_raw or not t_raw:
            dangling_cnt += 1
            continue
        if s_orig_raw not in raw_orig_set or t_orig_raw not in raw_orig_set:
            dangling_cnt += 1
        if s_raw == t_raw:
            self_loop_cnt += 1

        if r_norm == "正作用":
            pos_cnt += 1
        elif r_norm == "负作用":
            neg_cnt += 1
        elif r_norm == "相关":
            corr_cnt += 1
        elif r_norm == "包含":
            hier_cnt += 1
            if s_raw != t_raw:
                hier_pairs.add((s_raw, t_raw))

        if _is_truthy_flag(rel.get("is_shortcut")):
            shortcut_cnt += 1
        if _is_truthy_flag(rel.get("is_hypothesis")):
            hypo_cnt += 1
        if str(rel.get("doc_hash", "") or "").strip():
            doc_hash_nonempty += 1
        conds = rel.get("conditions")
        if isinstance(conds, list) and any(str(c).strip() for c in conds):
            cond_nonempty += 1
        elif isinstance(conds, str) and conds.strip():
            cond_nonempty += 1

        ev_raw = str(rel.get("evidence", "") or "").strip()
        if ev_raw and ev_raw != "无":
            ev_present += 1
            if source_text_norm:
                ev_checked_against_src += 1
                ev_norm = _normalize_for_match(ev_raw)
                # Substring hit (direct quote or significant fragment >= 18 chars)
                if ev_norm and ev_norm in source_text_norm:
                    ev_sub_hits += 1
                elif len(ev_norm) >= 24 and (ev_norm[:24] in source_text_norm or ev_norm[-24:] in source_text_norm):
                    ev_sub_hits += 1
                # Keyword overlap hit (>= 60% of tokens >= 3 chars or CJK chars)
                ev_toks = {tok for tok in _tokenize(ev_norm) if len(tok) >= 3 or re.search(r"[\u4e00-\u9fff]", tok)}
                if ev_toks:
                    hit_n = sum(1 for tok in ev_toks if tok in source_text_norm)
                    if hit_n / len(ev_toks) >= 0.6:
                        ev_kw_hits += 1

        incident_nodes.add(s_raw)
        incident_nodes.add(t_raw)
        undir_edges.append((s_raw, t_raw))

        ps_raw, pt_raw = _canon_pair(s_raw, t_raw, r_norm)
        ps_base, pt_base = _canon_pair(s_base, t_base, r_norm)

        pred_skel_all_raw.add(_canon_pair(s_raw, t_raw, "相关"))
        pred_pol_all_raw.add((ps_raw, pt_raw, r_norm))
        pred_skel_all_base.add(_canon_pair(s_base, t_base, "相关"))
        pred_pol_all_base.add((ps_base, pt_base, r_norm))

        if r_norm != "包含":
            pred_skel_nonh_raw.add(_canon_pair(s_raw, t_raw, "相关"))
            pred_pol_nonh_raw.add((ps_raw, pt_raw, r_norm))
            pred_skel_nonh_base.add(_canon_pair(s_base, t_base, "相关"))
            pred_pol_nonh_base.add((ps_base, pt_base, r_norm))

        if r_norm in ("正作用", "负作用"):
            pred_pols_by_pair_raw[(s_raw, t_raw)].add(r_norm)
            pred_pols_by_pair_base[(s_base, t_base)].add(r_norm)

        pred_edge_records_raw[(ps_raw, pt_raw, r_norm)].append(rel)
        pred_edge_records_base[(ps_base, pt_base, r_norm)].append(rel)

    hier_2cycles = sum(1 for (a, b) in hier_pairs if (b, a) in hier_pairs and a < b)
    isolated_nodes = len(pred_raw_nodes - incident_nodes)
    comps, largest_comp = _connected_components(pred_raw_nodes | incident_nodes, undir_edges)
    n_rels = len(pred_relations)

    result: Dict[str, Any] = {
        "label": label,
        "structure": {
            "entities_raw": len(pred_raw_nodes),
            "entities_base": len(pred_base_nodes),
            "state_split_count": state_split_count,
            "duplicate_state_clusters": dup_cluster_cnt,
            "duplicate_state_cluster_details": dup_clusters,
            "relations_total": n_rels,
            "pos_count": pos_cnt,
            "neg_count": neg_cnt,
            "corr_count": corr_cnt,
            "corr_ratio": round(_safe_div(corr_cnt, n_rels) or 0.0, 4),
            "hier_count": hier_cnt,
            "shortcut_count": shortcut_cnt,
            "hypothesis_count": hypo_cnt,
            "dangling_edges": dangling_cnt,
            "self_loops": self_loop_cnt,
            "isolated_nodes": isolated_nodes,
            "connected_components": comps,
            "largest_component_size": largest_comp,
            "hier_2cycles": hier_2cycles,
            "doc_hash_coverage": round(_safe_div(doc_hash_nonempty, n_rels) or 0.0, 4),
            "cond_nonempty_ratio": round(_safe_div(cond_nonempty, n_rels) or 0.0, 4),
            "evidence_presence_rate": round(_safe_div(ev_present, n_rels) or 0.0, 4),
        },
        "_sets": {
            "raw_entities": pred_raw_nodes,
            "base_entities": pred_base_nodes,
            "exact_triples_raw": pred_pol_all_raw,
        },
    }

    if source_text_norm:
        result["structure"]["source_ev_substring_hit_rate"] = round(
            _safe_div(ev_sub_hits, ev_checked_against_src) or 0.0, 4
        )
        result["structure"]["source_ev_keyword_hit_rate"] = round(
            _safe_div(ev_kw_hits, ev_checked_against_src) or 0.0, 4
        )

    # Accuracy metrics (only when --gold is supplied)
    if gold is not None:
        gold_raw_nodes: Set[str] = set()
        gold_base_nodes: Set[str] = set()
        for ent in gold.get("entities", []) or []:
            if not isinstance(ent, dict):
                continue
            cname = ent.get("canonical") or ent.get("standard_name") or ""
            m_raw, m_base, _ = map_entity(cname, alias_map)
            if m_raw:
                gold_raw_nodes.add(m_raw)
                gold_base_nodes.add(m_base)

        gold_skel_all_raw: Set[Tuple[str, str]] = set()
        gold_pol_all_raw: Set[Tuple[str, str, str]] = set()
        gold_skel_nonh_raw: Set[Tuple[str, str]] = set()
        gold_pol_nonh_raw: Set[Tuple[str, str, str]] = set()

        gold_skel_all_base: Set[Tuple[str, str]] = set()
        gold_pol_all_base: Set[Tuple[str, str, str]] = set()
        gold_skel_nonh_base: Set[Tuple[str, str]] = set()
        gold_pol_nonh_base: Set[Tuple[str, str, str]] = set()

        gold_pols_by_pair_raw: Dict[Tuple[str, str], Set[str]] = collections.defaultdict(set)
        gold_pols_by_pair_base: Dict[Tuple[str, str], Set[str]] = collections.defaultdict(set)
        explicit_conflict_raw: Set[Tuple[str, str]] = set()
        explicit_conflict_base: Set[Tuple[str, str]] = set()

        cond_total = 0
        cond_hits = 0
        gold_ev_kw_total = 0
        gold_ev_kw_hits = 0

        for rel in gold.get("relations", []) or []:
            if not isinstance(rel, dict):
                continue
            s_raw, s_base, _ = map_entity(rel.get("source", ""), alias_map)
            t_raw, t_base, _ = map_entity(rel.get("target", ""), alias_map)
            r_norm = normalize_relation(rel.get("relation", ""))
            if not s_raw or not t_raw:
                continue

            ps_raw, pt_raw = _canon_pair(s_raw, t_raw, r_norm)
            ps_base, pt_base = _canon_pair(s_base, t_base, r_norm)

            gold_skel_all_raw.add(_canon_pair(s_raw, t_raw, "相关"))
            gold_pol_all_raw.add((ps_raw, pt_raw, r_norm))
            gold_skel_all_base.add(_canon_pair(s_base, t_base, "相关"))
            gold_pol_all_base.add((ps_base, pt_base, r_norm))

            if r_norm != "包含":
                gold_skel_nonh_raw.add(_canon_pair(s_raw, t_raw, "相关"))
                gold_pol_nonh_raw.add((ps_raw, pt_raw, r_norm))
                gold_skel_nonh_base.add(_canon_pair(s_base, t_base, "相关"))
                gold_pol_nonh_base.add((ps_base, pt_base, r_norm))

            if r_norm in ("正作用", "负作用"):
                gold_pols_by_pair_raw[(s_raw, t_raw)].add(r_norm)
                gold_pols_by_pair_base[(s_base, t_base)].add(r_norm)

            if _is_truthy_flag(rel.get("is_conflict_pair")):
                explicit_conflict_raw.add((s_raw, t_raw))
                explicit_conflict_base.add((s_base, t_base))

            # Match against prediction using strict_state mode or base mode for condition/evidence keyword checks
            matched_rels = pred_edge_records_raw.get((ps_raw, pt_raw, r_norm), [])
            if not matched_rels and not strict_state:
                matched_rels = pred_edge_records_base.get((ps_base, pt_base, r_norm), [])

            g_conds = rel.get("conditions") or []
            if matched_rels and g_conds:
                cond_total += 1
                g_toks: Set[str] = set()
                for c in g_conds:
                    g_toks.update(_tokenize(str(c)))
                p_toks: Set[str] = set()
                for mr in matched_rels:
                    pc = mr.get("conditions") or []
                    if isinstance(pc, list):
                        for item in pc:
                            p_toks.update(_tokenize(str(item)))
                    elif isinstance(pc, str):
                        p_toks.update(_tokenize(pc))
                if g_toks and (g_toks & p_toks):
                    cond_hits += 1

            g_ev_kws = [str(k).strip() for k in (rel.get("evidence_keywords") or []) if str(k).strip()]
            if matched_rels and g_ev_kws:
                gold_ev_kw_total += 1
                ev_blob = " ".join(_normalize_for_match(str(mr.get("evidence", ""))) for mr in matched_rels)
                if all(normalize_text(kw) in ev_blob for kw in g_ev_kws):
                    gold_ev_kw_hits += 1

        conflict_pairs_raw = explicit_conflict_raw | {p for p, pols in gold_pols_by_pair_raw.items() if len(pols) >= 2}
        conflict_pairs_base = explicit_conflict_base | {p for p, pols in gold_pols_by_pair_base.items() if len(pols) >= 2}
        conflict_hit_raw = sum(1 for p in conflict_pairs_raw if len(pred_pols_by_pair_raw.get(p, set())) >= 2)
        conflict_hit_base = sum(1 for p in conflict_pairs_base if len(pred_pols_by_pair_base.get(p, set())) >= 2)

        result["accuracy"] = {
            "strict_state_mode": bool(strict_state),
            "entity_raw": _prf(gold_raw_nodes, pred_raw_nodes),
            "entity_base": _prf(gold_base_nodes, pred_base_nodes),
            "all": {
                "skeleton_raw": _prf(gold_skel_all_raw, pred_skel_all_raw),
                "polarity_raw": _prf(gold_pol_all_raw, pred_pol_all_raw),
                "skeleton_base": _prf(gold_skel_all_base, pred_skel_all_base),
                "polarity_base": _prf(gold_pol_all_base, pred_pol_all_base),
            },
            "non_hierarchy": {
                "skeleton_raw": _prf(gold_skel_nonh_raw, pred_skel_nonh_raw),
                "polarity_raw": _prf(gold_pol_nonh_raw, pred_pol_nonh_raw),
                "skeleton_base": _prf(gold_skel_nonh_base, pred_skel_nonh_base),
                "polarity_base": _prf(gold_pol_nonh_base, pred_pol_nonh_base),
            },
            "conflict_pair_count_raw": len(conflict_pairs_raw),
            "conflict_pair_recall_raw": round(_safe_div(conflict_hit_raw, len(conflict_pairs_raw)), 4) if conflict_pairs_raw else None,
            "conflict_pair_count_base": len(conflict_pairs_base),
            "conflict_pair_recall_base": round(_safe_div(conflict_hit_base, len(conflict_pairs_base)), 4) if conflict_pairs_base else None,
            "condition_match_rate": round(_safe_div(cond_hits, cond_total), 4) if cond_total else None,
            "condition_match_count": f"{cond_hits}/{cond_total}",
            "gold_ev_keyword_hit_rate": round(_safe_div(gold_ev_kw_hits, gold_ev_kw_total), 4) if gold_ev_kw_total else None,
            "gold_ev_keyword_hit_count": f"{gold_ev_kw_hits}/{gold_ev_kw_total}",
        }

    return result


# =====================================================================
# 4. Cross-Prediction Consensus & Optional Log Attachment
# =====================================================================
def compute_consensus(evals: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if len(evals) < 2:
        return None

    def _jaccard(a: Set[Any], b: Set[Any]) -> float:
        union = a | b
        return round(len(a & b) / len(union), 4) if union else 1.0

    pairwise = []
    for i in range(len(evals)):
        for j in range(i + 1, len(evals)):
            sa = evals[i]["_sets"]
            sb = evals[j]["_sets"]
            pairwise.append({
                "pair": f"{evals[i]['label']} vs {evals[j]['label']}",
                "raw_entity_jaccard": _jaccard(sa["raw_entities"], sb["raw_entities"]),
                "base_entity_jaccard": _jaccard(sa["base_entities"], sb["base_entities"]),
                "exact_triple_jaccard": _jaccard(sa["exact_triples_raw"], sb["exact_triples_raw"]),
            })

    common_base_entities = set.intersection(*(ev["_sets"]["base_entities"] for ev in evals))
    common_exact_triples = set.intersection(*(ev["_sets"]["exact_triples_raw"] for ev in evals))
    return {
        "pairwise": pairwise,
        "common_base_entity_count": len(common_base_entities),
        "common_exact_triple_count": len(common_exact_triples),
    }


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _attach_logs(
    evals: List[Dict[str, Any]],
    pred_paths: Sequence[str],
    biokgs: Sequence[Dict[str, Any]],
    pruning_logs: Sequence[str],
    metrics_logs: Sequence[str],
) -> None:
    if pruning_logs:
        loaded_p = [(p, _load_json(p)) for p in pruning_logs]
        if len(loaded_p) == len(evals):
            for ev, (pth, data) in zip(evals, loaded_p):
                ev["pruning_log"] = _summarize_pruning_log(pth, data)
        else:
            for pth, data in loaded_p:
                pid = str((data.get("meta") or {}).get("project_id", ""))
                attached = False
                if pid:
                    for ev, b in zip(evals, biokgs):
                        if str(b.get("project_id", "")) == pid:
                            ev["pruning_log"] = _summarize_pruning_log(pth, data)
                            attached = True
                            break
                if not attached and len(evals) == 1:
                    evals[0]["pruning_log"] = _summarize_pruning_log(pth, data)

    if metrics_logs:
        loaded_m = [(p, _load_json(p)) for p in metrics_logs]
        if len(loaded_m) == len(evals):
            for ev, (pth, data) in zip(evals, loaded_m):
                ev["metrics_log"] = _summarize_metrics_log(pth, data)
        elif len(evals) == 1 and loaded_m:
            evals[0]["metrics_log"] = _summarize_metrics_log(loaded_m[-1][0], loaded_m[-1][1])


def _summarize_pruning_log(path: str, data: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "file": os.path.basename(path),
        "kind": data.get("kind"),
        "proposal_count": data.get("proposal_count"),
        "executed_count": data.get("executed_count"),
        "applied": data.get("applied"),
        "before_counts": data.get("before_counts"),
        "after_counts": data.get("after_counts"),
        "meta": data.get("meta"),
    }


def _summarize_metrics_log(path: str, data: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "file": os.path.basename(path),
        "model": data.get("model"),
        "reasoning_effort": data.get("reasoning_effort"),
        "elapsed_sec": data.get("elapsed_sec"),
        "llm_calls": data.get("llm_calls"),
        "tokens": data.get("tokens"),
        "reflection": data.get("reflection"),
        "switches": data.get("switches"),
    }


# =====================================================================
# 5. Formatting & Exports
# =====================================================================
def _fmt_val(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _flatten_row(ev: Dict[str, Any]) -> Dict[str, Any]:
    s = ev["structure"]
    row: Dict[str, Any] = {
        "label": ev["label"],
        "entities_raw": s["entities_raw"],
        "entities_base": s["entities_base"],
        "state_splits": s["state_split_count"],
        "dup_state_clusters": s["duplicate_state_clusters"],
        "relations_total": s["relations_total"],
        "pos": s["pos_count"],
        "neg": s["neg_count"],
        "corr": s["corr_count"],
        "corr_ratio": s["corr_ratio"],
        "hier": s["hier_count"],
        "shortcuts": s["shortcut_count"],
        "hypotheses": s["hypothesis_count"],
        "dangling": s["dangling_edges"],
        "self_loops": s["self_loops"],
        "isolated": s["isolated_nodes"],
        "components": s["connected_components"],
        "largest_comp": s["largest_component_size"],
        "hier_2cycles": s["hier_2cycles"],
        "doc_hash_cov": s["doc_hash_coverage"],
        "cond_ratio": s["cond_nonempty_ratio"],
        "ev_present": s["evidence_presence_rate"],
    }
    if "source_ev_substring_hit_rate" in s:
        row["src_ev_sub_hit"] = s["source_ev_substring_hit_rate"]
        row["src_ev_kw_hit"] = s["source_ev_keyword_hit_rate"]
    if "accuracy" in ev:
        a = ev["accuracy"]
        row["ent_raw_F1"] = a["entity_raw"]["f1"]
        row["ent_base_F1"] = a["entity_base"]["f1"]
        row["all_skel_F1_raw"] = a["all"]["skeleton_raw"]["f1"]
        row["all_pol_F1_raw"] = a["all"]["polarity_raw"]["f1"]
        row["all_pol_F1_base"] = a["all"]["polarity_base"]["f1"]
        row["nonh_skel_F1_raw"] = a["non_hierarchy"]["skeleton_raw"]["f1"]
        row["nonh_pol_F1_raw"] = a["non_hierarchy"]["polarity_raw"]["f1"]
        row["nonh_pol_F1_base"] = a["non_hierarchy"]["polarity_base"]["f1"]
        row["conflict_R_raw"] = a["conflict_pair_recall_raw"]
        row["conflict_R_base"] = a["conflict_pair_recall_base"]
        row["cond_match"] = a["condition_match_rate"]
        row["gold_ev_kw_hit"] = a["gold_ev_keyword_hit_rate"]
    if "metrics_log" in ev:
        m = ev["metrics_log"]
        row["elapsed_sec"] = m.get("elapsed_sec")
        row["total_tokens"] = (m.get("tokens") or {}).get("total")
        row["llm_calls"] = (m.get("llm_calls") or {}).get("total")
    if "pruning_log" in ev:
        p = ev["pruning_log"]
        row["prune_props"] = p.get("proposal_count")
        row["prune_exec"] = p.get("executed_count")
    return row


def render_markdown_table(rows: Sequence[Dict[str, Any]], columns: Sequence[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, sep]
    for r in rows:
        lines.append("| " + " | ".join(_fmt_val(r.get(c)) for c in columns) + " |")
    return "\n".join(lines)


def _strip_internal(evals: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cleaned = []
    for ev in evals:
        item = {k: v for k, v in ev.items() if k != "_sets"}
        cleaned.append(item)
    return cleaned


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline Bio-Graph Agent .biokg scorer & comparison tool.")
    parser.add_argument("--gold", default=None, help="Optional path to gold benchmark JSON.")
    parser.add_argument("--pred", nargs="+", required=True, help="One or more project.biokg files.")
    parser.add_argument("--labels", nargs="+", default=None, help="Optional readable labels for --pred files.")
    parser.add_argument("--source-text", default=None, help="Optional source .txt or .pdf for evidence grounding verification.")
    parser.add_argument("--strict-state", action="store_true", help="Do not fall back to base key for condition/evidence matching.")
    parser.add_argument("--exclude-hierarchy", action="store_true", help="Highlight non_hierarchy columns in terminal summary (JSON always includes both).")
    parser.add_argument("--dup-sim-threshold", type=float, default=0.85, help="Similarity threshold for duplicate_state_clusters (default: 0.85).")
    parser.add_argument("--pruning-log", nargs="+", default=None, help="Optional pruning_*.json file(s) from eval_logger.")
    parser.add_argument("--metrics-log", nargs="+", default=None, help="Optional pipeline_*.json file(s) from eval_logger.")
    parser.add_argument("--out-json", default=None, help="Optional output JSON report path.")
    parser.add_argument("--out-csv", default=None, help="Optional output CSV summary path.")
    args = parser.parse_args(argv)

    gold: Optional[Dict[str, Any]] = None
    if args.gold:
        gold = _load_json(args.gold)

    source_text_norm = _normalize_for_match(_extract_source_text(args.source_text)) if args.source_text else ""

    biokgs: List[Dict[str, Any]] = []
    labels: List[str] = []
    for idx, pth in enumerate(args.pred):
        data = _load_json(pth)
        biokgs.append(data)
        if args.labels and idx < len(args.labels):
            labels.append(args.labels[idx])
        else:
            labels.append(str(data.get("project_name") or Path(pth).parent.name or Path(pth).stem))

    evals = [
        evaluate_prediction(
            b,
            lbl,
            gold=gold,
            source_text_norm=source_text_norm,
            strict_state=args.strict_state,
            dup_sim_threshold=args.dup_sim_threshold,
        )
        for b, lbl in zip(biokgs, labels)
    ]
    _attach_logs(evals, args.pred, biokgs, args.pruning_log or [], args.metrics_log or [])
    consensus = compute_consensus(evals)

    rows = [_flatten_row(ev) for ev in evals]

    # Print neat Markdown tables
    struct_cols = [
        "label", "entities_raw", "entities_base", "state_splits", "dup_state_clusters",
        "relations_total", "pos", "neg", "corr", "hier", "shortcuts", "dangling",
        "isolated", "hier_2cycles", "doc_hash_cov", "ev_present",
    ]
    if source_text_norm:
        struct_cols.extend(["src_ev_sub_hit", "src_ev_kw_hit"])
    if args.metrics_log:
        struct_cols.extend(["elapsed_sec", "total_tokens", "llm_calls"])
    if args.pruning_log:
        struct_cols.extend(["prune_props", "prune_exec"])

    print("### Structural Hygiene Summary\n")
    print(render_markdown_table(rows, struct_cols))

    if gold is not None:
        acc_cols = ["label", "ent_raw_F1", "ent_base_F1"]
        if args.exclude_hierarchy:
            acc_cols.extend(["nonh_skel_F1_raw", "nonh_pol_F1_raw", "nonh_pol_F1_base"])
        else:
            acc_cols.extend(["all_pol_F1_raw", "all_pol_F1_base", "nonh_skel_F1_raw", "nonh_pol_F1_raw", "nonh_pol_F1_base"])
        acc_cols.extend(["conflict_R_raw", "conflict_R_base", "cond_match", "gold_ev_kw_hit"])
        print("\n### Benchmark Accuracy Summary\n")
        print(render_markdown_table(rows, acc_cols))

    if consensus:
        print("\n### Cross-Prediction Consensus\n")
        print(render_markdown_table(
            consensus["pairwise"],
            ["pair", "raw_entity_jaccard", "base_entity_jaccard", "exact_triple_jaccard"],
        ))
        print(
            f"\nCommon base entities: **{consensus['common_base_entity_count']}** | "
            f"Common exact raw triples: **{consensus['common_exact_triple_count']}**"
        )

    report = {
        "gold_name": gold.get("benchmark_name") if gold else None,
        "gold_type": gold.get("benchmark_type") if gold else None,
        "strict_state": bool(args.strict_state),
        "dup_sim_threshold": args.dup_sim_threshold,
        "results": _strip_internal(evals),
        "consensus": consensus,
    }

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.out_csv:
        out_c = Path(args.out_csv)
        out_c.parent.mkdir(parents=True, exist_ok=True)
        all_keys: List[str] = []
        for r in rows:
            for k in r:
                if k not in all_keys:
                    all_keys.append(k)
        with out_c.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys)
            writer.writeheader()
            writer.writerows(rows)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
