"""生物知识图谱后端核心流水线：包含拓扑关系规整提纯引擎、抽取总调度管道与路径挖掘器。"""

from LLM_SYS import BioBrainAgent
from IO_SYS import GraphVisualizer,PDFProcessor
from eval_logger import write_metrics_json
import os
import re
import time
import threading
import collections
import concurrent.futures

# =====================================================================
# 1. 拓扑关系规整与提纯引擎（无向折叠、同种合并与机制提纯）
# =====================================================================
def is_symmetric_relation(rel_type: str) -> bool:
    """
    判断关系是否属于无向/对称关系（如'相关'、'相互作用'、'结合'等）。
    对于对称关系，A->B 与 B->A 在语义与图拓扑上完全等价，应折叠为单一规范方向连线。
    """
    if not rel_type or not isinstance(rel_type, str):
        return True  # 默认缺省视为粗糙相关

    r = rel_type.strip().lower()

    # 1. 强有向关系关键词（绝不对称）
    directed_markers = [
        "正作用", "负作用", "包含", "激活", "促进", "抑制", "阻断", "拮抗",
        "上调", "下调", "降解", "磷酸化", "转录", "诱导", "表达",
        "activate", "inhibit", "suppress", "promote", "contain", "include",
        "upregulate", "downregulate", "phosphorylat", "induce"
    ]
    for dm in directed_markers:
        if dm in r:
            return False

    # 2. 经典对称/互作/无向关系关键词
    symmetric_markers = [
        "相关", "关联", "相互作用", "结合", "复合物", "互作",
        "interact", "correlat", "associat", "bind", "complex"
    ]
    for sm in symmetric_markers:
        if sm in r:
            return True

    # 3. 兜底判断：系统标准分类中除明确有向动作外，其余均作为粗糙对称连线处理
    return True


def is_mechanism_relation(rel_type: str) -> bool:
    """判断是否为明确的具体因果机制或层级关系（如'正作用'、'负作用'、'包含'等）"""
    return not is_symmetric_relation(rel_type)


def _condition_canonical_key(cond: str) -> str:
    """生成用于条件去冗余的轻度规范键（忽略前导 human/the/a 与尾部 neuron(s)/cell(s)/复数 s）。"""
    cl = str(cond).strip().lower()
    ck = re.sub(r'^(?:human|the|a|an)\s+', '', cl)
    ck = re.sub(r'\s+(?:neurons?|cells?)$', '', ck)
    ck = re.sub(r's$', '', ck)
    return re.sub(r'[\s\-_]+', ' ', ck).strip() or cl


def normalize_conditions(raw_conditions) -> list:
    """清洗并同源去冗余边实验条件列表（兼容 list/str/None，冲突同源项保留更简短表达）。"""
    if not raw_conditions:
        return []
    if isinstance(raw_conditions, str):
        items = [x.strip() for x in re.split(r'[;；|]', raw_conditions) if x.strip()]
    elif isinstance(raw_conditions, list):
        items = [str(x).strip() for x in raw_conditions if x is not None and str(x).strip()]
    else:
        return []
    deduped = {}
    for c in items:
        cl = c.lower()
        if cl in ("none", "n/a", "null", "无", "未知"):
            continue
        ck = _condition_canonical_key(c)
        if ck not in deduped or len(c) < len(deduped[ck]):
            deduped[ck] = c
    return list(deduped.values())


def merge_relation_attributes(target_item: dict, incoming_item: dict) -> dict:
    """
    通用关系属性无损聚合合并：
    将 incoming_item 的权重热度 (weight)、原文证据 (evidence)、文献来源 (doc_source)、
    文献哈希 (doc_hash)、原因说明 (reason)、实验条件 (conditions) 与假说标记 (is_hypothesis)
    无损合并入 target_item。
    """
    if not isinstance(target_item, dict) or not isinstance(incoming_item, dict):
        return target_item

    # 1. 权重热度累加
    w_tgt = target_item.get("weight", 1)
    w_inc = incoming_item.get("weight", 1)
    try:
        w_tgt = float(w_tgt) if "." in str(w_tgt) else int(w_tgt)
    except Exception:
        w_tgt = 1
    try:
        w_inc = float(w_inc) if "." in str(w_inc) else int(w_inc)
    except Exception:
        w_inc = 1
    target_item["weight"] = w_tgt + w_inc

    # 2. 证据原文无损拼接与去重
    old_ev = str(target_item.get("evidence", "")).strip()
    new_ev = str(incoming_item.get("evidence", "")).strip()
    if new_ev and new_ev != "无":
        if not old_ev or old_ev == "无":
            target_item["evidence"] = new_ev
        elif new_ev not in old_ev:
            target_item["evidence"] = f"{old_ev}\n---\n{new_ev}"

    # 3. 文献来源去重合并 (以 ' | ' 分隔)
    old_doc = str(target_item.get("doc_source", "")).strip()
    new_doc = str(incoming_item.get("doc_source", "")).strip()
    if new_doc and new_doc != "未知文献":
        if not old_doc or old_doc == "未知文献":
            target_item["doc_source"] = new_doc
        else:
            docs_exist = [d.strip() for d in old_doc.split("|") if d.strip()]
            docs_new = [d.strip() for d in new_doc.split("|") if d.strip()]
            for d in docs_new:
                if d not in docs_exist:
                    docs_exist.append(d)
            target_item["doc_source"] = " | ".join(docs_exist)

    # 4. 文献哈希去重合并
    old_hash = str(target_item.get("doc_hash", "")).strip()
    new_hash = str(incoming_item.get("doc_hash", "")).strip()
    if new_hash:
        if not old_hash:
            target_item["doc_hash"] = new_hash
        else:
            hashes_exist = [h.strip() for h in old_hash.split("|") if h.strip()]
            hashes_new = [h.strip() for h in new_hash.split("|") if h.strip()]
            for h in hashes_new:
                if h not in hashes_exist:
                    hashes_exist.append(h)
            target_item["doc_hash"] = " | ".join(hashes_exist)

    # 5. 原因说明去重合并
    old_reason = str(target_item.get("reason", "")).strip()
    new_reason = str(incoming_item.get("reason", "")).strip()
    if new_reason:
        if not old_reason:
            target_item["reason"] = new_reason
        elif new_reason not in old_reason:
            target_item["reason"] = f"{old_reason} | {new_reason}"

    # 6. 捷径标记（任一为捷径则保留为捷径）
    if incoming_item.get("is_shortcut") is True or str(incoming_item.get("is_shortcut")).lower() == "true":
        target_item["is_shortcut"] = True

    # 7. 实验条件列表同源去冗余合并（兼容旧边无 conditions 字段，并过滤与端点同名冗余项）
    endpoint_lows = {
        str(target_item.get("source", "")).strip().lower(),
        str(target_item.get("target", "")).strip().lower(),
    }
    combined_conds = normalize_conditions(target_item.get("conditions")) + normalize_conditions(incoming_item.get("conditions"))
    merged_conds = [c for c in normalize_conditions(combined_conds) if c.lower() not in endpoint_lows]
    if merged_conds:
        target_item["conditions"] = merged_conds
    elif "conditions" in target_item:
        target_item.pop("conditions", None)

    # 8. 假说边标记：仅双方均为假说时才保留 True（真实文献边合并后自动晋升为事实边）
    t_hypo = (target_item.get("is_hypothesis") is True) or (str(target_item.get("is_hypothesis")).lower() == "true")
    i_hypo = (incoming_item.get("is_hypothesis") is True) or (str(incoming_item.get("is_hypothesis")).lower() == "true")
    if t_hypo and i_hypo:
        target_item["is_hypothesis"] = True
    elif "is_hypothesis" in target_item:
        target_item.pop("is_hypothesis", None)

    return target_item


def consolidate_homogeneous_relations(relations: list) -> list:
    """
    同种关系合并（去重、对称折叠与属性聚合）：
    1. 针对对称关系（如“相关”）：将双向 A->B 与 B->A 规整为统一标准方向（按字典序规范节点对，如 min(A,B) -> max(A,B)）；
    2. 针对有向关系（如“正作用”、“负作用”、“包含”）：保持方向独立性，仅合并同向同类型的重复边；
    3. 合并属性：累加热度权重 (weight)，按段落去重无损拼接原文证据 (evidence)，
       去重拼接文献出处 (doc_source) 与文献哈希 (doc_hash)，合并分析原因 (reason)。
    """
    if not relations:
        return []

    master_map = {}
    ordered_keys = []

    for rel in relations:
        if not isinstance(rel, dict):
            continue

        s = str(rel.get("source", "")).strip()
        t = str(rel.get("target", "")).strip()
        r = str(rel.get("relation", "")).strip()

        if not s or not t:
            continue

        # 确定规范方向与聚合主键
        if is_symmetric_relation(r):
            # 对称关系：按字典序规范方向，A->B 与 B->A 映射为同一主键
            if s <= t:
                canon_s, canon_t = s, t
            else:
                canon_s, canon_t = t, s
            key = (canon_s, canon_t, r)
        else:
            # 有向关系：严格保持方向
            canon_s, canon_t = s, t
            key = (s, t, r)

        if key in master_map:
            existing = master_map[key]
            merge_relation_attributes(existing, rel)
        else:
            # 全新边：复制字典并规范化端点
            new_entry = dict(rel)
            new_entry["source"] = canon_s
            new_entry["target"] = canon_t
            new_entry["relation"] = r
            if "weight" not in new_entry:
                new_entry["weight"] = 1
            master_map[key] = new_entry
            ordered_keys.append(key)

    return [master_map[k] for k in ordered_keys]


def purify_mechanism_relations(relations: list) -> list:
    """
    不同关系提纯（高阶机制吸收覆盖粗糙相关连线）：
    当同一对实体（无视方向）之间同时存在高信息量的具体机制/层级关系（如'正作用'、'负作用'、'包含'）
    与低信息量的笼统'相关'关系时：
    1. 将粗糙'相关'关系的原文证据、文献出处、哈希与权重热度完整无损地合并转移至该机制连线上；
    2. 从图谱中彻底剔除已被机制覆盖的粗糙'相关'冗余连线；
    3. 若两节点间仅有机制关系，或仅有粗糙相关关系，则予以完整保留。
    """
    if not relations:
        return []

    # 1. 按无向实体对归组
    pair_groups = {}
    for rel in relations:
        if not isinstance(rel, dict):
            continue
        s = str(rel.get("source", "")).strip()
        t = str(rel.get("target", "")).strip()
        if not s or not t:
            continue
        pair = (min(s, t), max(s, t))
        if pair not in pair_groups:
            pair_groups[pair] = []
        pair_groups[pair].append(rel)

    purified_relations = []

    for pair, rel_list in pair_groups.items():
        # 分离明确机制关系与粗糙相关关系
        mechanisms = [r for r in rel_list if is_mechanism_relation(r.get("relation", ""))]
        coarse_rels = [r for r in rel_list if not is_mechanism_relation(r.get("relation", ""))]

        if mechanisms and coarse_rels:
            # 存在机制连线覆盖粗糙相关线：将 coarse_rels 的证据/权重/出处无损吸收进机制关系
            for c_rel in coarse_rels:
                c_src = str(c_rel.get("source", "")).strip()
                c_tgt = str(c_rel.get("target", "")).strip()

                # 优先匹配同向机制关系，若无则吸收进首个机制关系
                matched_mech = next(
                    (m for m in mechanisms if str(m.get("source", "")).strip() == c_src and str(m.get("target", "")).strip() == c_tgt),
                    mechanisms[0]
                )

                merge_relation_attributes(matched_mech, c_rel)

            # 仅保留吸收了粗糙证据的机制关系，粗糙相关关系被剔除
            purified_relations.extend(mechanisms)
        else:
            # 只有机制关系或只有粗糙关系，全部保留
            purified_relations.extend(rel_list)

    return purified_relations


def merge_coarse_relation_into_target(relations: list, src: str, tgt: str, coarse_rel: str = "相关", target_rel: str = None) -> list:
    """
    单对节点间粗糙关系的提纯合并：
    将指定实体对间的粗糙关系（如'相关'）的证据、文献来源、哈希和权重热度，
    无损合并入同对实体间的具体机制关系（如'正作用'、'负作用'、'包含'）中，并安全移除该粗糙关系。
    若找不到对应机制关系，则回退为安全保留或按需剔除。
    """
    if not relations:
        return []

    s_clean = str(src).strip()
    t_clean = str(tgt).strip()
    r_clean = str(coarse_rel).strip()

    # 1. 查找待合并的粗糙关系条目
    coarse_idx = -1
    for i, rel in enumerate(relations):
        rs = str(rel.get("source", "")).strip()
        rt = str(rel.get("target", "")).strip()
        rr = str(rel.get("relation", "")).strip()
        if ((rs == s_clean and rt == t_clean) or (rs == t_clean and rt == s_clean)) and rr == r_clean:
            coarse_idx = i
            break

    if coarse_idx == -1:
        return relations

    coarse_item = relations[coarse_idx]

    # 2. 查找接收证据的目标机制关系
    target_item = None
    for rel in relations:
        if rel is coarse_item:
            continue
        rs = str(rel.get("source", "")).strip()
        rt = str(rel.get("target", "")).strip()
        rr = str(rel.get("relation", "")).strip()
        if (rs == s_clean and rt == t_clean) or (rs == t_clean and rt == s_clean):
            if target_rel:
                if rr == str(target_rel).strip():
                    target_item = rel
                    break
            else:
                if is_mechanism_relation(rr):
                    target_item = rel
                    break

    # 3. 若找到目标机制，执行无损属性吸收
    if target_item is not None:
        merge_relation_attributes(target_item, coarse_item)
        # 4. 只有在成功吸收合并入目标机制后，才剔除粗糙关系！
        relations.pop(coarse_idx)
    else:
        # 防漏保护：未找到可吸收的目标机制关系时保留该粗糙关系，防止证据丢失
        print(f"   ⚠️ [提纯防漏] 未在 '{s_clean}' 与 '{t_clean}' 之间找到可吸收的目标机制关系，安全保留粗糙连线。")

    return relations


def fold_symmetric_relations(relations: list, node_a: str, node_b: str, relation: str = "相关") -> list:
    """
    单对节点间双向对称连线的折叠合并：
    将 node_a 与 node_b 之间的同种对称关系（如'相关'）合并为单向规范条目，
    无损累加热度权重，无损拼接去重证据原文与文献出处，抹除反向冗余连线。
    """
    if not relations:
        return []

    a_clean = str(node_a).strip()
    b_clean = str(node_b).strip()
    r_clean = str(relation).strip()

    # 规范化方向（按字典序确定规范条目的 source 与 target）
    if a_clean <= b_clean:
        canon_s, canon_t = a_clean, b_clean
    else:
        canon_s, canon_t = b_clean, a_clean

    canonical_item = None
    to_absorb = []
    remaining = []

    for rel in relations:
        if not isinstance(rel, dict):
            continue
        s = str(rel.get("source", "")).strip()
        t = str(rel.get("target", "")).strip()
        r = str(rel.get("relation", "")).strip()

        is_pair = ((s == a_clean and t == b_clean) or (s == b_clean and t == a_clean))
        if is_pair and r == r_clean:
            if canonical_item is None:
                canonical_item = rel
                # 规范化首个条目的端点为字典序标准方向
                canonical_item["source"] = canon_s
                canonical_item["target"] = canon_t
            else:
                to_absorb.append(rel)
        else:
            remaining.append(rel)

    if canonical_item is not None:
        for item in to_absorb:
            merge_relation_attributes(canonical_item, item)
        remaining.append(canonical_item)

    return remaining


def merge_hierarchy_relation(relations: list, parent: str, child: str, reason: str = "") -> list:
    """
    建立层级与破除循环包含（无损合并与拓扑规整）：
    确立 parent ─[包含]▶ child 的规范单向层级，
    并将两节点之间所有的反向包含边 (child ─[包含]▶ parent)、已存在的正向包含边、
    以及低信息量粗糙相关边 (parent <-> child '相关') 的证据、来源、哈希和权重无损聚合到该规范层级边中，
    彻底消除反向包含与多余粗糙线，破除循环矛盾。
    """
    p_clean = str(parent).strip()
    c_clean = str(child).strip()
    clean_reason = str(reason).strip() if reason else ""

    if not relations:
        return [{
            "source": p_clean,
            "target": c_clean,
            "relation": "包含",
            "evidence": "AI 智能逻辑推导",
            "doc_source": "AI 分析",
            "doc_hash": "",
            "weight": 1,
            "reason": clean_reason or "建立层级分类"
        }]

    canonical_item = None
    to_absorb = []
    remaining = []

    for rel in relations:
        if not isinstance(rel, dict):
            continue
        s = str(rel.get("source", "")).strip()
        t = str(rel.get("target", "")).strip()
        r = str(rel.get("relation", "")).strip()

        is_forward = (s == p_clean and t == c_clean)
        is_reverse = (s == c_clean and t == p_clean)

        if is_forward and r == "包含":
            if canonical_item is None:
                canonical_item = rel
            else:
                to_absorb.append(rel)
        elif is_reverse and r == "包含":
            # 反向包含边：必须被吸收并消除！
            to_absorb.append(rel)
        elif (is_forward or is_reverse) and r in ["相关", "关联"]:
            # 伴随的粗糙相关边：吸收并消除
            to_absorb.append(rel)
        else:
            remaining.append(rel)

    if canonical_item is None:
        canonical_item = {
            "source": p_clean,
            "target": c_clean,
            "relation": "包含",
            "evidence": "",
            "doc_source": "",
            "doc_hash": "",
            "weight": 0,
            "reason": clean_reason
        }

    for item in to_absorb:
        merge_relation_attributes(canonical_item, item)

    # 兜底补充空缺元数据
    if not str(canonical_item.get("evidence", "")).strip():
        canonical_item["evidence"] = "AI 智能逻辑推导"
    if not str(canonical_item.get("doc_source", "")).strip():
        canonical_item["doc_source"] = "AI 分析"
    if not canonical_item.get("weight") or canonical_item.get("weight") <= 0:
        canonical_item["weight"] = 1
    if clean_reason and (not canonical_item.get("reason") or clean_reason not in str(canonical_item.get("reason"))):
        if not canonical_item.get("reason"):
            canonical_item["reason"] = clean_reason
        else:
            canonical_item["reason"] = f"{canonical_item['reason']} | {clean_reason}"

    remaining.append(canonical_item)
    return remaining


def ensure_state_hierarchy_relations(entities: list, relations: list):
    """
    为带 `[state]` 尾缀的分子状态/定位节点补齐 `母实体 ─[包含]▶ 母实体 [state]` 层级边。
    - 不改动已有母节点名称，也不合并状态节点到母节点；
    - 仅在母节点已存在，或同一母节点下存在 ≥2 个不同状态节点时（自动补建母节点）建立层级边。
    """
    if not entities:
        return entities, relations

    name_by_lower = {}
    for ent in entities:
        if not isinstance(ent, dict):
            continue
        nm = str(ent.get("standard_name", "")).strip()
        if nm:
            name_by_lower[nm.lower()] = nm

    states_by_base = collections.defaultdict(list)
    base_display = {}
    for ent in entities:
        if not isinstance(ent, dict):
            continue
        nm = str(ent.get("standard_name", "")).strip()
        base, state_lbl = BioBrainAgent.parse_entity_state_suffix(nm)
        if state_lbl and base:
            b_low = base.lower()
            states_by_base[b_low].append((nm, ent))
            base_display.setdefault(b_low, base)

    updated_relations = list(relations or [])
    for b_low, state_items in states_by_base.items():
        parent_exists = b_low in name_by_lower
        if not parent_exists and len(state_items) < 2:
            continue

        if parent_exists:
            parent_name = name_by_lower[b_low]
        else:
            parent_name = base_display[b_low]
            merged_sources = []
            for _, s_ent in state_items:
                ds = str(s_ent.get("doc_source", "")).strip()
                if ds:
                    for part in ds.split("|"):
                        p = part.strip()
                        if p and p not in merged_sources:
                            merged_sources.append(p)
            entities.append({
                "standard_name": parent_name,
                "aliases": [],
                "doc_source": " | ".join(merged_sources) if merged_sources else "AI 分析"
            })
            name_by_lower[b_low] = parent_name

        for state_name, _ in state_items:
            if state_name == parent_name:
                continue
            already_linked = any(
                r.get("source") == parent_name and r.get("target") == state_name and r.get("relation") == "包含"
                for r in updated_relations if isinstance(r, dict)
            )
            if not already_linked:
                updated_relations = merge_hierarchy_relation(
                    updated_relations,
                    parent=parent_name,
                    child=state_name,
                    reason="分子状态/定位层级归属"
                )

    return entities, updated_relations


def detect_split_state_candidates(entities: list, relations: list, max_candidates: int = 10) -> list:
    """
    0-Token 冲突驱动候选节点预筛：
    找出尚未带 [state] 尾缀、但存在以下任一迹象的母节点，供受控分子状态拆分模块诊断：
    1) 同一有向节点对间同时存在 '正作用' 与 '负作用' 冲突；
    2) 非 '包含' 关系的关联证据文本横跨 ≥2 类修饰/定位/形态分化关键词。
    """
    if not entities or not relations:
        return []

    ent_names = {
        str(e.get("standard_name", "")).strip()
        for e in entities if isinstance(e, dict) and str(e.get("standard_name", "")).strip()
    }
    plain_names = {
        nm for nm in ent_names
        if not BioBrainAgent.parse_entity_state_suffix(nm)[1]
    }
    if not plain_names:
        return []

    pair_pols = collections.defaultdict(set)
    ev_by_node = collections.defaultdict(list)
    for rel in relations:
        if not isinstance(rel, dict):
            continue
        s = str(rel.get("source", "")).strip()
        t = str(rel.get("target", "")).strip()
        r = str(rel.get("relation", "")).strip()
        ev = str(rel.get("evidence", "")).strip()
        if not s or not t or s == t:
            continue
        if r in ("正作用", "负作用"):
            pair_pols[(s, t)].add(r)
        if ev and ev not in ("无", "AI 智能逻辑推导") and r != "包含":
            if s in plain_names:
                ev_by_node[s].append(ev)
            if t in plain_names:
                ev_by_node[t].append(ev)

    scores = collections.Counter()
    for (s, t), pols in pair_pols.items():
        if len(pols) > 1:
            if s in plain_names:
                scores[s] += 3
            if t in plain_names:
                scores[t] += 3

    clue_groups = [
        r'\b(?:nuclear|nucleus|nuclei)\b|核内|入核|细胞核',
        r'\b(?:cytoplasm\w*|cytosol\w*)\b|胞质|细胞质',
        r'\b(?:soma|cell body)\b|胞体',
        r'\b(?:neurit\w*|axon\w*|dendrit\w*)\b|神经突|轴突|树突',
        r'\b(?:plasma[\s-]membrane|membrane[\s-]bound)\b|质膜|膜结合',
        r'\b(?:extracellular|secreted|conditioned media)\b|胞外|分泌',
        r'\b(?:phospho\w*|p-[A-Z][a-z]{2}\d+|Ser\d+|Thr\d+|Tyr\d+)\b|磷酸化',
        r'\b(?:acetyl\w*|ubiquitin\w*|methyl\w*|palmitoyl\w*|neddylat\w*)\b|乙酰化|泛素化|甲基化|棕榈酰化',
        r'\b(?:wild[\s-]type|WT)\b|野生型',
        r'\b(?:mutant|mutation|mut)\b|突变型|突变体',
        r'\b(?:monomer\w*)\b|单体',
        r'\b(?:oligomer\w*|fibril\w*|aggregate\w*)\b|寡聚体|原纤维|聚集体',
        r'\b(?:N[\s-]terminal|N[\s-]term)\b|N端',
        r'\b(?:C[\s-]terminal|C[\s-]term)\b|C端',
    ]
    compiled_clues = [re.compile(pat, re.IGNORECASE) for pat in clue_groups]

    for nm, evs in ev_by_node.items():
        blob = " ".join(evs)
        hits = sum(1 for pat in compiled_clues if pat.search(blob))
        if hits >= 2:
            scores[nm] += hits

    return [nm for nm, _ in scores.most_common(max_candidates)]


def execute_split_state(entities: list, relations: list, parent_node: str, splits: list, reason: str = ""):
    """
    原子执行受控分子状态拆分操作：
    - 严格保留母节点原名不变；
    - 新增或复用各独立子状态节点 `splits[i].standard_name` 并自动补齐 `母节点 ─[包含]▶ 子状态节点`；
    - 按 `splits[i].edges` 将匹配边的母节点端点无损重定向至对应子状态节点（保留全部 evidence/conditions/doc_source/weight）；
    - 支持容错匹配（忽略大小写、子状态名回映射、常见关系词归一及唯一 `(s, t)` 回退），并输出明确日志避免静默空转；
    - 未被任何子状态认领的其余母节点边原样保留，绝不丢边。
    """
    import copy

    raw_parent = str(parent_node or "").strip()
    if not raw_parent or not splits or not isinstance(splits, list):
        print(f"   ⚠️ [STATE SPLIT] 参数无效，跳过拆分: parent_node={parent_node!r}")
        return entities, relations

    ent_map = {
        str(e.get("standard_name", "")).strip(): e
        for e in entities if isinstance(e, dict) and str(e.get("standard_name", "")).strip()
    }
    ent_lower_map = {k.lower(): k for k in ent_map}
    p_name = raw_parent if raw_parent in ent_map else ent_lower_map.get(raw_parent.lower(), "")
    parent_ent = ent_map.get(p_name) if p_name else None
    if not parent_ent:
        print(f"   ⚠️ [STATE SPLIT] 未找到母节点 '{raw_parent}'，跳过拆分")
        return entities, relations

    parent_doc = str(parent_ent.get("doc_source", "AI 智能拆分")).strip() or "AI 智能拆分"
    updated_entities = list(entities)
    updated_relations = list(relations or [])
    p_lower = p_name.lower()

    def _norm_rel_label(rel_str: str) -> str:
        val = str(rel_str or "").strip()
        if val in ("正作用", "负作用", "相关", "包含"):
            return val
        vl = val.lower()
        if any(k in vl for k in ("负作用", "抑制", "负调控", "降低", "减少", "negative", "inhibit", "suppress", "downreg")):
            return "负作用"
        if any(k in vl for k in ("正作用", "促进", "激活", "正调控", "升高", "增加", "positive", "activat", "promot", "upreg")):
            return "正作用"
        if any(k in vl for k in ("包含", "组成", "属于", "contain", "includ", "part of")):
            return "包含"
        if any(k in vl for k in ("相关", "关联", "associat", "correlat", "related")):
            return "相关"
        return val

    incident_indices = []
    incident_by_pair = collections.defaultdict(list)
    for idx, rel in enumerate(updated_relations):
        if not isinstance(rel, dict):
            continue
        s = str(rel.get("source", "")).strip()
        t = str(rel.get("target", "")).strip()
        r = str(rel.get("relation", "")).strip()
        if s.lower() == p_lower or t.lower() == p_lower:
            incident_indices.append(idx)
            incident_by_pair[(s.lower(), t.lower())].append((idx, r))

    def _resolve_claimed_edge_indices(ed_dict, child_names_lower):
        es = str(ed_dict.get("source", "")).strip()
        et = str(ed_dict.get("target", "")).strip()
        er_raw = str(ed_dict.get("relation", "")).strip()
        if not es or not et:
            return []

        es_l, et_l = es.lower(), et.lower()
        if es_l in child_names_lower:
            es_l = p_lower
        if et_l in child_names_lower:
            et_l = p_lower
        if es_l != p_lower and et_l != p_lower:
            return []

        pair_cands = incident_by_pair.get((es_l, et_l), [])
        if not pair_cands:
            return []

        exact = [idx for idx, r in pair_cands if r == er_raw]
        if exact:
            return exact

        er_norm = _norm_rel_label(er_raw)
        if er_norm:
            norm_hits = [idx for idx, r in pair_cands if _norm_rel_label(r) == er_norm]
            if norm_hits:
                return norm_hits

        if len(pair_cands) == 1:
            return [pair_cands[0][0]]

        return []

    valid_splits = []
    for sp in splits:
        if not isinstance(sp, dict):
            continue
        raw_name = str(sp.get("standard_name", "")).strip()
        if not raw_name or raw_name.lower() == p_lower:
            continue
        sanitized = BioBrainAgent._sanitize_entity_dict([{"standard_name": raw_name, "aliases": sp.get("aliases", [])}])
        if not sanitized:
            continue
        c_name = sanitized[0]["standard_name"]
        c_aliases = sanitized[0]["aliases"]
        if c_name.lower() == p_lower:
            continue

        child_names_lower = {raw_name.lower(), c_name.lower()}
        matched_indices = set()
        unmatched_specs = []
        for ed in sp.get("edges", []) or []:
            if not isinstance(ed, dict):
                continue
            hits = _resolve_claimed_edge_indices(ed, child_names_lower)
            if hits:
                matched_indices.update(hits)
            else:
                unmatched_specs.append(ed)

        if unmatched_specs:
            print(
                f"   ⚠️ [STATE SPLIT] 子节点 '{c_name}' 有 {len(unmatched_specs)} 条认领边未能匹配母节点 '{p_name}' 的现有边: "
                f"{unmatched_specs}"
            )

        if not matched_indices:
            print(f"   ⚠️ [STATE SPLIT] 子节点 '{c_name}' 匹配到 0 条真实边，跳过创建以避免产生空节点")
            continue
        valid_splits.append((c_name, c_aliases, matched_indices))

    if not valid_splits:
        print(
            f"   ⚠️ [STATE SPLIT] 母节点 '{p_name}' 的所有拆分项均未匹配到现有边（共 {len(incident_indices)} 条相连边），未执行改动"
        )
        return entities, relations

    created_children = []
    for c_name, c_aliases, _ in valid_splits:
        if c_name not in ent_map:
            new_ent = {
                "standard_name": c_name,
                "aliases": [a for a in c_aliases if a.lower() != c_name.lower()],
                "doc_source": parent_doc
            }
            updated_entities.append(new_ent)
            ent_map[c_name] = new_ent
            created_children.append(c_name)
        else:
            ex_aliases = ent_map[c_name].setdefault("aliases", [])
            for a in c_aliases:
                if a not in ex_aliases and a.lower() != c_name.lower():
                    ex_aliases.append(a)

    final_rels = []
    moved_count = 0
    kept_parent_count = 0
    for idx, rel in enumerate(updated_relations):
        if not isinstance(rel, dict):
            continue
        s = str(rel.get("source", "")).strip()
        t = str(rel.get("target", "")).strip()
        if s.lower() != p_lower and t.lower() != p_lower:
            final_rels.append(rel)
            continue

        targets = []
        for c_name, _, matched_set in valid_splits:
            if idx in matched_set and c_name not in targets:
                targets.append(c_name)

        if not targets:
            final_rels.append(rel)
            kept_parent_count += 1
        else:
            moved_count += 1
            for c_name in targets:
                cloned = copy.deepcopy(rel)
                if s.lower() == p_lower:
                    cloned["source"] = c_name
                if t.lower() == p_lower:
                    cloned["target"] = c_name
                if cloned.get("source") != cloned.get("target"):
                    final_rels.append(cloned)

    split_reason = str(reason or "").strip() or "受控分子状态拆分"
    for c_name, _, _ in valid_splits:
        already = any(
            rr.get("source") == p_name and rr.get("target") == c_name and rr.get("relation") == "包含"
            for rr in final_rels if isinstance(rr, dict)
        )
        if not already:
            final_rels = merge_hierarchy_relation(final_rels, parent=p_name, child=c_name, reason=split_reason)

    final_rels = consolidate_homogeneous_relations(final_rels)
    print(
        f"   🧬 [STATE SPLIT] 拆分 '{p_name}' -> {[c for c, _, _ in valid_splits]} "
        f"(新建 {len(created_children)} 个节点，重定向 {moved_count} 条边，保留 {kept_parent_count} 条母节点边)"
    )
    return updated_entities, final_rels


# =====================================================================
# 2. 系统总调度管道（增量式累加记忆库与抽取流水线）
# =====================================================================
class BioGraphPipeline:
    """文献解析与知识图谱增量构建调度管道，串联视觉转译、实体反思抽取、关系抽提与规范合并。"""

    def __init__(self, api_key, model="tencent/hy3-preview", base_url="https://openrouter.ai/api/v1", reasoning_effort=None):
        self.processor = PDFProcessor()
        # 把前端传进来的 model 继续传给大模型智能体
        self.agent = BioBrainAgent(api_key=api_key, model=model, base_url=base_url, reasoning_effort=reasoning_effort)
        self.visualizer = GraphVisualizer()

        # 全局图谱存储（增量更新的基础）
        self.global_entities = []  # 存储格式：[{"standard_name": "...", "aliases": [...]}]
        self.global_relations = []  # 存储格式：[{"source": "...", "target": "...", "relation": "...", "evidence": "..."}]
        self.last_figure_transcriptions = {}
        self.last_run_metrics = None
        self._grounding_lock = threading.Lock()
        self._grounding_stats = {"recovered": 0, "dropped_ungrounded": 0, "dropped_disabled": 0}

    @staticmethod
    def _canonical_entity_key(name: str) -> str:
        """生成用于实体去重的归一化键（忽略大小写、方括号、空格、连字符与下划线），消除 MTOR/mTOR 与 tau Metless/tau [Metless] 孪生节点。"""
        if not name or not isinstance(name, str):
            return ""
        return re.sub(r'[\[\]\s\-_]+', '', name.strip().lower())

    @staticmethod
    def _build_std_map(entities):
        """
        构建 '名称/归一化键/别名 -> 标准名' 映射表：
        1) 第一遍登记所有实体的 standard_name（精确小写与 canonical key），确保任何别名都无法覆盖或劫持独立实体；
        2) 第二遍登记不冲突的 aliases，且禁止母实体通过别名吸收带 [state] 尾缀的状态词。
        """
        std_map = {}
        if not entities:
            return std_map

        # 第一遍：独立 standard_name 具有最高优先级
        for e in entities:
            if not isinstance(e, dict):
                continue
            s_name = str(e.get("standard_name", "")).strip()
            if s_name:
                std_map[s_name.lower()] = s_name
                c_key = BioGraphPipeline._canonical_entity_key(s_name)
                if c_key and c_key not in std_map:
                    std_map[c_key] = s_name

        # 第二遍：仅写入不与任何 standard_name 冲突的别名
        for e in entities:
            if not isinstance(e, dict):
                continue
            s_name = str(e.get("standard_name", "")).strip()
            if not s_name:
                continue
            _, s_state = BioBrainAgent.parse_entity_state_suffix(s_name)
            for a in e.get("aliases", []):
                if not a:
                    continue
                a_clean = str(a).strip()
                a_low = a_clean.lower()
                if not a_low or a_low in std_map:
                    continue
                # 若当前实体是不带尾缀的母实体，绝不允许其别名映射吃掉带 [state] 尾缀的状态表达
                _, a_state = BioBrainAgent.parse_entity_state_suffix(a_clean)
                if not s_state and a_state:
                    continue
                std_map[a_low] = s_name
                a_ckey = BioGraphPipeline._canonical_entity_key(a_clean)
                if a_ckey and a_ckey not in std_map:
                    std_map[a_ckey] = s_name

        return std_map

    @staticmethod
    def _prune_conflicting_aliases(entities):
        """
        清理跨切块汇总产生的冲突别名（保留每个节点自己不冲突的同义别名）：
        - 若某别名已经是其他独立实体的 standard_name，从当前实体 aliases 中移除；
        - 若当前实体是不带 [state] 尾缀的母实体，移除混入其 aliases 的带 [state] 尾缀词。
        """
        if not entities:
            return
        std_names_lower = {
            str(e.get("standard_name", "")).strip().lower()
            for e in entities
            if isinstance(e, dict) and str(e.get("standard_name", "")).strip()
        }
        for e in entities:
            if not isinstance(e, dict):
                continue
            s_name = str(e.get("standard_name", "")).strip()
            s_low = s_name.lower()
            _, s_state = BioBrainAgent.parse_entity_state_suffix(s_name)
            raw_aliases = e.get("aliases", [])
            if not isinstance(raw_aliases, list):
                continue
            cleaned = []
            seen = set()
            for a in raw_aliases:
                if not isinstance(a, str):
                    continue
                a_clean = a.strip()
                a_low = a_clean.lower()
                if not a_low or a_low == s_low or a_low in seen:
                    continue
                # 已作为独立实体存在 -> 不允许留在其他实体 aliases 中
                if a_low in std_names_lower:
                    continue
                # 母实体不允许吞并带 [state] 尾缀的别名
                _, a_state = BioBrainAgent.parse_entity_state_suffix(a_clean)
                if not s_state and a_state:
                    continue
                seen.add(a_low)
                cleaned.append(a_clean)
            e["aliases"] = cleaned

    def _merge_entities(self, new_entities):
        """将新抽取的实体，合并到全局实体库中（按 canonical key 合并孪生节点，优先保留带 [state] 格式规范名）"""
        if not new_entities:
            return
        for new_ent in new_entities:
            if not isinstance(new_ent, dict):
                continue
            name = str(new_ent.get("standard_name", "")).strip()
            if not name:
                continue
            aliases = new_ent.get("aliases", [])
            if not isinstance(aliases, list):
                aliases = [aliases] if aliases else []

            new_ckey = self._canonical_entity_key(name)
            # 先精确匹配，再按 canonical key 匹配（消除 MTOR/mTOR、tau Metless/tau [Metless]）
            match = next((e for e in self.global_entities if str(e.get("standard_name", "")).strip() == name), None)
            if not match and new_ckey:
                match = next(
                    (e for e in self.global_entities if self._canonical_entity_key(e.get("standard_name", "")) == new_ckey),
                    None
                )
            if match:
                existing_name = str(match.get("standard_name", "")).strip()
                _, existing_state = BioBrainAgent.parse_entity_state_suffix(existing_name)
                _, new_state = BioBrainAgent.parse_entity_state_suffix(name)
                existing_aliases = match.get("aliases", [])
                if not isinstance(existing_aliases, list):
                    existing_aliases = [existing_aliases] if existing_aliases else []
                merged_aliases = list(dict.fromkeys(existing_aliases + aliases))
                # 若新名称带规范 [state] 尾缀而旧名称不带，升级标准名并保留旧名进 aliases
                if new_state and not existing_state:
                    if existing_name and existing_name not in merged_aliases:
                        merged_aliases.append(existing_name)
                    match["standard_name"] = name
                    active_name = name
                else:
                    if name != existing_name and name not in merged_aliases:
                        merged_aliases.append(name)
                    active_name = existing_name
                match["aliases"] = [a for a in merged_aliases if str(a).strip().lower() != active_name.lower()]
            else:
                # 不存在则新增
                self.global_entities.append(new_ent)

    def _merge_relations(self, new_relations):
        """将新抽取的连线关系，合并到全局关系库中（防止完全重复的边，且强校验两端节点合法性）"""
        if not new_relations:
            return

        # 收集全局已登记的所有合法实体名映射（standard_name 严格优先于 aliases）
        std_map = self._build_std_map(self.global_entities)

        valid_new = []
        for new_rel in new_relations:
            if not isinstance(new_rel, dict):
                continue
            s = new_rel.get("source")
            t = new_rel.get("target")
            r = new_rel.get("relation")
            if not s or not t:
                continue

            s_clean = str(s).strip()
            t_clean = str(t).strip()
            s_std = std_map.get(s_clean.lower()) or std_map.get(self._canonical_entity_key(s_clean))
            t_std = std_map.get(t_clean.lower()) or std_map.get(self._canonical_entity_key(t_clean))

            # 校验两端节点是否已在实体库中登记，未登记者予以拦截
            if not s_std or not t_std:
                print(f"   ⚠️ [关系防线] 拦截非法关系（端点未在实体字典中登记）: '{s}' -> '{t}'")
                continue

            # 规范化端点为全局标准名
            new_rel["source"] = s_std
            new_rel["target"] = t_std

            if s_std == t_std:
                continue

            valid_new.append(new_rel)

        # 核心关系规整：执行同种关系去重与对称合并（保留异类机制与相关共存，不预先自动提纯）
        all_relations = self.global_relations + valid_new
        self.global_relations = consolidate_homogeneous_relations(all_relations)

    @staticmethod
    def _is_entity_grounded_in_text(entity_name: str, text: str) -> bool:
        """使用弹性正则检查某个实体名称是否真实存在于文献原文或证据中"""
        if not entity_name or not isinstance(entity_name, str):
            return False
        clean_name = entity_name.strip()
        if len(clean_name) < 2:
            return False

        # 1. 如果是纯英文/数字/常见分子符号代号 (如 TGFBR1, p53, Smad2, CDK-4)
        if re.search(r'^[a-zA-Z0-9_\-\s/+\.\(\)]+$', clean_name):
            core_name = clean_name.strip("()[]{}").strip()
            if len(core_name) < 2:
                return False
            # 采用单词边界匹配 (前后非字母数字)
            pattern = rf"(?<![a-zA-Z0-9]){re.escape(core_name)}(?![a-zA-Z0-9])"
            if re.search(pattern, text, re.IGNORECASE):
                return True
            # 支持常见连字符变体 (如 Smad-2 vs Smad2, NF-kB vs NFkB)
            if "-" in core_name or " " in core_name:
                alt = re.sub(r'[-\s]+', '', core_name)
                alt_pattern = rf"(?<![a-zA-Z0-9]){re.escape(alt)}(?![a-zA-Z0-9])"
                if re.search(alt_pattern, text, re.IGNORECASE):
                    return True
        else:
            # 2. 中文或混合语言：子串包含检索
            if clean_name in text:
                return True

        # 3. 兼容 '母实体 [状态]' 尾缀格式：剥离尾缀后用基础母名再校验一次，避免误杀合法状态节点
        base_name, state_lbl = BioBrainAgent.parse_entity_state_suffix(clean_name)
        if state_lbl and base_name and base_name != clean_name:
            return BioGraphPipeline._is_entity_grounded_in_text(base_name, text)

        return False

    def _ground_and_recover_chunk_hallucinations(self, chunk_text: str, ents: list, rels: list, c_source: str, enabled: bool = True):
        """
        切块结束后的终审拦截与正则文献兜底追溯器：
        - 收集该切块所有关系端点；
        - 坚决剔除任何包含生化动作伪节点（如“磷酸化”、“入核转运”）的关系；
        - 若开启兜底 (enabled=True)：对于未在初选实体字典中登记的端点，在切块原文/证据中执行弹性正则匹配；
          若原文确有其实体，则自动回填创建实体并入 ents（落实为真实节点，消除粉色幻觉！）；
          若原文完全未出现，则判定为模型虚构伪节点，安全剔除该关系；
        - 若关闭兜底 (enabled=False)：直接剔除两端未登记的关系，杜绝粉色孤岛。
        """
        if not rels:
            return ents, []

        std_map = self._build_std_map(ents)

        recovered_entities_count = 0
        dropped_ungrounded_count = 0
        dropped_disabled_count = 0
        valid_relations = []

        for rel in rels:
            if not isinstance(rel, dict):
                continue
            s_raw = str(rel.get("source", "")).strip()
            t_raw = str(rel.get("target", "")).strip()
            if not s_raw or not t_raw or s_raw == t_raw:
                continue

            rel_valid = True
            endpoints_to_check = [("source", s_raw), ("target", t_raw)]

            for role, node_name in endpoints_to_check:
                node_lower = node_name.lower()
                node_ckey = self._canonical_entity_key(node_name)
                if node_lower in std_map:
                    # 已登记实体，标准化
                    rel[role] = std_map[node_lower]
                elif node_ckey and node_ckey in std_map:
                    rel[role] = std_map[node_ckey]
                else:
                    # 未登记端点：判断是否开启正则补漏
                    if enabled:
                        evidence = str(rel.get("evidence", ""))
                        search_scope = f"{chunk_text}\n{evidence}"
                        if self._is_entity_grounded_in_text(node_name, search_scope):
                            # 正则回溯命中原文实体，将首轮漏检实体补全回填至实体库
                            print(f"   🔍 [正则兜底命中] 成功在文献中匹配到端点 '{node_name}'，已自动落实为真实实体！")
                            rescued_ent = {
                                "standard_name": node_name,
                                "aliases": [],
                                "category": "文献追溯实体",
                                "doc_source": c_source
                            }
                            ents.append(rescued_ent)
                            std_map[node_lower] = node_name
                            rel[role] = node_name
                            recovered_entities_count += 1
                        else:
                            # 原文与证据均无支撑，判定为模型幻觉并剔除该关系
                            print(f"   🛡️ [幻觉终审拦截] 端点 '{node_name}' 未在文献原文中找到任何文字支撑，已安全剔除虚构关系: '{s_raw}' -> '{t_raw}'")
                            dropped_ungrounded_count += 1
                            rel_valid = False
                            break
                    else:
                        # 补漏关闭：严格丢弃未登记端点
                        print(f"   ⚠️ [未登记端点拦截] 端点 '{node_name}' 未在实体库中登记 (补漏开关已关闭)，已剔除该关系: '{s_raw}' -> '{t_raw}'")
                        dropped_disabled_count += 1
                        rel_valid = False
                        break

            if rel_valid:
                valid_relations.append(rel)

        if recovered_entities_count > 0:
            print(f"   🧬 [切块汇总] 本切块通过正则文献兜底成功抢救落实了 {recovered_entities_count} 个漏检实体！")

        with self._grounding_lock:
            self._grounding_stats["recovered"] += recovered_entities_count
            self._grounding_stats["dropped_ungrounded"] += dropped_ungrounded_count
            self._grounding_stats["dropped_disabled"] += dropped_disabled_count

        return ents, valid_relations

    def run(self, pdf_path, start_page=0, end_page=None, is_summary_only=False,use_reflection=True,source_name="未知文献",entity_lang="关闭 (保持原文语言)",output_lang="zh",progress_callback=None,concurrency=4,vision_strategy="off",vision_keyword="",vision_model=None,enable_relation_grounding=True,enable_abstract_entities=False,enable_concept_synthesis=False,enable_state_splitting=False,enable_post_reflection=False,enable_edge_conditions=True):
        """执行单篇 PDF 文献的全流程解析，返回抽取并规范化后的全局实体与关系列表。"""
        print("🚀 [Pipeline] 启动全自动化生物知识图谱构建系统...")
        run_t0 = time.perf_counter()
        self.last_run_metrics = None
        step2_5a_deduped = 0
        with self._grounding_lock:
            self._grounding_stats = {"recovered": 0, "dropped_ungrounded": 0, "dropped_disabled": 0}
        if hasattr(self.agent, "reset_metrics"):
            self.agent.reset_metrics()

        current_source = os.path.basename(pdf_path)

        print(f"📌 [Pipeline] 当前处理文献来源已锁定: {current_source}")

        def report_progress(current_step, total_steps, msg):
            if progress_callback:
                progress_callback(current_step, total_steps, msg)

        is_en = "en" in output_lang.lower()

        # 前置视觉转译流水线 (Upfront Vision Transcription)
        vision_chunks = []
        vision_chunk_sources = []
        self.last_figure_transcriptions = {}
        clean_v_kw = str(vision_keyword or "").strip()
        if vision_strategy == "match" and not clean_v_kw:
            print("ℹ️ [Pipeline] 机制图精准匹配模式未填写关键词，已跳过视觉嗅探。")
        elif vision_strategy in ("match", "all"):
            print(f"👁️ [Pipeline] 启动机制图前置视觉转译 (策略: {vision_strategy}, 关键词: '{clean_v_kw}')...")
            msg_vision_init = (
                f"📷 [Vision] Sniffing figures in pages {start_page + 1} to {end_page}..."
                if is_en else
                f"📷 [视觉解析] 正在检索第 {start_page + 1} 到 {end_page} 页的候选机制图..."
            )
            report_progress(0.02, 1.0, msg_vision_init)

            figures = self.processor.extract_figures(
                pdf_path,
                start_page=start_page,
                end_page=end_page,
                mode=vision_strategy,
                keyword=clean_v_kw
            )

            if figures:
                total_figs = len(figures)
                msg_fig_found = (
                    f"📷 [Vision] Found {total_figs} candidate figure(s). Transcribing mechanism text in parallel..."
                    if is_en else
                    f"📷 [视觉解析] 命中 {total_figs} 张目标插图，正在并发调用视觉模型转译为学术机制文本..."
                )
                report_progress(0.04, 1.0, msg_fig_found)

                # 并发转译机制图，使用线程池提升吞吐，同时保持装配结果严格有序
                v_worker_count = max(1, min(int(concurrency), total_figs, 6))
                print(f"⚡ [Vision] 启动机制图并行视觉转译 (候选插图数={total_figs}, 并发线程数={v_worker_count})...")

                trans_results = [None] * total_figs

                def _transcribe_worker(f_idx, fig):
                    fig_label = fig.get("label", f"Fig_{f_idx+1}")
                    fig_caption = fig.get("caption", "")
                    fig_page = fig.get("page", start_page + 1)
                    try:
                        text_trans = self.agent.transcribe_figure_to_text(
                            image_bytes=fig["image_bytes"],
                            image_ext=fig.get("ext", "png"),
                            caption=fig_caption,
                            vision_model=vision_model,
                            output_lang=output_lang,
                            enable_state_splitting=enable_state_splitting
                        )
                        return f_idx, fig_label, fig_page, fig_caption, text_trans
                    except Exception as e:
                        print(f"⚠️ [Vision] 图 {fig_label} (P.{fig_page}) 并发转译遇到异常: {e}")
                        return f_idx, fig_label, fig_page, fig_caption, ""

                completed_figs = 0
                with concurrent.futures.ThreadPoolExecutor(max_workers=v_worker_count) as v_executor:
                    v_futures = {
                        v_executor.submit(_transcribe_worker, idx, fig): idx
                        for idx, fig in enumerate(figures)
                    }
                    for fut in concurrent.futures.as_completed(v_futures):
                        f_idx, fig_label, fig_page, fig_caption, text_trans = fut.result()
                        trans_results[f_idx] = (fig_label, fig_page, fig_caption, text_trans)
                        completed_figs += 1
                        v_progress = 0.04 + (completed_figs / total_figs) * 0.06
                        p_msg = (
                            f"📷 [Vision] Transcribed {completed_figs}/{total_figs} figure(s) ({fig_label})..."
                            if is_en else
                            f"📷 [视觉解析] 已完成 {completed_figs}/{total_figs} 张机制图转译 ({fig_label})..."
                        )
                        report_progress(v_progress, 1.0, p_msg)

                # 按原图顺序组装机制文本 Chunk，确保上下文时序确定性
                for res in trans_results:
                    if not res:
                        continue
                    fig_label, fig_page, fig_caption, text_transcription = res
                    if text_transcription and text_transcription.strip():
                        # 组装为带学术元数据的机制文本 Chunk，融入后续两阶段实体与关系抽取流
                        v_chunk = (
                            f"【文献机制通路图解析 / Visual Figure: {fig_label} (P.{fig_page})】\n"
                            f"图注说明: {fig_caption}\n"
                            f"分子调控机制与级联拓扑:\n{text_transcription}"
                        )
                        vision_chunks.append(v_chunk)
                        fig_tag = f"{source_name} [Figure: {fig_label} (P.{fig_page})]"
                        vision_chunk_sources.append(fig_tag)
                        self.last_figure_transcriptions[fig_tag] = {
                            "source_name": source_name,
                            "figure_label": fig_label,
                            "page": fig_page,
                            "caption": fig_caption,
                            "transcription": text_transcription
                        }
            else:
                if vision_strategy == "match" and vision_keyword:
                    print(f"ℹ️ [Pipeline] 未在选定页码中匹配到关键词 '{vision_keyword}' 的关联插图。")

        # 模式一：仅摘要模式 (正则捕获 + 大模型全量兜底)
        if is_summary_only:
            # start_page 在前端传过来时减了1，这里加1是为了人类阅读直观
            print(f"⚡ 开启摘要模式，仅在第 {start_page + 1} 到 {end_page} 页中寻找摘要...")
            msg_init = f"⚡ [Init] Regex scanning pages {start_page + 1} to {end_page}..." if is_en else f"⚡ [初始化] 开启摘要模式，正在正则扫描第 {start_page + 1} 到 {end_page}..."
            report_progress(0.1, 1.0, msg_init)

            # 注意：这里的 raw_text 已经严格限制在了用户选定的页码范围内！
            raw_text = self.processor.get_raw_text(pdf_path, start_page, end_page)
            final_text = ""

            # 1. 第一道防线：正则捕获
            abstract_text = self.processor.extract_abstract_regex(raw_text)

            if abstract_text:
                print(f"🔍 正则成功捕获疑似摘要 (长度: {len(abstract_text)})，请求大模型质检...")
                msg_verify = "🔍 [Verifying] Regex caught potential abstract, requesting LLM content check..." if is_en else "🔍 [质检中] 正则捕获疑似摘要，请求大模型进行内容质检..."
                report_progress(0.12, 1.0, msg_verify)
                verified = self.agent.verify_and_clean_abstract(abstract_text)
                if "[NOT_ABSTRACT]" not in verified:
                    final_text = verified
                    print("✅ 质检通过，已获取高纯度摘要！")
                else:
                    print("⚠️ 大模型认为正则提取的不是有效摘要。")

            # 2. 终极兜底：让大模型在选定的页码文本 (raw_text) 中硬找
            if not final_text:
                print("⚠️ 启动大模型全量兜底搜索 (范围仅限选定页码)...")
                msg_fallback = "⚠️ [Fallback] Starting full LLM search for abstract block..." if is_en else "⚠️ [兜底搜索] 启动大模型全量兜底寻找摘要区块..."
                report_progress(0.14, 1.0, msg_fallback)
                fallback_result = self.agent.fallback_extract_abstract(raw_text)
                if "[NOT_ABSTRACT]" not in fallback_result:
                    final_text = fallback_result
                    print("✅ 兜底成功，大模型已捕获摘要！")
                else:
                    # 如果这几页里真没摘要，检查是否有视觉块
                    if not vision_chunks:
                        raise Exception("❌ 无法在指定页码中找到摘要内容，请尝试扩大页码范围，或关闭摘要模式。")
                    else:
                        print("⚠️ 未找到纯文本摘要，但捕获了机制图转译文本，将以机制图为主进行构建。")

            text_chunks = [final_text] if final_text else []

        # 模式二：全文解析模式 (滑动窗口分块)
        else:
            print(f"🐢 开启普通全文分块模式 (第 {start_page + 1} 到 {end_page} 页)...")
            text_chunks = self.processor.extract_chunks(pdf_path, start_page, end_page)

        # 融合视觉转译块与文本块，构建统一分析输入流
        chunks = vision_chunks + text_chunks
        chunk_sources = vision_chunk_sources + [source_name] * len(text_chunks)
        total_chunks = len(chunks)

        if not chunks:
            return self.global_entities, self.global_relations

        # 切块级局部闭环提取流水线：每个切块独立抽取本地实体并仅基于本地实体推演关系，避免跨切块全局字典污染引发幻觉
        default_reason = "No detailed explanation" if is_en else "无详细解释"
        source_prefix = "Source" if is_en else "源自"
        worker_count = max(1, min(int(concurrency), total_chunks))

        def _process_single_chunk(idx, chunk_text, c_source):
            """单个切块的自给自足闭环处理函数"""
            try:
                # 1. 块内精准实体提取与反思
                ents = self.agent.extract_entities_with_reflection(
                    chunk_text,
                    use_reflection=use_reflection,
                    entity_lang=entity_lang,
                    enable_abstract_entities=enable_abstract_entities,
                    enable_concept_synthesis=enable_concept_synthesis,
                    enable_state_splitting=enable_state_splitting
                )
                if not isinstance(ents, list):
                    ents = []

                for ent in ents:
                    if isinstance(ent, dict):
                        ent["doc_source"] = c_source

                # 2. 紧扣当前切块本地实体的闭环关系抽取 (绝无跨切块全局无关大字典污染！)
                rels = []
                if ents:
                    rels = self.agent.extract_relations(
                        chunk_text,
                        ents,
                        enable_state_splitting=enable_state_splitting,
                        enable_edge_conditions=enable_edge_conditions
                    )
                    if not isinstance(rels, list):
                        rels = []

                    source_tag = c_source if c_source != source_name else current_source
                    for rel in rels:
                        if isinstance(rel, dict):
                            rel["doc_source"] = c_source
                            original_reason = rel.get("reason", default_reason)
                            rel["reason"] = f"{original_reason} [{source_prefix}: {source_tag}]"

                # 3. 切块结束后的终审拦截与正则文献兜底追溯落实
                ents, rels = self._ground_and_recover_chunk_hallucinations(
                    chunk_text=chunk_text,
                    ents=ents,
                    rels=rels,
                    c_source=c_source,
                    enabled=enable_relation_grounding
                )

                return idx, ents, rels, None
            except Exception as exc:
                return idx, [], [], exc

        raw_chunk_results = [([], []) for _ in range(total_chunks)]

        if total_chunks == 1 or worker_count == 1:
            # 单块或串行模式：直观顺畅推进
            for idx in range(total_chunks):
                chunk = chunks[idx]
                c_source = chunk_sources[idx]
                msg = (
                    f"🧠 [Chunk {idx + 1}/{total_chunks}] Extracting local entities & relations..."
                    if is_en else
                    f"🧠 [文本切块 {idx + 1}/{total_chunks}] 正在闭环推演局部实体与调控关系..."
                )
                report_progress(0.2 + 0.7 * (idx / total_chunks), 1.0, msg)
                _, ents, rels, err = _process_single_chunk(idx, chunk, c_source)
                if err:
                    print(f"⚠️ [Chunk {idx + 1}] 处理遇到异常 (已跳过): {err}")
                raw_chunk_results[idx] = (ents, rels)
        else:
            # 多切块并发模式：每个 Worker 独立走完本地切块的实体+关系闭环，无两阶段屏障阻塞！
            print(f"🚀 [Pipeline 并发引擎] 启动切块局部闭环并发流水线: 切块总数={total_chunks}, 并发线程数={worker_count}")
            completed_chunks = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = {
                    executor.submit(_process_single_chunk, i, chunks[i], chunk_sources[i]): i
                    for i in range(total_chunks)
                }
                for fut in concurrent.futures.as_completed(futures):
                    idx, ents, rels, err = fut.result()
                    if err:
                        print(f"⚠️ [Chunk {idx + 1}] 并发处理遇到异常 (已跳过): {err}")
                    raw_chunk_results[idx] = (ents, rels)
                    completed_chunks += 1

                    progress = 0.15 + 0.80 * (completed_chunks / total_chunks)
                    msg = (
                        f"⚡ [Progress {completed_chunks}/{total_chunks}] Chunk {idx + 1} analyzed..."
                        if is_en else
                        f"⚡ [并发进度 {completed_chunks}/{total_chunks}] 切块 {idx + 1} 分析完成..."
                    )
                    report_progress(progress, 1.0, msg)

        # 汇总阶段：先合并全部切块实体并清理冲突别名，再统一归并关系（避免先回切块的别名吞噬后回切块的独立实体）
        for idx in range(total_chunks):
            ents, _ = raw_chunk_results[idx]
            self._merge_entities(ents)

        self._prune_conflicting_aliases(self.global_entities)

        # Step 2.5a：可选同篇异名分身轻量去重（并发切块互补，零全文 Token）
        intra_dedup_map = {}
        if enable_post_reflection and len(self.global_entities) >= 2:
            raw_map = self.agent.deduplicate_entities_intra_doc(
                self.global_entities, enable_state_splitting=enable_state_splitting
            )
            if raw_map:
                # 链式归一化映射 A->B->C => A->C（带防环保护）
                for k in list(raw_map.keys()):
                    cur = raw_map[k]
                    visited = {k}
                    while cur in raw_map and cur not in visited:
                        visited.add(cur)
                        cur = raw_map[cur]
                    if cur != k:
                        intra_dedup_map[k] = cur

                # 合并实体并保留各自不冲突别名与来源
                ent_by_name = {
                    str(e.get("standard_name", "")).strip(): e
                    for e in self.global_entities if isinstance(e, dict)
                }
                removed_names = set()
                for old_name, keep_name in intra_dedup_map.items():
                    old_ent = ent_by_name.get(old_name)
                    keep_ent = ent_by_name.get(keep_name)
                    if not old_ent or not keep_ent or old_name == keep_name:
                        continue
                    k_aliases = keep_ent.setdefault("aliases", [])
                    if old_name not in k_aliases:
                        k_aliases.append(old_name)
                    for a in old_ent.get("aliases", []):
                        if a and a != keep_name and a not in k_aliases:
                            k_aliases.append(a)
                    old_ds = str(old_ent.get("doc_source", "")).strip()
                    keep_ds = str(keep_ent.get("doc_source", "")).strip()
                    if old_ds and old_ds not in keep_ds:
                        keep_ent["doc_source"] = f"{keep_ds} | {old_ds}" if keep_ds else old_ds
                    removed_names.add(old_name)

                if removed_names:
                    step2_5a_deduped = len(removed_names)
                    self.global_entities = [
                        e for e in self.global_entities
                        if str(e.get("standard_name", "")).strip() not in removed_names
                    ]
                    self._prune_conflicting_aliases(self.global_entities)
                    print(f"    ✅ [Step 2.5a] 已合并 {len(removed_names)} 个同篇重复分身实体。")

        for idx in range(total_chunks):
            _, rels = raw_chunk_results[idx]
            if intra_dedup_map and rels:
                for rel in rels:
                    if isinstance(rel, dict):
                        s_v = str(rel.get("source", "")).strip()
                        t_v = str(rel.get("target", "")).strip()
                        if s_v in intra_dedup_map:
                            rel["source"] = intra_dedup_map[s_v]
                        if t_v in intra_dedup_map:
                            rel["target"] = intra_dedup_map[t_v]
            self._merge_relations(rels)

        if enable_state_splitting:
            self.global_entities, self.global_relations = ensure_state_hierarchy_relations(
                self.global_entities, self.global_relations
            )

        # Step 2.5b：可选关系证据核验反思（仅对照自带 evidence 原句）
        if enable_post_reflection and self.global_relations:
            self.global_relations = self.agent.verify_relations_with_reflection(
                self.global_relations, valid_entities=self.global_entities
            )
            self.global_relations = consolidate_homogeneous_relations(self.global_relations)

        print(f"\n📊 [Pipeline] 分析完毕！全局共捕获 {len(self.global_entities)} 个标准实体，{len(self.global_relations)} 条调控关系。")

        elapsed_sec = round(time.perf_counter() - run_t0, 3)
        agent_snap = self.agent.get_metrics_snapshot() if hasattr(self.agent, "get_metrics_snapshot") else {}
        refl = dict(agent_snap.get("reflection", {}))
        refl["step2_5a_deduped"] = step2_5a_deduped
        with self._grounding_lock:
            g_snap = dict(self._grounding_stats)
        tok_snap = dict(agent_snap.get("tokens", {}))
        est_calls = tok_snap.pop("estimated_calls", 0)
        tok_snap["estimated"] = bool(est_calls > 0)
        tok_snap["estimated_calls"] = est_calls
        metrics_payload = {
            "model": getattr(self.agent, "model", ""),
            "reasoning_effort": getattr(self.agent, "reasoning_effort", None) or getattr(self.agent, "default_reasoning_effort", "auto"),
            "source": source_name,
            "page_range": [start_page + 1, end_page],
            "concurrency": concurrency,
            "elapsed_sec": elapsed_sec,
            "switches": {
                "is_summary_only": bool(is_summary_only),
                "use_reflection": bool(use_reflection),
                "vision_strategy": vision_strategy,
                "enable_relation_grounding": bool(enable_relation_grounding),
                "enable_abstract_entities": bool(enable_abstract_entities),
                "enable_concept_synthesis": bool(enable_concept_synthesis),
                "enable_state_splitting": bool(enable_state_splitting),
                "enable_post_reflection": bool(enable_post_reflection),
                "enable_edge_conditions": bool(enable_edge_conditions),
            },
            "llm_calls": agent_snap.get("llm_calls", {}),
            "tokens": tok_snap,
            "reflection": refl,
            "grounding": g_snap,
            "output": {
                "entities": len(self.global_entities),
                "relations": len(self.global_relations),
                "figures_transcribed": len(self.last_figure_transcriptions),
            },
        }
        self.last_run_metrics = metrics_payload
        write_metrics_json("pipeline", metrics_payload, label=source_name)

        msg_done = (
            f"✨ Analysis complete! Caught {len(self.global_entities)} entities, {len(self.global_relations)} relations."
            if is_en else
            f"✨ 分析完毕！本轮共捕获 {len(self.global_entities)} 个实体，{len(self.global_relations)} 条关系。"
        )
        report_progress(1.0, 1.0, msg_done)
        return self.global_entities, self.global_relations


# =====================================================================
# 3. 图谱挖掘引擎：在已有知识图谱中搜索拓扑路径
# =====================================================================
class GraphMiner:
    """图谱拓扑路径挖掘器，用于在已有生物调控网络中检索两节点间的潜在机制通路。"""

    @staticmethod
    def find_paths(relations, start_node, end_node, max_depth=4, exclude_shortcuts=True):
        """
        无向图 BFS（广度优先搜索）算法：寻找两个节点之间的所有路径
        :param relations: 全局关系字典列表
        :param start_node: 起点名称
        :param end_node: 终点名称
        :param max_depth: 最大搜索深度
        :param exclude_shortcuts: 是否屏蔽被洗树功能降级的捷径边（默认 True，迫使算法寻找深层机制路径）
        :return: list of paths
        """
        # 1. 构建双向邻接表 (Adjacency List)
        adj = collections.defaultdict(list)
        for rel in relations:
            # 屏蔽已被标记为捷径的边，确保仅沿实质机制路径搜索
            if exclude_shortcuts and rel.get("is_shortcut", False):
                continue

            src = rel.get("source", "").strip()
            tgt = rel.get("target", "").strip()
            if not src or not tgt:
                continue

            # 正向边
            adj[src].append((tgt, rel))
            # 反向边 (无向化处理)
            adj[tgt].append((src, rel))

        # 2. 广度优先搜索 (BFS) 寻找所有路径
        queue = collections.deque([(start_node, [], {start_node})])
        valid_paths = []

        while queue:
            current, path, visited = queue.popleft()

            # 触达终点，保存路径
            if current == end_node and len(path) > 0:
                valid_paths.append(path)
                continue

            # 超过最大步数限制，不再往下钻取
            if len(path) >= max_depth:
                continue

            # 遍历当前节点的所有邻居
            for neighbor, edge in adj[current]:
                if neighbor not in visited:
                    new_visited = set(visited)
                    new_visited.add(neighbor)
                    new_path = list(path)
                    new_path.append(edge)

                    queue.append((neighbor, new_path, new_visited))

        # 3. 按路径长度（步数）从小到大排序返回
        valid_paths.sort(key=len)
        return valid_paths

# 本地直接运行示例入口
if __name__ == "__main__":
    MY_API_KEY = ""
    PDF_FILE = "sample_paper.pdf"  # 请确保这个文件存在

    if os.path.exists(PDF_FILE):
        pipeline = BioGraphPipeline(api_key=MY_API_KEY)
        pipeline.run(PDF_FILE)
    else:
        print(f"❌ 错误：未能在当前目录下找到测试文件 '{PDF_FILE}'，请放置一个PDF并重命名后再试。")