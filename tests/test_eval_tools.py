"""Unit tests for offline eval tools: eval/score_biokg.py and eval/analyze_scaling.py.

Pure synthetic fixtures in a temporary directory; zero LLM calls, zero network,
and zero dependency on real projects/ or .eval_logs/.
"""

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from eval import analyze_scaling, score_biokg


class TestScoreBioKG(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="biograph_score_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_normalization_and_symmetric_related(self):
        self.assertEqual(score_biokg.normalize_text("  Tau\u20131–172 (总结) "), "tau-1-172")
        self.assertEqual(score_biokg.split_raw_and_base("AKT [p–Ser473] (inferred)"), ("akt [p-ser473]", "akt", "p-ser473"))
        self.assertEqual(score_biokg.normalize_relation("inhibit"), "负作用")
        self.assertEqual(score_biokg.normalize_relation("contain"), "包含")

        gold = {
            "benchmark_name": "norm_test",
            "benchmark_type": "synthetic_diagnostic",
            "entities": [
                {"canonical": "A", "aliases": ["alpha"], "is_state": False},
                {"canonical": "B", "aliases": ["beta"], "is_state": False},
                {"canonical": "tau [oligomer]", "aliases": ["tau oligomers"], "is_state": True, "parent": "tau"},
            ],
            "relations": [
                {"source": "A", "target": "B", "relation": "相关", "conditions": ["HEK293"], "evidence_keywords": ["alpha", "beta"]},
                {"source": "A", "target": "tau [oligomer]", "relation": "包含"},
            ],
            "optional_alias_map": {"tau [olig]": "tau [oligomer]"},
        }
        pred = {
            "project_name": "p1",
            "entities": [
                {"standard_name": "alpha", "aliases": []},
                {"standard_name": "B (inferred)", "aliases": []},
                {"standard_name": "tau [olig]", "aliases": []},
            ],
            "relations": [
                # Reversed symmetric relation should still match
                {"source": "B", "target": "alpha", "relation": "related", "conditions": ["hek293 cells"], "evidence": "alpha associates with beta in HEK293 cells", "doc_hash": "h1"},
                {"source": "alpha", "target": "tau [olig]", "relation": "contain", "evidence": "alpha contains tau olig", "doc_hash": "h1"},
            ],
        }
        ev = score_biokg.evaluate_prediction(pred, "p1", gold=gold, source_text_norm="alpha associates with beta in hek293 cells.")
        self.assertEqual(ev["accuracy"]["entity_raw"]["f1"], 1.0)
        self.assertEqual(ev["accuracy"]["all"]["polarity_raw"]["f1"], 1.0)
        self.assertEqual(ev["accuracy"]["non_hierarchy"]["polarity_raw"]["f1"], 1.0)
        self.assertEqual(ev["accuracy"]["non_hierarchy"]["polarity_raw"]["gold"], 1)
        self.assertEqual(ev["accuracy"]["condition_match_rate"], 1.0)
        self.assertEqual(ev["accuracy"]["gold_ev_keyword_hit_rate"], 1.0)
        self.assertEqual(ev["structure"]["source_ev_substring_hit_rate"], 0.5)
        self.assertEqual(ev["structure"]["doc_hash_coverage"], 1.0)

    def test_conflict_pair_raw_vs_base_and_duplicate_state_clusters(self):
        gold = {
            "benchmark_name": "conflict_test",
            "benchmark_type": "synthetic_diagnostic",
            "entities": [
                {"canonical": "CUL5", "aliases": []},
                {"canonical": "tau", "aliases": []},
            ],
            "relations": [
                {"source": "CUL5", "target": "tau", "relation": "负作用", "is_conflict_pair": True},
                {"source": "CUL5", "target": "tau", "relation": "正作用", "is_conflict_pair": True},
            ],
        }
        pred = {
            "project_name": "split_model",
            "entities": [
                {"standard_name": "CUL5", "aliases": []},
                {"standard_name": "tau [soma]", "aliases": []},
                {"standard_name": "tau [neurite]", "aliases": []},
                {"standard_name": "tau [25-kDa fragment]", "aliases": []},
                {"standard_name": "tau [25 kDa fragment]", "aliases": []},
            ],
            "relations": [
                {"source": "CUL5", "target": "tau [soma]", "relation": "负作用", "evidence": "soma"},
                {"source": "CUL5", "target": "tau [neurite]", "relation": "正作用", "evidence": "neurite"},
            ],
        }
        ev = score_biokg.evaluate_prediction(pred, "split_model", gold=gold)
        self.assertEqual(ev["accuracy"]["conflict_pair_recall_raw"], 0.0)
        self.assertEqual(ev["accuracy"]["conflict_pair_recall_base"], 1.0)
        self.assertEqual(ev["structure"]["duplicate_state_clusters"], 1)

    def test_cli_no_gold_consensus_and_log_attachment(self):
        p1 = self.tmp / "p1.biokg"
        p2 = self.tmp / "p2.biokg"
        pr_log = self.tmp / "pruning_1.json"
        mt_log = self.tmp / "pipeline_1.json"
        out_json = self.tmp / "score.json"
        out_csv = self.tmp / "score.csv"

        p1.write_text(json.dumps({
            "project_id": "id1", "project_name": "M1",
            "entities": [{"standard_name": "A"}, {"standard_name": "B"}],
            "relations": [{"source": "A", "target": "B", "relation": "正作用", "evidence": "e1"}],
        }), encoding="utf-8")
        p2.write_text(json.dumps({
            "project_id": "id2", "project_name": "M2",
            "entities": [{"standard_name": "A"}, {"standard_name": "C"}],
            "relations": [{"source": "A", "target": "C", "relation": "负作用", "evidence": "e2"}],
        }), encoding="utf-8")
        pr_log.write_text(json.dumps({
            "kind": "diagnose_graph", "proposal_count": 4, "executed_count": 2, "applied": True,
            "before_counts": {"entities": 2, "relations": 1}, "after_counts": {"entities": 2, "relations": 1},
            "meta": {"project_id": "id1"},
        }), encoding="utf-8")
        mt_log.write_text(json.dumps({
            "model": "mock/m", "elapsed_sec": 1.5,
            "llm_calls": {"total": 3}, "tokens": {"total": 300},
        }), encoding="utf-8")

        rc = score_biokg.main([
            "--pred", str(p1), str(p2),
            "--labels", "M1", "M2",
            "--pruning-log", str(pr_log),
            "--metrics-log", str(mt_log), str(mt_log),
            "--out-json", str(out_json),
            "--out-csv", str(out_csv),
        ])
        self.assertEqual(rc, 0)
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertIsNone(rep["gold_name"])
        self.assertEqual(rep["consensus"]["common_base_entity_count"], 1)
        self.assertEqual(rep["consensus"]["common_exact_triple_count"], 0)
        self.assertEqual(rep["results"][0]["pruning_log"]["executed_count"], 2)
        self.assertTrue(out_csv.exists())


class TestAnalyzeScaling(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="biograph_scale_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_scaling_curve_trace_inference_naive_and_retention(self):
        b_paths = []
        p_logs = []
        papers = []
        for i in (1, 2, 3):
            bp = self.tmp / f"step{i}.biokg"
            ents = [{"standard_name": f"E{k}"} for k in range(1, i + 2)]
            rels = [{"source": "E1", "target": f"E{k}", "relation": "正作用", "doc_source": f"doc{k-1}.pdf"} for k in range(2, i + 2)]
            bp.write_text(json.dumps({"project_name": f"step_{i}", "entities": ents, "relations": rels}), encoding="utf-8")
            b_paths.append(str(bp))

            pl = self.tmp / f"pipeline_0{i}.json"
            pl.write_text(json.dumps({
                "timestamp": f"2026-12-30T10:0{i}:10",
                "elapsed_sec": 10.0,
                "source": f"paper{i}.txt",
                "tokens": {"prompt": 1000, "completion": 200, "total": 1200, "estimated": False},
                "llm_calls": {"total": 2},
            }), encoding="utf-8")
            p_logs.append(str(pl))

            tp = self.tmp / f"paper{i}.txt"
            tp.write_text(("biomedical mechanism paragraph " * 120) + f" doc{i}", encoding="utf-8")
            papers.append(str(tp))

        trace_p = self.tmp / "llm_trace.jsonl"
        trace_lines = [
            {
                "timestamp": "2026-12-30T10:01:05.100",
                "stage": "ask_llm",
                "system_prompt": "请你提取生物实体并输出 standard_name",
                "user_content": "chunk 1",
                "raw_response": "[]",
                "usage": {"prompt": 600, "completion": 100, "total": 700, "estimated": False},
                "ok": True,
            },
            {
                "timestamp": "2026-12-30T10:01:15.200",
                "stage": "ask_llm",
                "system_prompt": "跨文献实体对齐融合器，输出映射表",
                "user_content": "已有主图谱 与 新抽取",
                "raw_response": "{}",
                "usage": {"prompt": 900, "completion": 80, "total": 980, "estimated": False},
                "ok": True,
            },
        ]
        trace_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in trace_lines), encoding="utf-8")

        eg = self.tmp / "early.json"
        eg.write_text(json.dumps({"relations": [{"source": "E1", "target": "E2", "relation": "正作用"}]}), encoding="utf-8")

        out_json = self.tmp / "scaling.json"
        out_csv = self.tmp / "scaling.csv"
        rc = analyze_scaling.main([
            "--biokg-series", *b_paths,
            "--pipeline-logs", *p_logs,
            "--trace-jsonl", str(trace_p),
            "--papers", *papers,
            "--early-gold", str(eg),
            "--out-json", str(out_json),
            "--out-csv", str(out_csv),
        ])
        self.assertEqual(rc, 0)
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertTrue(rep["metadata"]["naive_is_estimated_lower_bound"])
        self.assertEqual(len(rep["steps"]), 3)
        self.assertTrue(rep["trace_by_stage"]["align_global_entities"]["stage_inferred"])
        # Inter-step alignment trace attributed to step 1 without mixing into pipeline_tokens
        self.assertEqual(rep["steps"][0]["alignment_prompt_tokens"], 900)
        self.assertEqual(rep["steps"][0]["biokg_peak_prompt"], 900)
        self.assertEqual(rep["steps"][0]["biokg_cum_tokens"], 1200)
        self.assertEqual(rep["steps"][0]["biokg_cum_tokens_incl_align"], 2180)
        # Early retention stays 1.0 across all steps
        self.assertEqual([s["early_retention"] for s in rep["steps"]], [1.0, 1.0, 1.0])
        # Naive cumulative grows super-linearly (delta_2 > delta_1)
        s0, s1, s2 = rep["steps"]
        d1 = s1["naive_cum_tokens"] - s0["naive_cum_tokens"]
        d2 = s2["naive_cum_tokens"] - s1["naive_cum_tokens"]
        self.assertGreater(d2, d1)
        self.assertGreater(s2["naive_peak_prompt"], s0["naive_peak_prompt"])
        # CSV exported with 3 data rows
        with out_csv.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3)

    def test_infer_trace_stage_matches_real_prompt_headers(self):
        cases = [
            ("你是一个严谨的生物信息学图谱融合专家。\n【现有知识库实体】:\n【新提取的实体】:", "", "align_global_entities"),
            ("你是一个严谨的生物医学知识图谱实体去重专家。以下是从同一篇文献的多个切块并发提取并汇总后的【实体列表】。", "", "dedup_entities_step2_5a"),
            ("你是一个严谨的生物医学知识图谱关系核验专家。严格依据 `evidence` 原句本身检查。", "", "verify_relations_step2_5b"),
            ("审查下方【待检查候选节点】，子节点 standard_name 与 parent_node/splits，edges 含 source/relation", "", "diagnose_state_splits"),
            ("你是一个严谨且果断的生物医学知识图谱清理专家。根据【核心研究方向】输出 risk_level", "", "prune_nodes_by_intent"),
            ("你是一个顶级的生物医药知识图谱架构师。进行图谱洗树，FOLD_SYMMETRIC", "", "diagnose_graph"),
            ("用户将提供一段【原始文献】和一份【初次提取的实体字典】。外科手术级清洗", "", "entity_reflection_step1_5"),
            ("你是一个计算生物学专家。用户将提供【确定的实体字典】，输出 source/target/relation", "", "extract_relations"),
        ]
        for sp, uc, expected in cases:
            stg, inferred = analyze_scaling.infer_trace_stage("ask_llm", sp, uc)
            self.assertEqual(stg, expected, f"Failed for prompt: {sp[:40]}")
            self.assertTrue(inferred)


if __name__ == "__main__":
    unittest.main()
