"""Unit tests for offline CLI tools: CLI/score_biokg.py, CLI/analyze_scaling.py, and CLI/run_benchmark.py.

Pure synthetic fixtures in a temporary directory; zero LLM calls, zero network,
and zero dependency on real projects/ or .eval_logs/.
"""

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from CLI import analyze_scaling, run_benchmark, score_biokg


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


class TestRunBenchmark(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="biograph_bench_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_discover_papers_natural_sort_and_txt_adapter(self):
        pdir = self.tmp / "papers"
        pdir.mkdir()
        for nm in ("paper10.txt", "paper2.txt", "paper1.txt", "ignore.md"):
            (pdir / nm).write_text("Sentence one. " * 120, encoding="utf-8")
        found = run_benchmark.discover_papers(str(pdir), [])
        self.assertEqual([Path(p).name for p in found], ["paper1.txt", "paper2.txt", "paper10.txt"])
        chunks = run_benchmark._TxtProcessorAdapter(chunk_size=300, overlap=50).extract_chunks(found[0])
        self.assertGreater(len(chunks), 2)
        self.assertEqual(run_benchmark._TxtProcessorAdapter().extract_figures(found[0]), [])

    def test_clean_orphans_and_apply_pruning_with_anti_loss_guards(self):
        ents = [
            {"standard_name": "A"}, {"standard_name": "B"}, {"standard_name": "ORPHAN"},
            {"standard_name": "A_dup"},
        ]
        rels = [
            {"source": "A", "target": "B", "relation": "正作用", "evidence": "pos", "doc_source": "p1", "weight": 1},
            {"source": "A", "target": "B", "relation": "相关", "evidence": "coarse", "doc_source": "p2", "weight": 1},
            {"source": "A_dup", "target": "B", "relation": "正作用", "evidence": "dup", "doc_source": "p3", "weight": 1},
        ]
        # Protection 1: REMOVE on coarse 相关 when mechanism exists => purified, NOT dropped
        suggestions = [
            {"action": "MERGE", "target_node": "A", "nodes_to_remove": ["A_dup"], "reason": "syn"},
            {"action": "REMOVE", "source": "A", "target": "B", "relation": "相关", "reason": "redundant"},
            {"action": "DOWNGRADE", "source": "A", "target": "B", "relation": "正作用", "reason": "shortcut"},
        ]
        pe, pr, exec_idxs = run_benchmark.apply_pruning_actions(ents, rels, suggestions)
        self.assertEqual(exec_idxs, [0, 2, 1])  # priority order: MERGE(10), DOWNGRADE(40), REMOVE(50)
        self.assertNotIn("A_dup", {e["standard_name"] for e in pe})
        self.assertEqual(len(pr), 1)
        self.assertEqual(pr[0]["relation"], "正作用")
        self.assertEqual(pr[0]["weight"], 3)
        self.assertTrue(pr[0].get("is_shortcut"))

        # Orphan cleaning removes ORPHAN
        cleaned, rem = run_benchmark.clean_orphans(pe, pr)
        self.assertEqual(rem, 1)
        self.assertNotIn("ORPHAN", {e["standard_name"] for e in cleaned})

    def test_scaling_and_matrix_mocked_with_dry_run_and_skip_existing(self):
        pdir = self.tmp / "docs"
        pdir.mkdir()
        (pdir / "doc1.txt").write_text("alpha activates beta.", encoding="utf-8")
        (pdir / "doc2.txt").write_text("beta inhibits gamma.", encoding="utf-8")
        papers = run_benchmark.discover_papers(str(pdir), [])

        calls = {"extract": 0, "align": 0, "prune": 0}

        class FakeAgent:
            def __init__(self, api_key, model, base_url, reasoning_effort=None):
                self.model = model
                self.reasoning_effort = reasoning_effort

            def align_global_entities(self, *args, **kwargs):
                calls["align"] += 1
                return {}

            def diagnose_graph(self, ents, rels, output_lang="zh"):
                calls["prune"] += 1
                return [{"action": "HIERARCHY", "parent": "alpha", "child": "beta", "reason": "demo"}]

        class FakePipeline:
            def __init__(self, api_key, model, base_url, reasoning_effort=None):
                self.agent = FakeAgent(api_key, model, base_url, reasoning_effort)
                self.processor = None
                self.last_figure_transcriptions = {}

            def run(self, path, **kwargs):
                calls["extract"] += 1
                if "doc1" in path:
                    return (
                        [{"standard_name": "alpha", "doc_source": "doc1.txt"}, {"standard_name": "beta", "doc_source": "doc1.txt"}, {"standard_name": "ORPH1", "doc_source": "doc1.txt"}],
                        [{"source": "alpha", "target": "beta", "relation": "正作用", "evidence": "alpha activates beta", "doc_source": "doc1.txt", "weight": 1}],
                    )
                return (
                    [{"standard_name": "beta", "doc_source": "doc2.txt"}, {"standard_name": "gamma", "doc_source": "doc2.txt"}],
                    [{"source": "beta", "target": "gamma", "relation": "负作用", "evidence": "beta inhibits gamma", "doc_source": "doc2.txt", "weight": 1}],
                )

        # Dry run triggers zero LLM/pipeline calls
        out_scale = self.tmp / "scale_out"
        dm = run_benchmark.run_scaling_mode(
            papers=papers, out_dir=out_scale, model="mock/m1", reasoning_effort="low",
            switches={"concurrency": 1}, api_key="", base_url="https://openrouter.ai/api/v1",
            cli_prune_model="mock/pruner", prune_same_model=False, clean_orphans_mode="after",
            prune_actions=None, trace_llm=False, dry_run=True, skip_existing=True, max_steps=None,
            pipeline_factory=FakePipeline, agent_factory=FakeAgent,
        )
        self.assertEqual(calls["extract"], 0)
        self.assertEqual(len(dm["steps"]), 2)

        # Real mocked run
        m1 = run_benchmark.run_scaling_mode(
            papers=papers, out_dir=out_scale, model="mock/m1", reasoning_effort="low",
            switches={"concurrency": 1}, api_key="secret-should-not-leak", base_url="https://openrouter.ai/api/v1",
            cli_prune_model="mock/pruner", prune_same_model=False, clean_orphans_mode="after",
            prune_actions=None, trace_llm=False, dry_run=False, skip_existing=True, max_steps=None,
            pipeline_factory=FakePipeline, agent_factory=FakeAgent,
        )
        self.assertEqual(calls["extract"], 2)
        self.assertEqual(calls["align"], 1)
        self.assertEqual(calls["prune"], 2)
        step1 = json.loads((out_scale / "step_01.biokg").read_text(encoding="utf-8"))
        self.assertNotIn("ORPH1", {e["standard_name"] for e in step1["entities"]})
        extracted_rels = [r for r in step1["relations"] if r["relation"] != "包含"]
        self.assertTrue(extracted_rels and all(r.get("doc_hash", "").startswith("sha256_") for r in extracted_rels))
        self.assertNotIn("secret-should-not-leak", (out_scale / "run_manifest.json").read_text(encoding="utf-8"))

        # Re-run with --skip-existing makes zero additional calls
        calls_before = dict(calls)
        m2 = run_benchmark.run_scaling_mode(
            papers=papers, out_dir=out_scale, model="mock/m1", reasoning_effort="low",
            switches={"concurrency": 1}, api_key="secret-should-not-leak", base_url="https://openrouter.ai/api/v1",
            cli_prune_model="mock/pruner", prune_same_model=False, clean_orphans_mode="after",
            prune_actions=None, trace_llm=False, dry_run=False, skip_existing=True, max_steps=None,
            pipeline_factory=FakePipeline, agent_factory=FakeAgent,
        )
        self.assertEqual(calls, calls_before)
        self.assertTrue(all(s["status"] == "skipped" for s in m2["steps"]))

        # Matrix mode saves raw.biokg, pruned.biokg, project.biokg
        out_mat = self.tmp / "mat_out"
        cfg = {
            "papers": papers[:1],
            "models": [{"label": "m1", "model": "mock/m1", "reasoning_effort": "low"}],
            "switch_sets": [{"name": "base", "switches": {"concurrency": 1}}],
        }
        mm = run_benchmark.run_matrix_mode(
            config=cfg, out_dir=out_mat, papers_override=(), api_key="secret-should-not-leak",
            base_url="https://openrouter.ai/api/v1", cli_prune_model="mock/pruner", prune_same_model=False,
            clean_orphans_mode="both", prune_actions={"HIERARCHY"}, trace_llm=False, dry_run=False,
            skip_existing=True, max_runs=None, pipeline_factory=FakePipeline, agent_factory=FakeAgent,
        )
        run_dir = out_mat / mm["runs"][0]["run_id"]
        self.assertTrue((run_dir / "raw.biokg").exists())
        self.assertTrue((run_dir / "pruned.biokg").exists())
        self.assertTrue((run_dir / "project.biokg").exists())
        self.assertNotIn("secret-should-not-leak", (out_mat / "run_manifest.json").read_text(encoding="utf-8"))

    def test_load_dotenv_if_present(self):
        import os
        env_file = self.tmp / ".env"
        env_file.write_text('# comment\nexport BIOGRAPH_TEST_K1="abc123"\nBIOGRAPH_TEST_K2=xyz\n', encoding="utf-8")
        os.environ.pop("BIOGRAPH_TEST_K1", None)
        os.environ["BIOGRAPH_TEST_K2"] = "already_set"
        try:
            run_benchmark._load_dotenv_if_present(env_file)
            self.assertEqual(os.environ.get("BIOGRAPH_TEST_K1"), "abc123")
            self.assertEqual(os.environ.get("BIOGRAPH_TEST_K2"), "already_set")
        finally:
            os.environ.pop("BIOGRAPH_TEST_K1", None)
            os.environ.pop("BIOGRAPH_TEST_K2", None)


if __name__ == "__main__":
    unittest.main()
