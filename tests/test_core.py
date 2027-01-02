"""Bio-Graph Agent 无 LLM 依赖核心单元测试集（兼容 pytest 与 python -m unittest）。"""

import copy
import datetime
import json
import os
import shutil
import tempfile
import unittest

import eval_logger
from back_logic import (
    BioGraphPipeline,
    consolidate_homogeneous_relations,
    detect_split_state_candidates,
    ensure_state_hierarchy_relations,
    execute_split_state,
    merge_hierarchy_relation,
    merge_relation_attributes,
    purify_mechanism_relations,
)
from workbench_engine import OntologyManager, RulePreFilter


class TestRulePreFilter(unittest.TestCase):
    def setUp(self):
        mgr = OntologyManager()
        presets = {p.get("id"): p for p in mgr.list_presets()}
        self.ontology = presets.get("universal_biored") or next(iter(presets.values()))

    def test_known_drug_and_enzyme_or_gene(self):
        res_drug = RulePreFilter.classify("imatinib", aliases=[], ontology=self.ontology, language="en")
        self.assertIsNotNone(res_drug)
        self.assertEqual(res_drug.get("round"), 0)

    def test_unknown_term_returns_none(self):
        res = RulePreFilter.classify("zzzxq_nonexistent_token_999", aliases=[], ontology=self.ontology, language="en")
        self.assertIsNone(res)


class TestRelationMergingAndDeduplication(unittest.TestCase):
    def test_merge_relation_attributes_conditions_hash_and_hypothesis_promotion(self):
        target = {
            "source": "A",
            "target": "B",
            "relation": "正作用",
            "evidence": "ev1",
            "doc_source": "p1.pdf",
            "doc_hash": "sha256_aaa",
            "conditions": ["HEK293", "in vitro"],
            "is_hypothesis": True,
            "weight": 1,
        }
        incoming = {
            "source": "A",
            "target": "B",
            "relation": "正作用",
            "evidence": "ev2",
            "doc_source": "p2.pdf",
            "doc_hash": "sha256_bbb",
            "conditions": ["hek293", "iPSC-derived neurons"],
            "is_hypothesis": False,
            "weight": 2,
        }
        merge_relation_attributes(target, incoming)
        self.assertEqual(target["weight"], 3)
        self.assertFalse(target.get("is_hypothesis", False))  # fact promotes hypothesis
        self.assertIn("sha256_aaa", target["doc_hash"])
        self.assertIn("sha256_bbb", target["doc_hash"])
        self.assertIn("p1.pdf", target["doc_source"])
        self.assertIn("p2.pdf", target["doc_source"])
        self.assertEqual(len(target["conditions"]), 3)  # case-insensitive dedup

    def test_consolidate_folds_symmetric_related_and_keeps_polarity_conflict(self):
        rels = [
            {"source": "X", "target": "Y", "relation": "相关", "evidence": "e1", "doc_source": "p1", "weight": 1},
            {"source": "Y", "target": "X", "relation": "相关", "evidence": "e2", "doc_source": "p2", "weight": 2},
            {"source": "CUL5", "target": "tau", "relation": "负作用", "evidence": "iPSC", "conditions": ["iPSC"], "doc_source": "p1", "weight": 1},
            {"source": "CUL5", "target": "tau", "relation": "正作用", "evidence": "SH-SY5Y", "conditions": ["SH-SY5Y"], "doc_source": "p1", "weight": 1},
        ]
        out = consolidate_homogeneous_relations(rels)
        related = [r for r in out if r["relation"] == "相关"]
        self.assertEqual(len(related), 1)
        self.assertEqual(related[0]["weight"], 3)
        cul_tau = [r for r in out if r["source"] == "CUL5" and r["target"] == "tau"]
        self.assertEqual({r["relation"] for r in cul_tau}, {"正作用", "负作用"})

    def test_purify_mechanism_preserves_conditions_and_doc_hash(self):
        rels = [
            {"source": "A", "target": "B", "relation": "负作用", "evidence": "inhibits", "doc_source": "p1", "doc_hash": "h1", "conditions": ["HEK293"], "weight": 1},
            {"source": "A", "target": "B", "relation": "相关", "evidence": "assoc", "doc_source": "p2", "doc_hash": "h2", "conditions": ["neurons"], "weight": 1},
        ]
        out = purify_mechanism_relations(rels)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["relation"], "负作用")
        self.assertEqual(out[0]["weight"], 2)
        self.assertIn("h1", out[0]["doc_hash"])
        self.assertIn("h2", out[0]["doc_hash"])
        self.assertEqual(set(out[0]["conditions"]), {"HEK293", "neurons"})

    def test_merge_hierarchy_resolves_containment_cycle(self):
        rels = [
            {"source": "sub", "target": "parent", "relation": "包含", "evidence": "rev", "doc_source": "p1", "doc_hash": "h1", "weight": 1},
        ]
        out = merge_hierarchy_relation(rels, parent="parent", child="sub", reason="parent covers sub")
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["source"], "parent")
        self.assertEqual(out[0]["target"], "sub")
        self.assertEqual(out[0]["relation"], "包含")
        self.assertIn("h1", out[0]["doc_hash"])


class TestEntityAlignmentAndStateSplitting(unittest.TestCase):
    def test_canonical_key_and_std_map_priority(self):
        self.assertEqual(
            BioGraphPipeline._canonical_entity_key("tau [Metless]"),
            BioGraphPipeline._canonical_entity_key("tau Metless"),
        )
        ents = [
            {"standard_name": "tau", "aliases": ["tau [oligomer]", "MAPT"]},
            {"standard_name": "tau [oligomer]", "aliases": []},
        ]
        BioGraphPipeline._prune_conflicting_aliases(ents)
        self.assertNotIn("tau [oligomer]", ents[0]["aliases"])
        std_map = BioGraphPipeline._build_std_map(ents)
        self.assertEqual(std_map[BioGraphPipeline._canonical_entity_key("tau [oligomer]")], "tau [oligomer]")
        self.assertEqual(std_map["mapt"], "tau")

    def test_ensure_state_hierarchy_and_execute_split_state(self):
        ents = [
            {"standard_name": "tau", "aliases": [], "doc_source": "p1"},
            {"standard_name": "CUL5", "aliases": [], "doc_source": "p1"},
        ]
        rels = [
            {"source": "CUL5", "target": "tau", "relation": "负作用", "evidence": "clears", "conditions": ["iPSC"], "doc_hash": "h1", "weight": 2},
            {"source": "CUL5", "target": "tau", "relation": "正作用", "evidence": "raises", "conditions": ["SH-SY5Y"], "doc_hash": "h1", "weight": 1},
        ]
        self.assertIn("tau", detect_split_state_candidates(ents, rels))
        e_out, r_out = execute_split_state(
            copy.deepcopy(ents),
            copy.deepcopy(rels),
            parent_node="tau",
            splits=[
                {"standard_name": "tau [soma]", "aliases": [], "edges": [{"source": "CUL5", "target": "tau [soma]", "relation": "抑制"}]},
                {"standard_name": "tau [neurite]", "aliases": [], "edges": [{"source": "CUL5", "target": "tau", "relation": "positive"}]},
            ],
            reason="soma vs neurite",
        )
        self.assertTrue({"tau", "tau [soma]", "tau [neurite]"}.issubset({e["standard_name"] for e in e_out}))
        self.assertTrue(any(r["source"] == "CUL5" and r["target"] == "tau [soma]" and r["relation"] == "负作用" and r.get("doc_hash") == "h1" for r in r_out))
        self.assertTrue(any(r["source"] == "CUL5" and r["target"] == "tau [neurite]" and r["relation"] == "正作用" and r.get("doc_hash") == "h1" for r in r_out))
        self.assertNotIn("tau", detect_split_state_candidates(e_out, r_out))

    def test_ensure_state_hierarchy_adds_parent_link(self):
        ents = [{"standard_name": "AKT"}, {"standard_name": "AKT [p-Ser473]"}]
        _, rels = ensure_state_hierarchy_relations(ents, [])
        self.assertEqual(len(rels), 1)
        self.assertEqual((rels[0]["source"], rels[0]["target"], rels[0]["relation"]), ("AKT", "AKT [p-Ser473]", "包含"))

    def test_legacy_biokg_missing_optional_fields(self):
        legacy_rels = [
            {"source": "p53", "target": "MDM2", "relation": "正作用", "evidence": "old archive"},
            {"source": "p53", "target": "MDM2", "relation": "正作用", "evidence": "new archive", "conditions": ["HEK293"], "doc_hash": "h1"},
        ]
        out = consolidate_homogeneous_relations(legacy_rels)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["conditions"], ["HEK293"])
        self.assertEqual(out[0]["doc_hash"], "h1")
        self.assertFalse(out[0].get("is_hypothesis", False))


class TestEvalLogger(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="biograph_unit_eval_")
        self._orig_env = {k: os.environ.get(k) for k in ("BIOGRAPH_LOG_DIR", "BIOGRAPH_METRICS", "BIOGRAPH_LOG_PRUNING", "BIOGRAPH_TRACE_LLM")}
        os.environ["BIOGRAPH_LOG_DIR"] = self.tmp_dir

    def tearDown(self):
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_disabled_creates_no_files(self):
        for k in ("BIOGRAPH_METRICS", "BIOGRAPH_LOG_PRUNING", "BIOGRAPH_TRACE_LLM"):
            os.environ[k] = "0"
        self.assertIsNone(eval_logger.write_metrics_json("pipeline", {"x": 1}))
        self.assertIsNone(eval_logger.create_pruning_audit("diagnose_graph", [{"action": "MERGE"}]))
        eval_logger.append_llm_trace({"stage": "test"})
        day_dir = os.path.join(self.tmp_dir, datetime.datetime.now().strftime("%Y-%m-%d"))
        self.assertFalse(os.path.exists(day_dir))

    def test_pruning_audit_roundtrip_and_trace(self):
        os.environ["BIOGRAPH_LOG_PRUNING"] = "1"
        os.environ["BIOGRAPH_TRACE_LLM"] = "1"
        ref = eval_logger.create_pruning_audit("diagnose_graph", [{"action": "MERGE"}, {"action": "PURIFY"}])
        eval_logger.update_pruning_audit(ref, applied=True, executed_indices=[1])
        with open(ref["path"], "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertTrue(data["applied"])
        self.assertEqual(data["executed_count"], 1)
        self.assertFalse(data["items"][0]["executed"])
        self.assertTrue(data["items"][1]["executed"])

        eval_logger.append_llm_trace({"stage": "extract", "raw_response": "[]"})
        trace_path = os.path.join(self.tmp_dir, datetime.datetime.now().strftime("%Y-%m-%d"), "llm_trace.jsonl")
        self.assertTrue(os.path.exists(trace_path))


class TestAutoRetryAndErrorHandling(unittest.TestCase):
    def _make_agent(self, auto_retry=True):
        import threading
        from LLM_SYS import BioBrainAgent
        ag = BioBrainAgent.__new__(BioBrainAgent)
        ag.model = "mock/model"
        ag.base_url = "https://openrouter.ai/api/v1"
        ag.reasoning_effort = "auto"
        ag.auto_retry = auto_retry
        ag._tls = threading.local()
        ag._metrics_lock = threading.Lock()
        ag.reset_metrics()
        return ag

    def test_empty_response_retries_when_not_length_and_skips_when_length(self):
        import io
        from contextlib import redirect_stdout
        from types import SimpleNamespace

        # 1) finish_reason='stop' with empty content => retries and succeeds
        ag = self._make_agent(auto_retry=True)
        calls = {"n": 0}
        def fake_empty_then_ok(**kw):
            calls["n"] += 1
            if calls["n"] == 1:
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=""), finish_reason="stop")],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=0, total_tokens=10),
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='[{"standard_name": "TP53", "aliases": []}]'), finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=12, total_tokens=22),
            )
        ag.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_empty_then_ok)))
        parsed, _ = ag._ask_json_list("sys", "usr", stage_label="Test")
        self.assertEqual(calls["n"], 2)
        self.assertEqual(parsed[0]["standard_name"], "TP53")

        # 2) finish_reason='length' with empty content => NEVER blind-retries, logs finish_reason=length
        ag2 = self._make_agent(auto_retry=True)
        calls2 = {"n": 0}
        def fake_length(**kw):
            calls2["n"] += 1
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=""), finish_reason="length")],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4096, total_tokens=4106),
            )
        ag2.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_length)))
        buf = io.StringIO()
        with redirect_stdout(buf):
            with self.assertRaises(ValueError):
                ag2._ask_json_list("sys", "usr", stage_label="LenTest")
        self.assertEqual(calls2["n"], 1)
        self.assertIn("finish_reason=length", buf.getvalue())
        self.assertIn("4096", buf.getvalue())

    def test_402_credit_vs_in_flight_and_503_retry(self):
        import io
        from contextlib import redirect_stdout
        from types import SimpleNamespace

        class FakeHttpError(Exception):
            def __init__(self, msg, status_code, body=None):
                super().__init__(msg)
                self.status_code = status_code
                self.body = body

        # True 402 insufficient credits => NO retry, logs code=402
        ag = self._make_agent(auto_retry=True)
        calls = {"n": 0}
        def fake_true_402(**kw):
            calls["n"] += 1
            raise FakeHttpError("insufficient credits", 402, {"error": {"code": 402, "metadata": {"reason": "insufficient_credits"}}})
        ag.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_true_402)))
        buf = io.StringIO()
        with redirect_stdout(buf):
            with self.assertRaises(FakeHttpError):
                ag._ask_llm("s", "u", base_delay=0.0)
        self.assertEqual(calls["n"], 1)
        self.assertIn("code=402", buf.getvalue())

        # In-flight 402 => retries once then succeeds
        ag2 = self._make_agent(auto_retry=True)
        calls2 = {"n": 0}
        def fake_inflight_402(**kw):
            calls2["n"] += 1
            if calls2["n"] == 1:
                raise FakeHttpError("in_flight_budget_exhausted", 402, {"error": {"code": 402, "metadata": {"reason": "in_flight_budget_exhausted"}}})
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")])
        ag2.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_inflight_402)))
        self.assertEqual(ag2._ask_llm("s", "u", base_delay=0.0), "ok")
        self.assertEqual(calls2["n"], 2)

        # 503 => retries and succeeds
        ag3 = self._make_agent(auto_retry=True)
        calls3 = {"n": 0}
        def fake_503(**kw):
            calls3["n"] += 1
            if calls3["n"] == 1:
                raise FakeHttpError("Service Unavailable", 503)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok503"), finish_reason="stop")])
        ag3.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_503)))
        self.assertEqual(ag3._ask_llm("s", "u", base_delay=0.0), "ok503")
        self.assertEqual(calls3["n"], 2)

    def test_bad_json_retry_and_step1_5_fallback_to_step1(self):
        from types import SimpleNamespace

        # Bad JSON retries once and succeeds
        ag = self._make_agent(auto_retry=True)
        calls = {"n": 0}
        def fake_bad_json(**kw):
            calls["n"] += 1
            txt = "{not valid json" if calls["n"] == 1 else '[{"standard_name": "CUL5", "aliases": []}]'
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=txt), finish_reason="stop")])
        ag.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_bad_json)))
        parsed, _ = ag._ask_json_list("s", "u", stage_label="JTest")
        self.assertEqual(calls["n"], 2)
        self.assertEqual(parsed[0]["standard_name"], "CUL5")

        # Step 1.5 fails after retry => falls back to Step 1 entities instead of []
        ag2 = self._make_agent(auto_retry=True)
        s_calls = {"n": 0}
        def fake_s1_ok_s15_bad(**kw):
            s_calls["n"] += 1
            if s_calls["n"] == 1:
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='[{"standard_name": "ATG14", "aliases": []}]'), finish_reason="stop")])
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="broken"), finish_reason="stop")])
        ag2.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_s1_ok_s15_bad)))
        ents = ag2.extract_entities_with_reflection("ATG14 regulates tau.", use_reflection=True)
        self.assertEqual(s_calls["n"], 3)  # 1 (Step 1) + 2 (Step 1.5 + 1 retry)
        self.assertEqual(len(ents), 1)
        self.assertEqual(ents[0]["standard_name"], "ATG14")

        # When auto_retry=False, bad JSON does NOT retry
        ag3 = self._make_agent(auto_retry=False)
        calls3 = {"n": 0}
        def fake_bad_off(**kw):
            calls3["n"] += 1
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="broken"), finish_reason="stop")])
        ag3.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_bad_off)))
        with self.assertRaises(Exception):
            ag3._ask_json_list("s", "u", stage_label="OffTest")
        self.assertEqual(calls3["n"], 1)


if __name__ == "__main__":
    unittest.main()
