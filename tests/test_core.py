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


if __name__ == "__main__":
    unittest.main()
