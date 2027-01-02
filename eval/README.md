# Bio-Graph Agent Offline Evaluation Tools (`eval/`)

纯离线、零 LLM API 调用的评测与统计工具（仅依赖 Python 标准库；读取 `.pdf` 时复用已安装的 `pymupdf`/`fitz`，`analyze_scaling.py` 复用 `eval_logger.estimate_tokens`）。不会修改任何主业务代码、`.eval_logs/` 或 `projects/` 数据。

## Files

- `gold_schema_example.json`: Gold Standard benchmark JSON 模板样例。
- `score_biokg.py`: 图谱自动评分、结构卫生审计、日志融合、多模型共识 Jaccard 与对比表 CLI。
- `analyze_scaling.py`: 多文献增量扩展曲线、`llm_trace.jsonl` 阶段拆解、早期事实保留率与 Naive 累加基线 CLI。

## 1. `score_biokg.py`

### 用法示例 / Examples

仅看结构卫生指标与多模型共识（无需 Gold / Hygiene-only mode）：
```bash
python eval/score_biokg.py \
  --pred projects/proj_a/project.biokg projects/proj_b/project.biokg \
  --labels modelA modelB \
  --out-json /tmp/score.json --out-csv /tmp/score.csv
```

完整 Gold Standard 评测 + 原文证据锚定 + 日志融合 / Full benchmark run：
```bash
python eval/score_biokg.py \
  --gold eval/gold_schema_example.json \
  --pred projects/proj_a/project.biokg \
  --labels gemini-3.5-fl \
  --source-text papers/test2.pdf \
  --metrics-log .eval_logs/2026-12-30/pipeline_124903_940_test2_pdf.json \
  --pruning-log .eval_logs/2026-12-30/pruning_125130_diagnose_graph_4612f114.json \
  --out-json /tmp/score_full.json --out-csv /tmp/score_full.csv
```

### 关键选项与指标说明
- `--gold`（**可选**）：不传时仅输出结构卫生、日志摘要与跨模型 Jaccard 共识。
- `--strict-state`：关闭条件/证据匹配时从 `raw` `[state]` 回退到 `base` 母节点；JSON 中仍同时保留 `raw` 与 `base` 两套 F1 与 `conflict_pair_recall_raw` / `conflict_pair_recall_base`。
- `--exclude-hierarchy`：终端摘要高亮 `non_hierarchy` 列（JSON 始终同时输出 `all` 与 `non_hierarchy`）。
- `--dup-sim-threshold`：同 `base_key` 下疑似重复 `[state]` 节点聚类阈值（默认 `0.85`，基于 `difflib.SequenceMatcher`）。
- `--pruning-log` / `--metrics-log`：均支持 `nargs="+"`，与 `--pred` 等长时按顺序一一对应；数量不等时尝试按 `project_id` 匹配（单 `--pred` 时直接挂载）。
- 证据指标清晰拆分：`evidence_presence_rate`（非空且非 `"无"`）、`gold_ev_keyword_hit_rate`（Gold `evidence_keywords` 命中率）、`source_ev_substring_hit_rate` & `source_ev_keyword_hit_rate`（相对于 `--source-text` 原文的引用命中率）。

## 2. `analyze_scaling.py`

### 用法示例 / Examples

```bash
python eval/analyze_scaling.py \
  --biokg-series step1.biokg step2.biokg step3.biokg \
  --metrics-dir .eval_logs/2026-12-30 \
  --trace-jsonl .eval_logs/2026-12-30/llm_trace.jsonl \
  --papers paper1.pdf paper2.pdf paper3.pdf \
  --early-gold early_facts.json \
  --out-json /tmp/scaling.json --out-csv /tmp/scaling.csv
```

### 关键说明
- `llm_trace.jsonl` 中当前 `_ask_llm` 默认写入 `stage: "ask_llm"`；`analyze_scaling.py` 在不改动主代码的前提下通过 `system_prompt` 特征词启发式归类阶段并标注 `stage_inferred: true`（同时保留未来真实 `stage` 值原样输出）。
- 按 `[timestamp - elapsed_sec, timestamp]` ±1s 容差切分 `trace` 行至各文献轮次；两轮之间发生的 `align_global_entities` 调用归入前一轮 `alignment_prompt_tokens`，与 `pipeline_*.json` 自身 Token 明确分开统计（`biokg_cum_tokens` vs `biokg_cum_tokens_incl_align`）。
- Naive 累加基线（`naive_peak_prompt`、`naive_cum_tokens` 及不含上一轮输出的 `naive_nocarry_*`）均明确标记为 `naive_is_estimated_lower_bound: true`。

## Exit Codes
- `0`: 成功完成 / Success.
- 非 `0`: 参数错误、输入文件缺失或 JSON 解析失败 / Invalid CLI args, missing input file, or malformed JSON.
