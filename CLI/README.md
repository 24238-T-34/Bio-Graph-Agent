# Bio-Graph Agent CLI & Offline Evaluation Toolkit (`CLI/`)

所有无前端批处理与离线评测工具统一归档于 `CLI/` 目录（保持仓库根目录整洁）。主业务代码、`projects/` 与 `.eval_logs/` 均保持零侵入。

## Files

- `run_benchmark.py`: 无前端批处理运行器（支持 `--mode matrix` 多模型消融、`--mode scaling` 文件夹多文献增量扩增、一键清孤儿、自动全同意智能洗树、`--dry-run` / `--skip-existing`）。
- `matrix_config_example.json`: `--mode matrix` 配置文件模板（严禁写入 API Key）。
- `score_biokg.py`: 图谱自动评分、结构卫生审计、日志融合与多模型共识 Jaccard CLI。
- `analyze_scaling.py`: 多文献增量扩展曲线、`llm_trace.jsonl` 阶段拆解、早期事实保留率与 Naive 累加基线 CLI。
- `gold_schema_example.json`: Gold Standard benchmark JSON 模板样例。

## 1. `run_benchmark.py`（无前端批量跑图 / 扩增 / 清洗 / 剪枝）

先用 `--dry-run` 零成本确认计划，再设置环境变量 `OPENROUTER_API_KEY` 开跑：

```bash
# 多模型/消融矩阵试看（零 API 调用）
python CLI/run_benchmark.py --mode matrix \
  --config CLI/matrix_config_example.json \
  --out-dir .eval_runs/matrix_demo \
  --clean-orphans after \
  --dry-run

# 文件夹多文献增量扩增 + 小模型抽取 + 强模型自动洗树 + 断点续跑
export OPENROUTER_API_KEY="sk-or-..."
python CLI/run_benchmark.py --mode scaling \
  --folder /path/to/papers \
  --model google/gemini-3.5-flash-lite \
  --reasoning-effort medium \
  --enable-state-splitting \
  --enable-post-reflection \
  --prune-model google/gemini-helium \
  --clean-orphans after \
  --trace-llm \
  --skip-existing \
  --out-dir .eval_runs/scaling_demo
```

核心开关说明：
- `--folder <dir>`：自然序读取文件夹下全部 `.pdf`/`.txt`（`.txt` 内置适配器，无需改 `IO_SYS.py`）。
- `--clean-orphans {none,before,after,both}`：控制清扫孤立节点在智能洗树前/后/前后都执行。
- `--prune-model <id>` / `--prune-same-model`：自动执行 7 类智能洗树（默认全同意，复用 `app.py` 三条防漏保护），同时输出 `raw.biokg` 与 `pruned.biokg`。
- `--prune-actions MERGE,HIERARCHY,...`：按需限定允许自动执行的洗树动作子集。
- `--dry-run` / `--skip-existing` / `--max-runs` / `--max-steps`：成本与断点护栏。
- API Key 仅从 `--api-key-env`（默认 `OPENROUTER_API_KEY`，兜底 `OPENAI_API_KEY`）读取，绝不落盘。若根目录存在 `.env`（参考 `CLI/.env.example` 复制到根目录 `.env`，已被 `.gitignore` 忽略），`run_benchmark.py` 会自动加载其中的 `KEY=VALUE`（不会覆盖终端已设环境变量）。

## 2. `score_biokg.py`（自动评分与对比表）

```bash
# 仅看结构卫生与多模型共识（无需 Gold）
python CLI/score_biokg.py \
  --pred .eval_runs/matrix_demo/run_a/project.biokg .eval_runs/matrix_demo/run_b/project.biokg \
  --labels runA runB \
  --out-json /tmp/score.json --out-csv /tmp/score.csv

# 完整 Gold Standard 评测 + 原文证据锚定 + 日志融合
python CLI/score_biokg.py \
  --gold CLI/gold_schema_example.json \
  --pred projects/proj_a/project.biokg \
  --source-text papers/test2.pdf \
  --metrics-log .eval_logs/2026-12-30/pipeline_*.json \
  --pruning-log .eval_logs/2026-12-30/pruning_*.json \
  --out-json /tmp/score_full.json --out-csv /tmp/score_full.csv
```

## 3. `analyze_scaling.py`（扩展曲线与 Naive 基线）

```bash
python CLI/analyze_scaling.py \
  --biokg-series .eval_runs/scaling_demo/step_01.biokg .eval_runs/scaling_demo/step_02.biokg \
  --metrics-dir .eval_runs/scaling_demo \
  --trace-jsonl .eval_runs/scaling_demo/2027-01-02/llm_trace.jsonl \
  --papers paper1.pdf paper2.pdf \
  --early-gold early_facts.json \
  --out-json /tmp/scaling.json --out-csv /tmp/scaling.csv
```

## Exit Codes
- `0`: 成功完成 / Success.
- 非 `0`: 参数错误、缺 API Key（非 `--dry-run`）、文件缺失或 JSON 解析失败。
