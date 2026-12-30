"""轻量结构化评测日志模块：通过环境变量独立开关，零 UI 侵入、按日期分目录落盘。

环境变量：
- BIOGRAPH_METRICS=1      记录 back_logic / workbench 运行指标 JSON
- BIOGRAPH_LOG_PRUNING=1  记录智能洗树 / 意图剪枝 / 状态拆分草案与执行采纳情况 JSON
- BIOGRAPH_TRACE_LLM=1    追加记录 LLM 全量输入/输出 JSONL（不包含 API Key）
- BIOGRAPH_LOG_DIR=<dir>  自定义日志根目录（默认 ./.eval_logs）
"""

import datetime
import json
import os
import re
import subprocess
import threading
import uuid
from typing import Any, Dict, List, Optional

_IO_LOCK = threading.Lock()
_CACHED_GIT_COMMIT: Optional[str] = None
_TRUTHY = {"1", "true", "yes", "on"}


def _env_flag(name: str) -> bool:
    return str(os.environ.get(name, "")).strip().lower() in _TRUTHY


def metrics_enabled() -> bool:
    return _env_flag("BIOGRAPH_METRICS")


def pruning_log_enabled() -> bool:
    return _env_flag("BIOGRAPH_LOG_PRUNING")


def trace_llm_enabled() -> bool:
    return _env_flag("BIOGRAPH_TRACE_LLM")


def get_daily_log_dir() -> str:
    base_dir = str(os.environ.get("BIOGRAPH_LOG_DIR", "")).strip() or ".eval_logs"
    day_str = datetime.datetime.now().strftime("%Y-%m-%d")
    day_dir = os.path.join(base_dir, day_str)
    os.makedirs(day_dir, exist_ok=True)
    return day_dir


def get_git_commit_short() -> str:
    global _CACHED_GIT_COMMIT
    if _CACHED_GIT_COMMIT is not None:
        return _CACHED_GIT_COMMIT
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        _CACHED_GIT_COMMIT = out or "unknown"
    except Exception:
        _CACHED_GIT_COMMIT = "unknown"
    return _CACHED_GIT_COMMIT


def estimate_tokens(text: Any) -> int:
    """无 usage 返回时的粗略 Token 估算（兼顾中英文混排）。"""
    if not text:
        return 0
    s = str(text)
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", s))
    other_count = max(0, len(s) - cjk_count)
    return int(round(cjk_count * 0.7 + other_count / 3.5))


def _sanitize_slug(raw: str, max_len: int = 32) -> str:
    s = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", str(raw or "").strip())
    s = s.strip("_") or "run"
    return s[:max_len]


def write_metrics_json(run_type: str, payload: Dict[str, Any], label: str = "") -> Optional[str]:
    """在 BIOGRAPH_METRICS=1 时写入单次运行指标 JSON，异常静默降级。"""
    if not metrics_enabled():
        return None
    try:
        day_dir = get_daily_log_dir()
        now = datetime.datetime.now()
        ts = now.strftime("%H%M%S_%f")[:10]
        slug = _sanitize_slug(label or run_type)
        fname = f"{_sanitize_slug(run_type, 16)}_{ts}_{slug}.json"
        fpath = os.path.join(day_dir, fname)

        record = {
            "run_type": run_type,
            "timestamp": now.isoformat(timespec="seconds"),
            "git_commit": get_git_commit_short(),
            **payload,
        }
        with _IO_LOCK:
            with open(fpath, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)
        print(f"📊 [EvalLog] 指标已写入: {fpath}")
        return fpath
    except Exception as e:
        print(f"⚠️ [EvalLog] 写入指标日志失败（已忽略）: {e}")
        return None


def append_llm_trace(entry: Dict[str, Any]) -> None:
    """在 BIOGRAPH_TRACE_LLM=1 时向当日 llm_trace.jsonl 追加单条调用输入/输出。"""
    if not trace_llm_enabled():
        return
    try:
        day_dir = get_daily_log_dir()
        fpath = os.path.join(day_dir, "llm_trace.jsonl")
        record = {
            "timestamp": datetime.datetime.now().isoformat(timespec="milliseconds"),
            "git_commit": get_git_commit_short(),
            **entry,
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with _IO_LOCK:
            with open(fpath, "a", encoding="utf-8") as f:
                f.write(line)
    except Exception as e:
        print(f"⚠️ [EvalLog] 写入 LLM trace 失败（已忽略）: {e}")


def create_pruning_audit(
    kind: str,
    proposals: List[Dict[str, Any]],
    meta: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, str]]:
    """在 BIOGRAPH_LOG_PRUNING=1 时记录洗树/意图剪枝/状态拆分草案，返回 run_id 与文件路径。"""
    if not pruning_log_enabled():
        return None
    try:
        day_dir = get_daily_log_dir()
        now = datetime.datetime.now()
        run_id = uuid.uuid4().hex[:8]
        ts = now.strftime("%H%M%S")
        fname = f"pruning_{ts}_{_sanitize_slug(kind, 20)}_{run_id}.json"
        fpath = os.path.join(day_dir, fname)

        items = [
            {"index": i, "executed": False, "proposal": p}
            for i, p in enumerate(proposals or [])
        ]
        record = {
            "run_id": run_id,
            "kind": kind,
            "created_at": now.isoformat(timespec="seconds"),
            "git_commit": get_git_commit_short(),
            "meta": meta or {},
            "proposal_count": len(items),
            "applied": False,
            "cancelled": False,
            "executed_count": 0,
            "executed_at": None,
            "before_counts": None,
            "after_counts": None,
            "items": items,
        }
        with _IO_LOCK:
            with open(fpath, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)
        print(f"📝 [EvalLog] 洗树/拆分草案已记录: {fpath}")
        return {"run_id": run_id, "path": fpath}
    except Exception as e:
        print(f"⚠️ [EvalLog] 写入草案日志失败（已忽略）: {e}")
        return None


def update_pruning_audit(
    audit_ref: Optional[Dict[str, str]],
    applied: bool,
    executed_indices: Optional[List[int]] = None,
    cancelled: bool = False,
    before_counts: Optional[Dict[str, int]] = None,
    after_counts: Optional[Dict[str, int]] = None,
) -> None:
    """回填对应草案文件的执行布尔值与前后节点/边数量变化。"""
    if not pruning_log_enabled() or not audit_ref or not audit_ref.get("path"):
        return
    fpath = audit_ref["path"]
    if not os.path.exists(fpath):
        return
    try:
        exec_set = set(executed_indices or [])
        with _IO_LOCK:
            with open(fpath, "r", encoding="utf-8") as f:
                record = json.load(f)
            for item in record.get("items", []):
                item["executed"] = (item.get("index") in exec_set) if applied else False
            record["applied"] = bool(applied)
            record["cancelled"] = bool(cancelled)
            record["executed_count"] = sum(1 for it in record.get("items", []) if it.get("executed"))
            record["executed_at"] = datetime.datetime.now().isoformat(timespec="seconds")
            if before_counts is not None:
                record["before_counts"] = before_counts
            if after_counts is not None:
                record["after_counts"] = after_counts
            with open(fpath, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)
        print(f"📝 [EvalLog] 草案执行状态已更新 (applied={bool(applied)}, executed={record['executed_count']}): {fpath}")
    except Exception as e:
        print(f"⚠️ [EvalLog] 更新草案执行状态失败（已忽略）: {e}")
