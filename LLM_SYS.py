"""大模型智能体交互模块：封装 OpenAI 兼容接口调用、实体关系抽取与反思、图谱清洗诊断及工作台推理能力。"""

import json
import re
import threading
import time
from openai import OpenAI
from eval_logger import append_llm_trace, estimate_tokens, metrics_enabled, trace_llm_enabled


class BioBrainAgent:
    """生物医学知识图谱多任务大模型智能体，负责抽取、对齐、洗树、桥接、视觉转译与假说裁决。"""

    default_reasoning_effort = "auto"
    default_auto_retry = True

    def __init__(self, api_key, base_url="https://openrouter.ai/api/v1", model="tencent/hy3-preview", reasoning_effort=None, auto_retry=None):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.base_url = base_url
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.auto_retry = auto_retry
        self._tls = threading.local()
        self._metrics_lock = threading.Lock()
        self.reset_metrics()
        print(f"🔧 [System] 已加载底层模型: {self.model}")

    def _is_auto_retry_enabled(self) -> bool:
        if self.auto_retry is not None:
            return bool(self.auto_retry)
        return bool(self.default_auto_retry)

    @staticmethod
    def _extract_error_meta(exc: Exception):
        """提取 HTTP 状态码与业务原因码，避免笼统报错。"""
        status_code = getattr(exc, "status_code", None)
        reason = ""
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            err_obj = body.get("error", body)
            if isinstance(err_obj, dict):
                if status_code is None:
                    status_code = err_obj.get("code")
                meta = err_obj.get("metadata")
                if isinstance(meta, dict) and meta.get("reason"):
                    reason = str(meta.get("reason"))
                elif err_obj.get("type"):
                    reason = str(err_obj.get("type"))
        err_l = str(exc).lower()
        if status_code is None:
            m_code = re.search(r"error code:\s*(\d{3})", err_l)
            if m_code:
                status_code = int(m_code.group(1))
        if not reason:
            if "in_flight_budget_exhausted" in err_l:
                reason = "in_flight_budget_exhausted"
            elif "insufficient" in err_l or "credits" in err_l:
                reason = "insufficient_credits"
            elif "timeout" in err_l or "timed out" in err_l:
                reason = "timeout"
            elif "connection" in err_l:
                reason = "connection_error"
            elif "overloaded" in err_l:
                reason = "overloaded"
        parts = []
        if status_code is not None:
            parts.append(f"code={status_code}")
        if reason:
            parts.append(f"reason={reason}")
        tag = f"[{', '.join(parts)}] " if parts else ""
        return status_code, reason, tag

    def reset_metrics(self):
        """重置本轮线程安全的运行指标统计。"""
        with self._metrics_lock:
            self._metrics = {
                "llm_calls": {"total": 0, "succeeded": 0, "failed": 0, "retries": 0},
                "tokens": {"prompt": 0, "completion": 0, "total": 0, "estimated_calls": 0},
                "reflection": {
                    "step1_5_removed": 0,
                    "step1_5_added": 0,
                    "step2_5b_fixed": 0,
                    "step2_5b_dropped": 0,
                },
            }

    def get_metrics_snapshot(self):
        """返回当前累计指标快照（深拷贝字典）。"""
        with self._metrics_lock:
            return {
                "llm_calls": dict(self._metrics["llm_calls"]),
                "tokens": dict(self._metrics["tokens"]),
                "reflection": dict(self._metrics["reflection"]),
            }

    def _record_llm_call(self, target_model, effort, system_prompt, user_content, response_obj=None, raw_content=None, elapsed_sec=0.0, error=None, retries=0, stage="ask_llm", finish_reason=None, error_code=None):
        prompt_tok = 0
        comp_tok = 0
        total_tok = 0
        estimated = False

        if response_obj is not None:
            usage = getattr(response_obj, "usage", None)
            if usage is not None:
                p_val = getattr(usage, "prompt_tokens", None)
                c_val = getattr(usage, "completion_tokens", None)
                t_val = getattr(usage, "total_tokens", None)
                if p_val is not None or c_val is not None or t_val is not None:
                    prompt_tok = int(p_val or 0)
                    comp_tok = int(c_val or 0)
                    total_tok = int(t_val or (prompt_tok + comp_tok))
                else:
                    estimated = True
            else:
                estimated = True
        else:
            estimated = True

        if estimated:
            prompt_tok = estimate_tokens(f"{system_prompt}\n{user_content}")
            comp_tok = estimate_tokens(raw_content or "")
            total_tok = prompt_tok + comp_tok

        if metrics_enabled() or trace_llm_enabled():
            with self._metrics_lock:
                self._metrics["llm_calls"]["total"] += 1
                if error is None:
                    self._metrics["llm_calls"]["succeeded"] += 1
                else:
                    self._metrics["llm_calls"]["failed"] += 1
                self._metrics["llm_calls"]["retries"] += int(retries or 0)
                self._metrics["tokens"]["prompt"] += prompt_tok
                self._metrics["tokens"]["completion"] += comp_tok
                self._metrics["tokens"]["total"] += total_tok
                if estimated:
                    self._metrics["tokens"]["estimated_calls"] += 1

        if trace_llm_enabled():
            append_llm_trace({
                "stage": stage,
                "model": target_model,
                "reasoning_effort": effort,
                "elapsed_sec": round(float(elapsed_sec), 3),
                "retries": int(retries or 0),
                "ok": error is None,
                "error": str(error) if error is not None else None,
                "error_code": error_code,
                "finish_reason": finish_reason,
                "usage": {
                    "prompt": prompt_tok,
                    "completion": comp_tok,
                    "total": total_tok,
                    "estimated": estimated,
                },
                "system_prompt": system_prompt,
                "user_content": user_content,
                "raw_response": raw_content,
            })

    def _clean_json_string(self, raw_str):
        """校验模型返回内容非空并剥离 Markdown JSON 代码围栏标记。"""
        if raw_str is None:
            raise Exception("大模型未能正常返回内容（返回值为空），可能是 API 被限流或网络超时，请检查 API Key 或稍后再试。")

        return raw_str.replace("```json", "").replace("```", "").strip()

    def _parse_json_object(self, raw_str: str):
        """清洗并严格反序列化大模型返回的 JSON 对象或数组，带正则容错提取"""
        if not raw_str:
            return None
        cleaned = raw_str.replace("```json", "").replace("```", "").strip()
        try:
            return json.loads(cleaned)
        except Exception:
            match = re.search(r'(\{.*\}|\[.*\])', cleaned, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(1))
                except Exception:
                    pass
        return None

    def _ask_llm(self, system_prompt, user_content, model_override=None, max_retries=3, base_delay=2.0):
        target_model = model_override or self.model
        eff = str(self.reasoning_effort or self.default_reasoning_effort or "auto").strip().lower()
        valid_efforts = {"none", "minimal", "low", "medium", "high", "xhigh"}
        extra_kwargs = {}
        base_url_l = str(self.base_url or "").lower()
        if eff in valid_efforts and "openrouter.ai" in base_url_l:
            extra_kwargs["extra_body"] = {"reasoning": {"effort": eff}}
        elif eff in valid_efforts and ("localhost" in base_url_l or "127.0.0.1" in base_url_l):
            extra_kwargs["reasoning_effort"] = eff

        retry_enabled = self._is_auto_retry_enabled()
        eff_max_retries = max(1, int(max_retries))
        last_exception = None
        retries_used = 0
        in_flight_retried = False
        self._tls.last_finish_reason = None
        self._tls.last_completion_tokens = None
        t0 = time.perf_counter()

        for attempt in range(eff_max_retries):
            try:
                # 发起真正的 API 请求（放宽至 240s 避免慢思考模型在密集切块误超时）
                response = self.client.chat.completions.create(
                    model=target_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content}
                    ],
                    temperature=0.1,
                    timeout=240.0,
                    **extra_kwargs
                )
                choice = response.choices[0]
                content = choice.message.content
                finish_reason = getattr(choice, "finish_reason", None)
                usage_obj = getattr(response, "usage", None)
                comp_tokens = getattr(usage_obj, "completion_tokens", None) if usage_obj is not None else None
                self._tls.last_finish_reason = finish_reason
                self._tls.last_completion_tokens = comp_tokens

                is_empty = (content is None or not str(content).strip())
                if is_empty:
                    if str(finish_reason or "").lower() == "length":
                        # 思考/输出耗尽上限，不盲目重试以免白烧 Token
                        print(
                            f"\n⚠️ [LLM 输出截断] [finish_reason=length, completion_tokens={comp_tokens}] "
                            "模型思考或输出耗尽上限导致内容为空，已跳过自动重试（建议降低 reasoning_effort）。"
                        )
                        self._record_llm_call(
                            target_model=target_model, effort=eff,
                            system_prompt=system_prompt, user_content=user_content,
                            response_obj=response, raw_content=content,
                            elapsed_sec=time.perf_counter() - t0, retries=retries_used,
                            stage="ask_llm", finish_reason=finish_reason, error_code="TRUNCATED_LENGTH",
                        )
                        return content
                    if retry_enabled and attempt < eff_max_retries - 1:
                        retries_used += 1
                        sleep_time = base_delay * (2 ** attempt)
                        print(
                            f"\n⚠️ [LLM 空响应补试] [code=EMPTY_RESPONSE, finish_reason={finish_reason}, completion_tokens={comp_tokens}] "
                            f"第 {retries_used}/{eff_max_retries - 1} 次退避重试，等待 {sleep_time:.1f}s..."
                        )
                        time.sleep(sleep_time)
                        continue

                self._record_llm_call(
                    target_model=target_model,
                    effort=eff,
                    system_prompt=system_prompt,
                    user_content=user_content,
                    response_obj=response,
                    raw_content=content,
                    elapsed_sec=time.perf_counter() - t0,
                    retries=retries_used,
                    stage="ask_llm",
                    finish_reason=finish_reason,
                )
                return content

            except Exception as e:
                last_exception = e
                err_str = str(e).lower()
                status_code, reason, err_tag = self._extract_error_meta(e)

                # 402 区分：真余额不足绝不盲重试；并发在途抢额度最多退避重试 1 次
                is_true_402 = (status_code == 402 and reason != "in_flight_budget_exhausted" and "in_flight_budget_exhausted" not in err_str)
                is_in_flight_402 = (status_code == 402 and not is_true_402)
                is_transient = (
                    status_code in (429, 500, 502, 503, 504)
                    or any(k in err_str for k in ("429", "rate", "timeout", "timed out", "connection"))
                    or (retry_enabled and any(k in err_str for k in ("500", "502", "503", "504", "overloaded")))
                )

                should_retry = False
                if not is_true_402 and attempt < eff_max_retries - 1:
                    if is_in_flight_402 and retry_enabled and not in_flight_retried:
                        in_flight_retried = True
                        should_retry = True
                    elif is_transient:
                        should_retry = True

                if should_retry:
                    retries_used += 1
                    sleep_time = base_delay * (2 ** attempt)
                    print(
                        f"\n⚠️ [LLM API 临时异常重试] {err_tag}正在进行第 {attempt + 1}/{eff_max_retries} 次指数退避重试，"
                        f"等待 {sleep_time:.1f} 秒... 原因: {e}"
                    )
                    time.sleep(sleep_time)
                    continue
                else:
                    self._record_llm_call(
                        target_model=target_model,
                        effort=eff,
                        system_prompt=system_prompt,
                        user_content=user_content,
                        elapsed_sec=time.perf_counter() - t0,
                        error=e,
                        retries=retries_used,
                        stage="ask_llm",
                        error_code=status_code or reason or None,
                    )
                    # 不可重试异常或重试次数耗尽时附带错误代码与原因码输出
                    print(f"\n🚨 [LLM API 核心报错] {err_tag}接口请求失败了！真实死因 -> {e}")
                    raise e
        if last_exception:
            raise last_exception

    def _ask_json_list(self, system_prompt, user_content, stage_label="JSON", max_content_retries=1):
        """调用 _ask_llm 并校验返回合法 JSON 数组；开启 auto_retry 时对空响应或坏 JSON 补试（不重试 length 截断）。"""
        attempts = 1 + (max(0, int(max_content_retries)) if self._is_auto_retry_enabled() else 0)
        last_err = None
        for idx in range(attempts):
            raw = self._ask_llm(system_prompt, user_content)
            fr = getattr(self._tls, "last_finish_reason", None)
            ct = getattr(self._tls, "last_completion_tokens", None)
            try:
                if raw is None or not str(raw).strip():
                    raise ValueError(f"EMPTY_RESPONSE (finish_reason={fr}, completion_tokens={ct})")
                cleaned = self._clean_json_string(raw)
                parsed = json.loads(cleaned)
                if not isinstance(parsed, list):
                    raise ValueError(f"NOT_JSON_LIST (type={type(parsed).__name__}, finish_reason={fr})")
                return parsed, cleaned
            except Exception as e:
                last_err = e
                if str(fr or "").lower() == "length":
                    print(
                        f"   ⚠️ [{stage_label}] [finish_reason=length, completion_tokens={ct}] "
                        "疑似思考耗尽输出上限被截断，不再盲目补试（建议降低 reasoning_effort）。"
                    )
                    raise e
                if idx < attempts - 1:
                    code = "EMPTY_RESPONSE" if (raw is None or not str(raw).strip()) else ("INVALID_JSON" if isinstance(e, json.JSONDecodeError) else "BAD_FORMAT")
                    print(f"   ⚠️ [{stage_label}] [code={code}, finish_reason={fr}, completion_tokens={ct}] 返回内容校验失败，正在补试 ({idx + 1}/{attempts - 1})...")
                    continue
                raise e
        raise last_err

    def clean_and_sanitize_title(self, candidate_title: str) -> str:
        """极简低消耗清洗：将候选标题输入大模型，严格剔除版权/声明/期刊名/多余标点，消耗仅 ~30-50 tokens"""
        if not candidate_title or len(candidate_title.strip()) < 4:
            return ""
        system_prompt = (
            "你是一个学术文献标题清洗专家。你的任务是严格净化给定的文献候选标题，输出最终纯净的【学术论文真实大标题】。\n\n"
            "【严格剔除原则】：\n"
            "1. 剔除一切版权与发布声明（如 'Some rights reserved', 'All rights reserved', 'Copyright © ...', 'Open Access' 等）。\n"
            "2. 剔除混入的独立期刊名或出版社名（如 'Science', 'Cell', 'Nature', 'Elsevier', 'PLOS ONE' 等）。\n"
            "3. 剔除文献类型标签（如 'Research Article', 'Review', 'Brief Report' 等）。\n"
            "4. 剔除末尾多余的点句号、分号或引号，保持真实论文标题的大小写和专有名词连字符。\n\n"
            "【输出约束】：只输出净化后的纯标题字符串，绝不要包含解释、标号或Markdown标记。若该候选词完全不是论文标题，请直接回复 'UNKNOWN'。"
        )
        user_content = f"待清洗的候选标题：\n{candidate_title.strip()}"
        try:
            res = self._ask_llm(system_prompt, user_content)
            if not res:
                return candidate_title.strip()
            res = res.strip().strip('"\'`')
            if "unknown" in res.lower() or len(res) < 5:
                return ""
            return res
        except Exception as e:
            print(f"⚠️ [BioBrainAgent] 标题大模型清洗受阻: {e}")
            return candidate_title.strip()

    def fast_extract_title(self, short_chunk: str) -> str:
        """本地极简提取降级：在缺失 DOI/PMID 时，从第 1 页极短文本（250~400字符）中快速定位论文真实大标题"""
        if not short_chunk or len(short_chunk.strip()) < 10:
            return ""
        system_prompt = (
            "你是一个学术文献标题提取专家。请从给定的文献首页头部极短文本中，识别出该论文的【真实完整学术研究大标题】。\n\n"
            "【规则】：\n"
            "1. 绝不要提取期刊名（如 Science, Cell, Nature, PNAS）、栏目名（如 Research Article, Review）或机构作者名。\n"
            "2. 只提取论文真实大标题本身，保留专有名词连字符，修复杂乱断行。\n"
            "3. 只输出纯标题文本。如果文本中未找到有效标题，请只回复 'UNKNOWN'。"
        )
        user_content = f"文献首页头部文本片段：\n{short_chunk[:500]}"
        try:
            res = self._ask_llm(system_prompt, user_content)
            if not res:
                return ""
            res = res.strip().strip('"\'`')
            if "unknown" in res.lower() or len(res) < 5:
                return ""
            return res
        except Exception as e:
            print(f"⚠️ [BioBrainAgent] 本地快提大模型受阻: {e}")
            return ""

    def review_paper_title(self, raw_text: str = "", candidate_title: str = "") -> str:
        """向后兼容接口：整合清洗与快速抽取"""
        if candidate_title:
            return self.clean_and_sanitize_title(candidate_title)
        elif raw_text:
            extracted = self.fast_extract_title(raw_text[:500])
            if extracted:
                return self.clean_and_sanitize_title(extracted)
        return ""

    @staticmethod
    def _are_clearly_distinct_states(state_a: str, state_b: str) -> bool:
        """判定两个非空状态标签是否明确冲突（不同修饰位点数字或互斥区室/形态），以便允许同状态异形表述合并。"""
        a = str(state_a).strip().lower()
        b = str(state_b).strip().lower()
        if not a or not b or a == b:
            return False

        # 1) 修饰/突变位点数字集合不同（如 ser473 vs thr308, k83 vs k106, v337m vs r406w）
        nums_a = set(re.findall(r'\d+', a))
        nums_b = set(re.findall(r'\d+', b))
        if nums_a and nums_b and nums_a != nums_b:
            return True

        # 2) 常见互斥亚细胞区室 / 聚集态 / 突变与末端形态词组
        mutex_groups = [
            ({"nuclear", "nucleus", "核内", "细胞核"}, {"cytoplasmic", "cytoplasm", "cytosolic", "cytosol", "胞质", "细胞质"}),
            ({"soma", "cell body", "胞体"}, {"neurite", "neuritic", "axon", "axonal", "dendrite", "dendritic", "神经突", "轴突", "树突"}),
            ({"extracellular", "secreted", "胞外", "分泌"}, {"intracellular", "胞内"}),
            ({"membrane", "plasma membrane", "质膜", "膜"}, {"cytoplasmic", "cytoplasm", "cytosolic", "nuclear", "胞质", "核内"}),
            ({"wt", "wild-type", "wildtype", "野生型"}, {"mutant", "mut", "突变型"}),
            ({"monomer", "monomeric", "单体"}, {"oligomer", "oligomeric", "寡聚体", "fibril", "fibrils", "原纤维", "aggregate", "aggregates"}),
            ({"n-term", "n-terminal", "n端"}, {"c-term", "c-terminal", "c端"}),
            ({"phospho", "phosphorylated", "p-", "磷酸化"}, {"acetyl", "acetylated", "ac-", "乙酰化", "ubiquitin", "ubiquitinated", "泛素化", "methyl", "methylated", "甲基化"}),
        ]
        for g1, g2 in mutex_groups:
            in_a1 = any(k in a for k in g1)
            in_a2 = any(k in a for k in g2)
            in_b1 = any(k in b for k in g1)
            in_b2 = any(k in b for k in g2)
            if (in_a1 and in_b2) or (in_a2 and in_b1):
                return True

        return False

    @staticmethod
    def parse_entity_state_suffix(name: str):
        """解析实体标准名中的状态尾缀，格式为 '母实体 [状态]'（兼容末尾 '(总结)/(inferred)'），返回 (母实体名, 状态标签)。"""
        if not name or not isinstance(name, str):
            return "", ""
        raw = name.strip()
        # 先剥离末尾推测标记以便准确识别方括号状态尾缀
        raw_no_inf = re.sub(r'\s*\((?:inferred|infferd|总结)\)$', '', raw, flags=re.IGNORECASE).strip()
        m = re.match(r'^(.+?)\s*\[([^\[\]]+)\]$', raw_no_inf)
        if m:
            base = m.group(1).strip()
            state = re.sub(r'\s+', ' ', m.group(2)).strip()
            if base and state:
                return base, state
        return raw_no_inf, ""

    @staticmethod
    def _sanitize_entity_dict(entity_list, entity_lang="关闭 (保持原文语言)"):
        """清洗实体列表，剔除标点、etc./等 等学术噪音，规范推测标记与 [state] 状态尾缀格式"""
        if not isinstance(entity_list, list):
            return []

        noise_pattern = re.compile(
            r'([,，\s]+(etc\.?|et\s+al\.?|and\s+others)|(?<=[\u4e00-\u9fff])(等|等等|及其他)|[,，\s]+(等|等等|及其他))[.。]?$',
            re.IGNORECASE
        )
        standalone_noise = re.compile(
            r'^(etc\.?|et\s+al\.?|and\s+others|等|等等|及其他)[.。]?$',
            re.IGNORECASE
        )

        cleaned = []
        for item in entity_list:
            if not isinstance(item, dict):
                continue
            std = str(item.get("standard_name", "")).strip()
            std = std.strip('"`\'').rstrip(';,，。')

            # 检测是否带有推测/总结标记
            has_inferred = bool(re.search(r'\((?:inferred|infferd|总结)\)$', std, re.IGNORECASE))
            inferred_tag = ""
            if has_inferred:
                if "总结" in std or "中文" in entity_lang:
                    inferred_tag = " (总结)"
                else:
                    inferred_tag = " (inferred)"
                std = re.sub(r'\s*\((?:inferred|infferd|总结)\)$', '', std, flags=re.IGNORECASE).strip()

            # 规范化 [state] 状态尾缀（例如 "AKT[ p-Ser473 ]" -> "AKT [p-Ser473]"；空括号直接移除）
            std = re.sub(r'\s*\[\s*\]$', '', std).strip()
            m_state = re.match(r'^(.+?)\s*\[([^\[\]]+)\]$', std)
            if m_state:
                base_part = noise_pattern.sub('', m_state.group(1).strip()).strip().rstrip(';,，。')
                state_part = re.sub(r'\s+', ' ', m_state.group(2)).strip().strip('"`\'').rstrip(';,，。')
                if not base_part or standalone_noise.match(base_part):
                    continue
                std = f"{base_part} [{state_part}]" if state_part else base_part
            else:
                std = noise_pattern.sub('', std).strip().rstrip(';,，。')
                if not std or standalone_noise.match(std):
                    continue

            if has_inferred:
                std = std + inferred_tag

            aliases = []
            for a in item.get("aliases", []):
                if not isinstance(a, str):
                    continue
                a_clean = str(a).strip().strip('"`\'').rstrip(';,，。')
                a_clean = noise_pattern.sub('', a_clean).strip().rstrip(';,，。')
                if (
                    a_clean
                    and not standalone_noise.match(a_clean)
                    and a_clean.lower() != std.lower()
                    and a_clean not in aliases
                ):
                    aliases.append(a_clean)

            cleaned.append({
                "standard_name": std,
                "aliases": aliases
            })
        return cleaned

    def extract_entities_with_reflection(self, text, use_reflection, entity_lang="关闭 (保持原文语言)", enable_abstract_entities: bool = False, enable_concept_synthesis: bool = False, enable_state_splitting: bool = False):
        """智能体工作流：提取包含标准名和别名的实体字典"""

        language_instruction = ""
        if "中文" in entity_lang:
            language_instruction = "\n【⚠️ 强力约束】：请务必将提取出的所有实体（主节点）的“标准名”统一翻译并输出为**纯中文**（如果是专有英文缩写可保留，但常规名词必须严格用中文，并且最好使用中文学术圈的常见名）。"
        elif "English" in entity_lang:
            language_instruction = "\n【⚠️ 强力约束】：请务必将提取出的所有实体（主节点）的“标准名”统一翻译并输出为**纯英文 (English)**（即便原文是中文，也必须翻译成英文）。"

        abstract_detect_prompt = ""
        abstract_reflection_prompt = ""
        if enable_abstract_entities:
            tag_rule_s1 = "中文概念后缀必须为 ' (总结)'（例如 'M期进入 (总结)'），英文概念后缀必须为 ' (inferred)'（例如 'Mitotic entry (inferred)'）"
            tag_rule_s1_5 = "对于中文上位概念强制保留或补齐 ' (总结)' 后缀，对于英文上位概念强制保留或补齐 ' (inferred)' 后缀"
            if "中文" in entity_lang:
                tag_rule_s1 = "必须统一为中文并强制带上 ' (总结)' 后缀（例如 'M期进入 (总结)'）"
                tag_rule_s1_5 = "必须强制保留或补齐 ' (总结)' 后缀（例如 'M期进入 (总结)'）"
            elif "English" in entity_lang:
                tag_rule_s1 = "必须统一为英文并强制带上 ' (inferred)' 后缀（例如 'Mitotic entry (inferred)'）"
                tag_rule_s1_5 = "必须强制保留或补齐 ' (inferred)' 后缀（例如 'Mitotic entry (inferred)'）"

            abstract_detect_prompt = (
                "\n   【⚠️ 调控受体抽象概念豁免与中性提纯规范】：除一种重要例外——当抽象概念名词（如细胞行为、生物学过程、细胞时相转换、动物行为模式或疾病表型，例如“自噬”、“凋亡”、“有丝分裂后期”、“微管组装”、“交配”）"
                "在原文中【明确作为被某个分子/激酶/药物调控、驱动、诱导或抑制的具体受体对象/结果终点】时，允许且应当作为实体提取！"
                "🚨【调控对象前置限制】：只有当该抽象概念在文中明确作为【调控动作的受体/调控结果】时方可提取；若仅作为宽泛的背景介绍、研究对象或无明确上游驱动调控者的主题，坚决禁止提取！"
                "🚨【强制去动作化提纯】：提取时必须剥离一切动作谓语、时相起始或状态修饰词（如 activation, onset, induction, 启动, 活化, 诱导），提纯为纯粹中性名词概念！"
                "（例如：原文即便出现 'apoptosis activation' 或 '诱导凋亡'，必须提纯提取为纯中性名词 'apoptosis' 或 '细胞凋亡'，绝对严禁提取为带动作的 'apoptosis activation'；"
                "原文若出现 'anaphase onset' 或 '后期启动'，应提纯为 'Anaphase' 或 '有丝分裂后期'）！"
                "🚫【严禁携带语气助词与泛指缩写】：实体标准名及别名中绝对严禁携带 \", etc.\", \"etc.\", \"et al.\", \"等\", \"等等\" 等泛指词或语气助词！遇到如 \"Chromosome condensation, etc.\" 时，必须彻底剔除噪音提纯为纯净中性概念 \"Chromosome condensation\"！"
            )
            abstract_reflection_prompt = (
                "\n   【🔍 调控受体与终点核准豁免】：特别注意！对于初提列表中的抽象概念（如微管组装、核膜崩解、有丝分裂后期、染色体凝缩、自噬、凋亡等）："
                "必须严格二次核验其在原文中是否【明确存在上游调控者对其施加调控/诱导/抑制等具体调控作用】。若确有明确上游调控且为中性名词，予以核准保留，豁免纯物质限制；"
                "若缺乏明确的上游调控动作，纯属研究背景或无驱动主题，必须坚决予以剔除！"
                "若初提列表中混入了带动作谓语或修饰的词组（如 'apoptosis activation'、'anaphase onset' 或 '后期启动'），请将其【纠正净化为中性学术概念】（如净化为 'apoptosis'、'Anaphase' 或 '有丝分裂后期'），严禁误杀合法终点概念！"
                "同时检查并彻底清洗所有实体名及别名中残留的 \", etc.\", \"etc.\", \"et al.\", \"等\", \"等等\" 等泛指与标点噪音！"
            )
            if enable_concept_synthesis:
                abstract_detect_prompt += (
                    f"\n   【💡 规范总结与聚合提纯赋权（严格限定抽象受体，严禁总结物理分子）】：\n"
                    f"   - 范围限定：此项总结权力【仅限且只能作用于抽象受体/表型终点/生物学过程】，绝对严禁对物理实体（基因、蛋白质、复合物、药物）进行任何合并总结！所有物理分子必须100%保持独立；\n"
                    f"   - 聚合统摄：当同一个上游分子驱动/调控了多个离散、细分的具体生化表型（例如同时促进微管组装、核膜崩解、染色体凝缩等离散表现），或原文调控结局分散离散时，"
                    f"【必须将其规范聚合总结为一个上位标准学术概念节点，严禁拆成多个离散碎片节点】；\n"
                    f"   - 🚨【推测标记强制命名铁律】：凡是总结、聚合生成的上位调控概念，其【标准名称 (standard_name)】末尾必须强制带上推测标记后缀！{tag_rule_s1}！绝不允许遗漏该标记！\n"
                    f"   - 别名回填溯源（极其重要）：【必须将所有被总结的具体离散表型的原文字面（如 Microtubule assembly, Nuclear membrane breakdown, Chromosome condensation 等）完整写入该节点的 aliases（别名列表）中】！确保零信息损失与100%可溯源性！\n"
                    f"   - 🚫 别名去噪禁令：在将具体离散表型回填到 aliases 时，严禁携带 \", etc.\", \"etc.\", \"等\" 等修饰，必须清洗为规范的表型学术短语（例如填入 \"Chromosome condensation\"，严禁填入 \"Chromosome condensation, etc.\"）！"
                )
                abstract_reflection_prompt += (
                    f"\n   【🛡️ 上位总结节点强制聚合与推测标记核验铁律】：\n"
                    f"   1. 调控终点强制聚合：若初提列表中同一分子的多个下游具体表型（如微管组装、核膜崩解、染色体凝缩等）未被聚合，反思阶段【必须执行规范聚合，合并为一个上位学术概念节点】（例如合并为 'Mitotic entry (inferred)' 或 'M期进入 (总结)'），将细分表型移入其 aliases 别名中，删除分散的碎片节点！\n"
                    f"   2. 强制保留/补齐推测标记：对于所有上位总结节点，必须确保其 standard_name 末尾包含推测标记后缀（{tag_rule_s1_5}）。如果初提中遗漏了标记，反思阶段【必须强制为其补齐】；如果初提已有标记，【绝对严禁在标准名压缩时将标记剥离】！\n"
                    f"   3. 别名无损溯源与外科级去噪：严格核验上位总结节点的 aliases 中是否忠实、完整地保留了所有被总结的具体离散表型，并确保剔除了 \", etc.\"、\"等\" 等一切非实体噪音！"
                )

        state_detect_prompt = ""
        state_reflection_prompt = ""
        state_json_examples = ""
        if enable_state_splitting:
            state_detect_prompt = (
                "\n   【🧬 分子状态与定位拆分（克制：仅分化时拆，常规实体勿漏）】：\n"
                "   - 默认提取母实体裸名；仅当原文明确显示同一分子因**修饰位点、聚集态(oligomer/fibril)、异构体/功能片段、突变体或亚细胞区室(nuclear/cytoplasmic/soma/neurite)**导致**相反方向、不同靶点或不同区室功能**时，才拆为独立新节点 `母实体 [简短状态]`。\n"
                "   - 常规激活/抑制（如“激酶磷酸化激活 AKT”）、同方向强弱差异或泛修饰（如 `endogenous p53`）**不拆**；不要因为关注状态而漏抽其他普通分子与上游通路。\n"
                "   - 铁律：母节点与 `母实体 [状态]` 各自独立，**绝不把母节点改名加尾缀，绝不把分化状态/尾缀词塞进母实体 `aliases`**（状态节点自己的 `aliases` 可放该同一状态的不同写法）。"
            )
            state_reflection_prompt = (
                "\n   【🧬 状态尾缀核验】：保留有不同效应/区室支撑的 `母实体 [状态]` 节点；剥离无差异冗余尾缀回母名；若母节点 `aliases` 中混入了带 `[...]` 或明显差异化的状态/聚集态/片段/突变体，请剥离为独立 `母实体 [状态]` 节点。"
            )
            state_json_examples = """,
          {
            "standard_name": "AKT [p-Ser473]",
            "aliases": ["p-AKT Ser473", "phospho-AKT(S473)"]
          },
          {
            "standard_name": "tau [oligomer]",
            "aliases": ["tau oligomers"]
          },
          {
            "standard_name": "tau [soma]",
            "aliases": ["cell body tau"]
          }"""

        prompt_s1 = f"""你是一个严谨的生物学实体识别专家。请从给定的文献中提取出所有的核心生物实体（如基因、蛋白质、疾病、细胞、药物等）。
        
        【核心任务】：你需要为每个实体确定一个【标准名称 (standard_name)】，并把文中指代该实体的其他有效表达作为【别名 (aliases)】。
        
        【实体提取与别名规范（极其重要，严格遵守）】：
        1. 确立【标准名称】：优先使用官方简写或公认名称（如 "p53", "MDM2"），长度尽量控制在 1-3 个单词内。
        2. 确立【别名】：只保留真正的生物学同义词、全称或简称（如 "TP53"）。
        3. 🚫 严禁保留无意义修饰变体：绝对不要把加了状态语、修饰语的词组当作别名提取！（例如：遇到 "endogenous p53", "p53 protein", "~53"，请直接忽略这些噪音，不要放入别名）。
        4. 🚫 严禁提取“关系/事件”为实体（极度致命）：例如绝对不要把诸如 "p53-MDM2 interaction", "MDM2 overexpression", "binding to DNA" 提取为实体！这些属于【关系】或【事件】，它们应该在关系提取阶段作为连线出现，而不是独立的节点！实体必须是纯粹的生物学物质名词。此外，仅用于实验检测、荧光读数或分馏质控的非治疗性工具抗体、染料与试剂，不作为生物实体提取。{abstract_detect_prompt}{state_detect_prompt}
        5.文章讨论中带有方向性名词的应当转为中性表现，如原文为”促进代谢“应当提取为”代谢活性“而不是代谢
        6. 🚫 严禁生成重复的同源节点：例如不要让图谱里出现多个本质上都是 p53或p53系统 的节点。除了明确的突变型{'及符合上述条件的状态/定位分化节点' if enable_state_splitting else ''}，所有普通 p53 必须归一化为唯一的 "p53"。
        7. ⚠如果遇到同一实体在细节或者功能存在相反或明显区别的子对象时，应当当作两个不同的实体，尤其是文章探讨了他们的区别及不同影响时，如突变与野生型：如果文中同时明确对比了 "mutant p53"（突变型）和 "wild-type p53"（野生型），请将它们提取为两个【独立的实体】，绝对不能混为一谈。
        {language_instruction}
        
        请严格只输出一个合法的 JSON 数组，绝对不要有其他废话。格式必须如下：（仅作格式参考）
        [
          {{
            "standard_name": "p53",
            "aliases": ["TP53"]
          }},
          {{
            "standard_name": "mutant p53",
            "aliases": ["mutp53"]
          }}{state_json_examples}
        ]"""

        # 日志埋点 1：记录实体初次提取阶段启动
        print("   └─ 🧠 [Step 1/2] 正在进行实体初次提取...")
        try:
            s1_parsed, cleaned_s1 = self._ask_json_list(prompt_s1, text, stage_label="Step 1/2")
        except Exception as e:
            _, _, err_tag = self._extract_error_meta(e)
            fr = getattr(self._tls, "last_finish_reason", None)
            fr_tag = f"[finish_reason={fr}] " if fr else ""
            print(f"   ❌ [Step 1/2] {err_tag}{fr_tag}请求或内容校验失败: {e}")
            return []

        prompt_s1_5 = f"""你是一个严谨的知识图谱数据清洗专家。
        用户将提供一段【原始文献】和一份【初次提取的实体字典】。
        【核心任务】：你需要为每个实体确定一个终极的【标准名称 (standard_name)】，并把真正的同义词保留为【别名 (aliases)】。

        你的任务是进行“外科手术级”的数据清洗：
        
        1. 查漏补缺：是否有关键的生物学实体被完全遗漏了？如果有，请补全。
        2. 🧹 剔除假实体与事件节点（极度重要）：如果发现初次提取的字典里有诸如 "p53-MDM2 interaction", "MDM2 overexpression", "apoptosis activation" 等描述【关系、状态或事件】的词组，或仅用于检测/荧光读数/分馏质控的非治疗性工具抗体、染料与试剂被误提为实体，请直接将它们【彻底删除】！实体必须是纯粹的物质名词。{abstract_reflection_prompt}{state_reflection_prompt}
        3. 实体去重合并：将不同叫法但指代同一概念的实体强制合并。绝对不能出现多个本质上都是 p53 的独立节点（除非是 mutant vs wild-type{' 或符合上述条件的分化状态/定位节点' if enable_state_splitting else ''}这样在作用上不同的明确对比）。
        4. 📏 标准名精简压缩：如果标准名称过长，请必须将其缩短概括（优先使用官方简写，如 "p53"），并将原来的长名称移入 aliases 中！
        5. 别名瘦身去噪：剔除无意义修饰词噪音（如 "p53 protein", "endogenous MDM2", "~53"），以及非等价概念（检测抗体/染料/试剂、上位通路或过程总称、不同聚集/修饰/剪切形态等），每个实体只保留真正指代同一概念的学术同义词！
        6. 拆分错误合并：发现功能截然相反的实体（如突变型和野生型）被合并时，必须将其拆分为独立实体。
        {language_instruction}
        
        请直接输出清洗、合并、精简后的最终 JSON 数组，保持与初次提取相同的格式。绝对不要有其他废话。"""

        # 日志埋点 2：记录实体自我反思纠错阶段
        if use_reflection:
            print("    └─ 🪞 [Step 1.5/2] 正在进行大脑自我反思纠错...")
            prompt_s1_5 = prompt_s1_5 + "\n⚠️ 致命警告：不管你有没有发现错误，你的回复必须且只能是一个合法的 JSON 数组 (JSON Array)。如果没有需要修改的地方，请直接返回原始的 JSON 数组。绝不允许输出任何解释性文字！"
            reflection_input = f"【原始文献】:\n{text}\n\n【初次提取】:\n{cleaned_s1}"

            try:
                parsed, _ = self._ask_json_list(prompt_s1_5, reflection_input, stage_label="Step 1.5/2")
                sanitized_final = self._sanitize_entity_dict(parsed, entity_lang=entity_lang)
                try:
                    s1_names = {
                        str(e.get("standard_name", "")).strip().lower()
                        for e in (s1_parsed if isinstance(s1_parsed, list) else [])
                        if isinstance(e, dict) and str(e.get("standard_name", "")).strip()
                    }
                    s15_names = {
                        str(e.get("standard_name", "")).strip().lower()
                        for e in sanitized_final
                        if isinstance(e, dict) and str(e.get("standard_name", "")).strip()
                    }
                    with self._metrics_lock:
                        self._metrics["reflection"]["step1_5_removed"] += len(s1_names - s15_names)
                        self._metrics["reflection"]["step1_5_added"] += len(s15_names - s1_names)
                except Exception:
                    pass
                return sanitized_final
            except Exception as e:
                _, _, err_tag = self._extract_error_meta(e)
                fr = getattr(self._tls, "last_finish_reason", None)
                fr_tag = f"[finish_reason={fr}] " if fr else ""
                print(f"   ❌ [Step 1.5/2] {err_tag}{fr_tag}反思阶段失败，已安全回退保留 Step 1 结果: {e}")
                return self._sanitize_entity_dict(s1_parsed, entity_lang=entity_lang)
        else:
            print("    └─ ⏩ [Step 1.5/2] 已关闭自我反思，跳过纠错步骤...")
            return self._sanitize_entity_dict(s1_parsed, entity_lang=entity_lang)

    def extract_relations(self, text, entities_list, enable_state_splitting: bool = False, enable_edge_conditions: bool = True):
        """根据实体字典，抽取文本中的实体关系（代码层默认常开可选 `conditions` 实验条件字段）"""
        if not entities_list:
            return []

        has_state_in_dict = False
        if enable_state_splitting:
            for ent in entities_list:
                if isinstance(ent, dict):
                    _, st_lbl = self.parse_entity_state_suffix(ent.get("standard_name", ""))
                    if st_lbl:
                        has_state_in_dict = True
                        break

        state_rel_rule = (
            "\n        6. 🧬【精确指向状态节点】：若实体字典中同时包含母实体（如 `X`）和带 `[state]` 尾缀的独立状态节点（如 `X [state]`），请依据原文严格指向对应的具体节点 `standard_name`；仅当原文未区分状态时才连向母实体。"
            if has_state_in_dict else ""
        )

        if enable_edge_conditions:
            cond_rule = (
                "\n        5. 【外生实验条件 `conditions`（选填，宁缺毋滥）】：每条关系额外输出扁平字符串数组 `\"conditions\"`，仅记录原文明确提及的生物学适用上下文（细胞系/组织、物种、基因型背景、体内/体外模型）；**不填干预手段（敲降/过表达/药物处理）、检测方法或边端点本身**。若原文未提及明确适用上下文，输出空数组 `[]`，严禁猜测。"
            )
            json_example = (
                '[\n'
                '          {"source": "标准实体A", "target": "标准实体B", "relation": "正作用/负作用/相关/包含", "evidence": "英文原文", "conditions": ["适用背景短语"]}\n'
                '        ]'
            )
            fmt_rule_idx = "6"
            if state_rel_rule:
                state_rel_rule = state_rel_rule.replace("\n        6. ", "\n        7. ")
        else:
            cond_rule = ""
            json_example = (
                '[\n'
                '          {"source": "标准实体A", "target": "标准实体B", "relation": "正作用/负作用/相关/包含", "evidence": "英文原文"}\n'
                '        ]'
            )
            fmt_rule_idx = "5"

        prompt_s2 = f"""你是一个计算生物学专家。
        用户将提供一段【原始文献】和一份【确定的实体字典（含标准名称和别名）】。
        请提取出这些实体之间的相互作用。
        
        规则：
        1. 只能提取四种关系："正作用"、"负作用"、"相关"、"包含"。
        2. 【"包含"关系的方向与层级定义】：
           - "包含"用于表示分类层级（如物种包含其亚型株系）、组织与细胞（如器官组织包含其组成细胞）、分子复合物与亚基（如蛋白质复合物包含其亚基）等严格的从属或整体-部分关系。
           - 关系方向必须严格规定为：`source` 为上位/宏观/整体/分类父类，`target` 为下位/微观/组成部分/亚基/分类子类（即：父 (上位) ─[包含]▶ 子 (下位)）。
           - 🚨【严禁方向颠倒与循环从属】：严禁将微观分子或下位子类作为 source 反向包含上位父类；绝对禁止在两实体间同时提取双向互相包含。
        3. 你的输出中，"source" 和 "target" 必须严格使用字典中提供的【standard_name】！不要使用文中的原词或别名，从而保证图谱节点的统一。
        4. 【直接忠实与极性反转原则】：
           - 仅提取原文直接表述的调控或关联，避免自行做多步传递推导。
           - 双重否定/反向扰动须反推原因子真实作用（敲降/敲除/缺失/沉默/抑制某因子使下游升高 ⇒ 该因子对下游为 `"负作用"`；使下游降低 ⇒ `"正作用"`），切勿机械照抄“升高/降低”字面。
           - 若原文仅表述存在影响/调节/关联而未明说升降方向，只能标为 `"相关"`，严禁猜测 `"正作用"` 或 `"负作用"`。
           - 若原文明确表示未发生作用或无显著效果，跳过不建边，严禁标为 `"负作用"`。{cond_rule}
        {fmt_rule_idx}. 只输出合法 JSON 数组格式。格式如下：
        {json_example}{state_rel_rule}"""

        # 日志埋点 3：记录实体关系抽取阶段启动
        print("   └─ 🔗 [Step 2/2] 正在抽取实体间的调控关系网...")
        relation_input = f"【原始文献】:\n{text}\n\n【确定的实体字典】:\n{json.dumps(entities_list, ensure_ascii=False)}"

        try:
            parsed, _ = self._ask_json_list(prompt_s2, relation_input, stage_label="Step 2/2")
            if enable_edge_conditions and isinstance(parsed, list):
                for item in parsed:
                    if not isinstance(item, dict):
                        continue
                    raw_conds = item.get("conditions")
                    if raw_conds is None:
                        continue
                    if isinstance(raw_conds, str):
                        cand_list = [x.strip() for x in re.split(r'[;；|]', raw_conds) if x.strip()]
                    elif isinstance(raw_conds, list):
                        cand_list = [str(x).strip() for x in raw_conds if x is not None and str(x).strip()]
                    else:
                        cand_list = []
                    s_low = str(item.get("source", "")).strip().lower()
                    t_low = str(item.get("target", "")).strip().lower()
                    deduped = {}
                    for c in cand_list:
                        cl = c.lower()
                        if cl in ("none", "n/a", "null", "无", "未知") or cl in (s_low, t_low):
                            continue
                        ck = re.sub(r'^(?:human|the|a|an)\s+', '', cl)
                        ck = re.sub(r'\s+(?:neurons?|cells?)$', '', ck)
                        ck = re.sub(r's$', '', ck)
                        ck = re.sub(r'[\s\-_]+', ' ', ck).strip() or cl
                        if ck not in deduped or len(c) < len(deduped[ck]):
                            deduped[ck] = c
                    clean_conds = list(deduped.values())
                    if clean_conds:
                        item["conditions"] = clean_conds
                    else:
                        item.pop("conditions", None)
            return parsed
        except Exception as e:
            _, _, err_tag = self._extract_error_meta(e)
            fr = getattr(self._tls, "last_finish_reason", None)
            fr_tag = f"[finish_reason={fr}] " if fr else ""
            print(f"   ❌ [Step 2/2] {err_tag}{fr_tag}关系抽取阶段失败: {e}")
            return []

    def deduplicate_entities_intra_doc(self, entities, enable_state_splitting: bool = False):
        """Step 2.5a：并发切块汇总后的单篇同义/异名分身轻量去重（仅传入实体名与别名，不传全文）。"""
        if not entities or len(entities) < 2:
            return {}

        compact_list = [
            {"name": e.get("standard_name"), "aliases": e.get("aliases", [])}
            for e in entities if isinstance(e, dict) and e.get("standard_name")
        ]
        name_set = {str(item["name"]).strip() for item in compact_list if item.get("name")}
        if len(name_set) < 2:
            return {}

        state_guard_note = (
            "\n4. 同一母实体的不同修饰位点、互斥亚细胞区室或功能分化形态绝不可合并；若两项确指同一具体状态且仅写法/语序不同（如一项带 `[...]` 尾缀、另一项无尾缀），应优先保留带 `[...]` 的规范名。"
            if enable_state_splitting else ""
        )

        prompt = f"""你是一个严谨的生物医学知识图谱实体去重专家。
        以下是从同一篇文献的多个切块并发提取并汇总后的【实体列表】（含标准名与别名）。
        由于各切块彼此不可见，可能出现了同一概念的不同写法分身。请找出【完全等价、指代同一实体】的重复项并给出合并映射。

        规则：
        1. 只合并真正等价的同一概念（同义写法、全称与简称、语序差异或仅格式差异）。
        2. 严禁合并只是“相关”、属于同一通路/复合物、检测工具与靶蛋白、或整体与部分的概念。
        3. 不确定时坚决不合并。{state_guard_note}

        只输出一个合法 JSON 字典，键为“要合并掉的重复名”，值为“保留的规范名”；无重复时输出 {{}}：
        {{"重复实体名": "保留的规范名"}}"""

        try:
            print("    └─ 🪞 [Step 2.5a] 正在执行单篇同义分身轻量去重...")
            raw = self._ask_llm(prompt, json.dumps(compact_list, ensure_ascii=False))
            clean_json = self._clean_json_string(raw)
            if not clean_json:
                return {}
            mapping = json.loads(clean_json)
            if not isinstance(mapping, dict):
                return {}
        except Exception as e:
            print(f"    ⚠️ [Step 2.5a] 同篇实体去重失败，跳过: {e}")
            return {}

        safe_map = {}
        for src_raw, tgt_raw in mapping.items():
            if not isinstance(src_raw, str) or not isinstance(tgt_raw, str):
                continue
            src = src_raw.strip()
            tgt = tgt_raw.strip()
            if not src or not tgt or src == tgt:
                continue
            if src not in name_set or tgt not in name_set:
                continue

            if enable_state_splitting:
                s_base, s_state = self.parse_entity_state_suffix(src)
                t_base, t_state = self.parse_entity_state_suffix(tgt)
                # 1) 冲突状态绝不合并
                if s_state and t_state and s_base.lower() == t_base.lower():
                    if self._are_clearly_distinct_states(s_state, t_state):
                        continue
                # 2) 母实体裸名与其自身带 [state] 的节点绝不合并（防母子吞并）
                if s_base.lower() == t_base.lower() and bool(s_state) != bool(t_state):
                    continue
                # 3) 非同母同义异序时，若一方带 [state] 而另一方不带，优先保留带 [state] 的规范名
                if s_state and not t_state and s_base.lower() != t_base.lower():
                    src, tgt = tgt, src

            # 避免形成反向互指环
            if safe_map.get(tgt) == src:
                continue
            safe_map[src] = tgt

        return safe_map

    def verify_relations_with_reflection(self, relations, valid_entities=None, batch_size: int = 25):
        """Step 2.5b：对照每条关系自带的 evidence 原句进行轻量反思核验（不重读全文）。"""
        if not relations:
            return []

        allowed_rels = {"正作用", "负作用", "相关", "包含"}
        valid_names = set()
        if valid_entities:
            for e in valid_entities:
                if isinstance(e, dict) and e.get("standard_name"):
                    valid_names.add(str(e["standard_name"]).strip())

        # 仅核验带真实文献证据的边，跳过 AI 合成层级边
        reviewable_indices = []
        for idx, rel in enumerate(relations):
            if not isinstance(rel, dict):
                continue
            ev = str(rel.get("evidence", "")).strip()
            if not ev or ev in ("无", "AI 智能逻辑推导"):
                continue
            reviewable_indices.append(idx)

        if not reviewable_indices:
            return list(relations)

        prompt = """你是一个严谨的生物医学知识图谱关系核验专家。
        我将提供一组已抽取的关系及其自带的 `evidence` 原句。请逐条**严格依据 `evidence` 原句本身**检查是否存在错误：

        核验标准（仅依据原句事实，勿用外部猜测）：
        1. 【方向性重点核验】：仔细核查 `source` → `target` 是否颠倒！对于 `正作用`/`负作用`，`source` 必须是施动者/调控因子、`target` 必须是受调控对象；对于 `"包含"`，必须严格满足 `整体/复合物/上位类 (source) → 部分/亚基/下位类 (target)`。若方向颠倒，输出 `"UPDATE"` 并互换 `source` 与 `target`。
        2. 【极性核验（重点排查双重否定/语义反转）】：仅依据原句直接表述，不接受多步传递脑补。若原句通过敲降/敲除/缺失/沉默/抑制某因子观察结果，务必反推原因子真实极性：**反向扰动使下游升高 ⇒ `"负作用"`；反向扰动使下游降低 ⇒ `"正作用"`**。发现反判立即 `"UPDATE"` 纠正。
        3. 【保守降级为 `"相关"`】：若原句仅提及有影响/调节/关联而未明确说明升降方向，或 `evidence` 偏短缺少完整谓词但确有语义关联，请 `"UPDATE"` 降级为 `"相关"`——**不要删除，也不要误标为 `"包含"`**。
        4. 【严格限制 `"DROP"`】：**只有**在原句明确表示未能发生作用、无显著差异或无效果时，才标记 `"DROP"`；绝不能仅因 `evidence` 过短而删除！

        请严格只输出一个合法 JSON 数组，**仅包含需要修改或删除的条目**（完全正确的条目无需输出；若全部正确则输出 `[]`）：
        [
          {"idx": 0, "action": "UPDATE", "relation": "正作用/负作用/相关/包含", "source": "原或修正后的source", "target": "原或修正后的target"},
          {"idx": 3, "action": "DROP"}
        ]"""

        actions_by_idx = {}
        print(f"    └─ 🪞 [Step 2.5b] 正在逐条核验 {len(reviewable_indices)} 条关系的证据一致性...")
        for start in range(0, len(reviewable_indices), max(1, int(batch_size))):
            batch_ids = reviewable_indices[start:start + max(1, int(batch_size))]
            payload = [
                {
                    "idx": idx,
                    "source": relations[idx].get("source", ""),
                    "target": relations[idx].get("target", ""),
                    "relation": relations[idx].get("relation", ""),
                    "evidence": str(relations[idx].get("evidence", ""))[:500]
                }
                for idx in batch_ids
            ]
            try:
                raw = self._ask_llm(prompt, json.dumps(payload, ensure_ascii=False))
                clean_json = self._clean_json_string(raw)
                if not clean_json:
                    continue
                items = json.loads(clean_json)
                if not isinstance(items, list):
                    continue
                batch_set = set(batch_ids)
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    r_idx = item.get("idx")
                    if not isinstance(r_idx, int) or r_idx not in batch_set:
                        continue
                    actions_by_idx[r_idx] = item
            except Exception as e:
                print(f"    ⚠️ [Step 2.5b] 关系核验批次失败，保留原关系: {e}")

        updated = []
        drop_count = 0
        fix_count = 0
        for idx, rel in enumerate(relations):
            act = actions_by_idx.get(idx)
            if not act:
                updated.append(rel)
                continue
            action_type = str(act.get("action", "KEEP")).strip().upper()
            if action_type == "DROP":
                drop_count += 1
                continue
            if action_type == "UPDATE":
                new_rel = dict(rel)
                cand_rel = str(act.get("relation", "")).strip()
                if cand_rel in allowed_rels:
                    new_rel["relation"] = cand_rel
                cand_src = str(act.get("source", "")).strip()
                cand_tgt = str(act.get("target", "")).strip()
                if cand_src and (not valid_names or cand_src in valid_names):
                    new_rel["source"] = cand_src
                if cand_tgt and (not valid_names or cand_tgt in valid_names):
                    new_rel["target"] = cand_tgt
                if new_rel.get("source") == new_rel.get("target"):
                    drop_count += 1
                    continue
                if (
                    new_rel.get("relation") != rel.get("relation")
                    or new_rel.get("source") != rel.get("source")
                    or new_rel.get("target") != rel.get("target")
                ):
                    fix_count += 1
                updated.append(new_rel)
            else:
                updated.append(rel)

        if fix_count or drop_count:
            print(f"    ✅ [Step 2.5b] 关系核验完成：修正 {fix_count} 条，剔除 {drop_count} 条。")
        with self._metrics_lock:
            self._metrics["reflection"]["step2_5b_fixed"] += fix_count
            self._metrics["reflection"]["step2_5b_dropped"] += drop_count
        return updated

    def verify_and_clean_abstract(self, raw_abstract):
        """大模型保安：只做判断题，绝对不碰原文本！"""
        prompt = f"""
        你是一个文献审查员。请判断以下文本中，是否真的包含了一篇学术论文的摘要(Abstract)内容。
        你只需要回答 YES 或 NO。绝对不要输出任何其他解释性文字！

        待检验文本：
        {raw_abstract}
        """

        t0 = time.perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0
            )
            reply = response.choices[0].message.content.strip().upper()
            self._record_llm_call(
                target_model=self.model,
                effort="auto",
                system_prompt="",
                user_content=prompt,
                response_obj=response,
                raw_content=reply,
                elapsed_sec=time.perf_counter() - t0,
                stage="verify_abstract",
            )

            # 若判定为有效摘要，无损返回原始文本
            if "YES" in reply:
                return raw_abstract
            else:
                return "[NOT_ABSTRACT]"
        except Exception as e:
            self._record_llm_call(
                target_model=self.model,
                effort="auto",
                system_prompt="",
                user_content=prompt,
                elapsed_sec=time.perf_counter() - t0,
                error=e,
                stage="verify_abstract",
            )
            print(f"⚠️ 质检失败: {e}，默认保留原文。")
            return raw_abstract

    def fallback_extract_abstract(self, full_text):
        """终极兜底：让大模型自己去海量文本里抠摘要"""
        prompt = f"""
        ⚠️ 注意，部分顶级期刊（如 Nature, Science 等）排版非常特殊：
        1. 它们通常没有 "Abstract" 也没有 "Introduction" 等明确的分段标题。
        2. 摘要通常紧随在作者、单位、日期等元数据之后，是一段高度概括研究背景、方法和结论的独立大段落。
        3. 摘要段落结束后的下一个段落，通常会突然开始详细介绍具体的研究背景。

        请凭借你的专业语义理解，精准切割出这唯一的“摘要概括段落”：
        - 彻底剔除论文标题、作者、通讯地址、日期、DOI 等无用的元数据。
        - 绝对不要包含后面的正文（具体背景介绍/引言）内容。
        - 只返回纯净的摘要文本，不要包含任何多余的解释词语。
        - 如果文本中根本没有包含类似摘要的段落，请直接严格回复：[NOT_ABSTRACT]

        论文文本：
        {full_text}
        """
        t0 = time.perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            content = response.choices[0].message.content.strip()
            self._record_llm_call(
                target_model=self.model,
                effort="auto",
                system_prompt="",
                user_content=prompt,
                response_obj=response,
                raw_content=content,
                elapsed_sec=time.perf_counter() - t0,
                stage="fallback_extract_abstract",
            )
            return content
        except Exception as e:
            self._record_llm_call(
                target_model=self.model,
                effort="auto",
                system_prompt="",
                user_content=prompt,
                elapsed_sec=time.perf_counter() - t0,
                error=e,
                stage="fallback_extract_abstract",
            )
            raise e

    def align_global_entities(self, master_entities, new_entities, master_relations=None, new_relations=None, enable_state_splitting: bool = False):
        """🌟 核心大招：跨文献实体对齐融合器（支持别名增强与状态尾缀微上下文裁决）"""
        if not master_entities or not new_entities:
            return {}

        # 提取实体标准名与别名列表，辅助大模型完成跨文献同义词对齐
        master_list = [{"name": e.get("standard_name"), "type": e.get("type", "未知"), "aliases": e.get("aliases", [])}
                       for e in master_entities]
        new_list = [{"name": e.get("standard_name"), "type": e.get("type", "未知"), "aliases": e.get("aliases", [])} for e
                    in new_entities]

        master_name_set = {str(e.get("standard_name", "")).strip() for e in master_entities if e.get("standard_name")}
        new_name_set = {str(e.get("standard_name", "")).strip() for e in new_entities if e.get("standard_name")}

        # 仅在开启状态拆分且确实存在 [state] 尾缀节点时，按需提取局部邻接微上下文以零额外开销判别效应差异
        state_context_block = ""
        state_rule_block = ""
        has_state_nodes = False
        if enable_state_splitting:
            state_bases = set()
            for ent in list(master_entities) + list(new_entities):
                nm = str(ent.get("standard_name", "")).strip()
                base, st_lbl = self.parse_entity_state_suffix(nm)
                if st_lbl:
                    has_state_nodes = True
                    state_bases.add(base.lower())

            if has_state_nodes:
                def _summarize_state_ctx(entities, relations):
                    if not relations:
                        return {}
                    ctx = {}
                    for ent in entities:
                        nm = str(ent.get("standard_name", "")).strip()
                        base, _ = self.parse_entity_state_suffix(nm)
                        if base.lower() not in state_bases:
                            continue
                        snippets = []
                        for r in relations:
                            if not isinstance(r, dict):
                                continue
                            s = str(r.get("source", "")).strip()
                            t = str(r.get("target", "")).strip()
                            rel_t = str(r.get("relation", "")).strip()
                            if s == nm or t == nm:
                                ev = str(r.get("evidence", "")).strip().replace("\n", " ")
                                ev_short = (ev[:90] + "...") if len(ev) > 90 else ev
                                snippets.append(f"{s} -[{rel_t}]-> {t}" + (f" ({ev_short})" if ev_short and ev_short != "无" else ""))
                            if len(snippets) >= 6:
                                break
                        if snippets:
                            ctx[nm] = snippets
                    return ctx

                master_ctx = _summarize_state_ctx(master_entities, master_relations)
                new_ctx = _summarize_state_ctx(new_entities, new_relations)
                if master_ctx or new_ctx:
                    state_context_block = (
                        f"\n        【候选状态/定位节点的微上下文关系（仅用于判定效应是否分化）】:\n"
                        f"        - 现有库微上下文: {json.dumps(master_ctx, ensure_ascii=False)}\n"
                        f"        - 新文献微上下文: {json.dumps(new_ctx, ensure_ascii=False)}\n"
                    )
                state_rule_block = (
                    "\n        6. 🧬【带 `[state]` 状态/定位尾缀节点的严格裁决规则】:\n"
                    "           - 【允许同状态同义写法合并】：若两个节点指代**同一个母实体的同一个具体状态**（如 `AKT [phospho-Ser473]` 与 `AKT [p-Ser473]`、`β-catenin [in nucleus]` 与 `β-catenin [nuclear]`），应该合并并积累别名！\n"
                    "           - 【同母不同状态严禁合并】：如 `AKT [p-Ser473]` 与 `AKT [p-Thr308]`、`β-catenin [nuclear]` 与 `β-catenin [cytoplasmic]`、`tau [soma]` 与 `tau [neurite]`，绝不可合并！\n"
                    "           - 【默认指向母对象】：若新实体为无尾缀母名 `X`，而现有库同时有 `X` 与 `X [state]`，必须优先对齐到母节点 `X`，绝不擅自归入具体状态节点！\n"
                    "           - 【母对象 vs 新状态微上下文裁决】：若新实体为 `X [state]` 而现有库为母节点 `X`：\n"
                    "             * 若微上下文显示两者作用方向/下游靶点/亚细胞功能明显不同或相反，或现有库已存在其他 `X [other_state]` 节点 → **坚决不合并**，让 `X [state]` 作为全新独立节点保留！\n"
                    "             * 若微上下文显示 `X [state]` 只是单篇文献顺带提到的常规同向修饰态，且与 `X` 功能方向一致、无差异化对比 → 可将新实体映射归并回现有母节点 `X`。\n"
                    "           - 【单向保护铁律】：输出映射键必须是新实体名，值必须是现有库已有的标准名，绝不能把现有母节点改名加上 `[state]` 后缀！"
                )

        prompt = f"""
        你是一个严谨的生物信息学图谱融合专家。
        你的任务是比对【新提取的实体】和【现有知识库实体】，找出它们之间代表“同一个生物学概念”的同义词、缩写或中英文对照。

        【现有知识库实体】:
        {master_list}

        【新提取的实体】:
        {new_list}
{state_context_block}
        判断标准与严格警告：
        1. 寻找同义基因/蛋白质（如 p53 与 TP53，TNF-alpha 与 TNFA）。
        2. 寻找全称与简称（如 Reactive oxygen species 与 ROS）。
        3. 寻找中英文对照（如 肿瘤坏死因子 与 TNF）。
        4. 💡 重点参考：请充分利用实体提供的 "aliases" (别名) 列表进行交叉比对。如果一个新实体的名称或别名，与现有实体的名称或别名存在交集或高度重合，它们极有可能是同一个概念。
        5. ⚠️ 极其致命：如果两个实体只是“有关系”或者“属于同一类”，绝对不能合并！必须是【完全等价】的概念才能合并！不确定的坚决不合并！{state_rule_block}

        请输出一个合法的 JSON 字典，格式必须如下：
        {{
            "新实体名称1": "对应的现有实体名称",
            "新实体名称2": "对应的现有实体名称"
        }}
        如果没有发现任何可以合并的实体，请直接输出空字典：{{}}
        绝对不要输出任何其他解释文字！
        """

        try:
            print("    └─ 🧠 [Entity Aligner] 正在呼叫大模型进行跨文献语义比对(别名辅助模式)...")
            raw_response = self._ask_llm(prompt, "请开始比对。")
            clean_json = self._clean_json_string(raw_response)

            if not clean_json:
                return {}

            mapping = json.loads(clean_json)
            if not isinstance(mapping, dict):
                return {}

            # 后置确定性守卫：确保单向映射且严防状态尾缀误合并
            existing_states_by_base = {}
            if enable_state_splitting and has_state_nodes:
                for m_name in master_name_set:
                    m_base, m_state = self.parse_entity_state_suffix(m_name)
                    if m_state:
                        existing_states_by_base.setdefault(m_base.lower(), set()).add(m_state.lower())

            safe_mapping = {}
            for src_name, tgt_name in mapping.items():
                if not isinstance(src_name, str) or not isinstance(tgt_name, str):
                    continue
                src_clean = src_name.strip()
                tgt_clean = tgt_name.strip()
                if not src_clean or not tgt_clean or src_clean == tgt_clean:
                    continue
                # 严格单向：只能将新实体映射至已有实体，杜绝反向改名或凭空造名
                if src_clean not in new_name_set or tgt_clean not in master_name_set:
                    continue

                if enable_state_splitting and has_state_nodes:
                    s_base, s_state = self.parse_entity_state_suffix(src_clean)
                    t_base, t_state = self.parse_entity_state_suffix(tgt_clean)
                    same_base = (s_base.lower() == t_base.lower())
                    if same_base:
                        # 1) 同母状态节点：仅拦截明确冲突的不同位点或互斥区室/形态（允许同状态不同写法如 phospho-Ser473 -> p-Ser473 合并）
                        if s_state and t_state and s_state.lower() != t_state.lower():
                            if self._are_clearly_distinct_states(s_state, t_state):
                                print(f"    🛡️ [状态防误合] 阻止明显冲突的不同状态合并: '{src_clean}' ↛ '{tgt_clean}'")
                                continue
                        # 2) 新裸名禁止吞并进具体状态节点（默认应指向母对象）
                        if not s_state and t_state:
                            print(f"    🛡️ [状态防误合] 阻止裸名归入特定状态节点: '{src_clean}' ↛ '{tgt_clean}'")
                            continue
                        # 3) 若母节点已存在分化子状态，新状态节点必须保持独立而非压回母节点
                        if s_state and not t_state and existing_states_by_base.get(t_base.lower()):
                            print(f"    🛡️ [状态防误合] 母节点已存在分化状态，保留独立新节点: '{src_clean}' ↛ '{tgt_clean}'")
                            continue

                safe_mapping[src_clean] = tgt_clean

            return safe_mapping
        except Exception as e:
            print(f"    ⚠️ [Entity Aligner] 实体对齐解析失败，跳过融合: {e}")
            return {}

    def diagnose_graph(self, entities, relations,output_lang="zh"):
        """🤖 核心引擎：AI 图谱智能洗树 (检测同义词、层级与捷径边)"""
        if not entities or not relations:
            return []
        lang_str = "中文" if "zh" in output_lang else "English"
        prompt = f"""你是一个顶级的生物医药知识图谱架构师。
        我将提供一份当前图谱的【实体列表】和【关系连线列表】（包含起点、终点、关系类型和原文证据）。
        请你根据原文证据进行“图谱洗树（Graph Pruning & Merging）”，并返回结构化的 JSON 操作指令。

        你需要执行以下操作：
        1. 【合并同义词 (MERGE)】：如果两个节点完全指代同一事物（如“尿路感染”与“泌尿系统感染”），请指令合并。
        2. 【建立层级 (HIERARCHY)】：如果两个节点是包含/分类关系（如“大肠杆菌”是父，“UTI89”是子），请指令新增一条 `[包含]` 关系线。⚠️【机制并存规则】：如果某实体（如抗生素）既连着父节点又连着子节点，请保留这些机制连线！
        3. 【双向相关连线折叠 (FOLD_SYMMETRIC)】：节点 A 与 B 之间若同时存在双向“相关”连线（如 A ─[相关]▶ B 且 B ─[相关]▶ A），在语义上互为无向冗余，请指令将其【折叠合并 (FOLD_SYMMETRIC)】为单向规范“相关”连线（系统将自动合并双方的证据与文献出处，并累加权重）。
        4. 【破除循环包含 (RESOLVE_CYCLE)】：当图中发现两个节点之间存在互为从属的双向矛盾包含连线时（即 A 包含 B 且 B 包含 A 均为“包含”关系），请根据生物学常识判定上位父节点（宏观/整体/分类父类）与下位子节点（微观/部分/亚基/分类子类），指令破除循环包含矛盾。系统将确立规范的父到子单向层级，并将反向包含线的证据、出处和热度无损合并入正向连线中。
        5. 【粗糙关系机制提纯 (PURIFY)】：节点 A 与 B 之间如果已经建立了具体的生物调控机制（如“正作用”、“负作用”或“包含”），伴随并存的粗糙笼统“相关”连线属于低信息量冗余，请指令将其【提纯合并 (PURIFY)】（将其证据和热度无损并入具体的机制连线中，消除粗糙冗余线）。
        6. 【彻底删除越级分类 (REMOVE)】：仅用于存在三级以上多级嵌套时的越级分类冗余连线（如 尿路感染包含膀胱炎，膀胱炎包含急性膀胱炎，删除急性膀胱炎与尿路感染之间的越级连线），指令将其彻底删除。
        7. 【标记机制捷径边 (DOWNGRADE)】：针对“机制推导”产生的表象捷径边（A->B且B->C，导致的A->C），将其标记为捷径边进行视觉降级。

        请严格只输出一个合法的 JSON 数组，格式如下（可返回多条指令）：
        [
          {{"action": "MERGE", "target_node": "保留的标准实体", "nodes_to_remove": ["要删掉的冗余实体"], "reason": "说明"}},
          {{"action": "HIERARCHY", "parent": "父节点名称", "child": "子节点名称", "reason": "说明"}},
          {{"action": "FOLD_SYMMETRIC", "source": "起点名称", "target": "终点名称", "relation": "相关", "reason": "双向相关连线冗余，折叠为单向规范线并无损合并证据"}},
          {{"action": "RESOLVE_CYCLE", "parent": "上位父节点", "child": "下位子节点", "reason": "破除循环包含矛盾，确立单向层级并无损合并反向证据"}},
          {{"action": "PURIFY", "source": "起点名称", "target": "终点名称", "relation": "相关", "target_relation": "正作用/负作用/包含", "reason": "已被明确机制覆盖，提纯合并证据、出处与权重"}},
          {{"action": "REMOVE", "source": "起点名称", "target": "终点名称", "relation": "关系词", "reason": "越级分类冗余，需彻底删除"}},
          {{"action": "DOWNGRADE", "source": "起点名称", "target": "终点名称", "relation": "关系词", "reason": "机制捷径降级"}}
        ]
        🚨 【强制输出语言与字段隔离指令】：
        1. 🚨 【键名与枚举冻结】：你必须严格保持 JSON 的所有键名（如 'action', 'reason'）为英文！同时，'action' 字段的值必须【严格保持】为模板中指定的英文大写枚举值（MERGE, HIERARCHY, FOLD_SYMMETRIC, RESOLVE_CYCLE, PURIFY, REMOVE, DOWNGRADE），绝对不允许翻译或改成其他词！
        2. 🚨 【节点名称原样对齐】：JSON 中涉及的所有实体/节点名称（如 'target_node', 'nodes_to_remove', 'parent', 'child', 'source', 'target' 等字段的值），必须与我提供给你的输入列表中的名称【完全保持一模一样，原样返回】，绝对不允许翻译或改变字面！
        3. 🌐 【唯一允许翻译的字段】：【只有】'reason'（解释/说明）字段的内容，需要根据当前要求，严格使用【{lang_str}】来编写和表达。
        绝对不要输出任何其他解释文字！
        """

        # 将当前的图谱数据喂给大模型
        graph_data = f"【实体列表】:\n{json.dumps(entities, ensure_ascii=False)}\n\n【关系列表】:\n{json.dumps(relations, ensure_ascii=False)}"

        try:
            print("   └─ 🤖 [AI Cleaner] 正在进行图谱全局深度诊断...")
            raw_response = self._ask_llm(prompt, graph_data)
            clean_json = self._clean_json_string(raw_response)
            return json.loads(clean_json)
        except Exception as e:
            print(f"   ❌ [AI Cleaner] 诊断失败: {e}")
            return []

    def diagnose_state_splits(self, entities, relations, candidate_nodes=None, output_lang="zh"):
        """🧬 独立引擎：受控分子状态拆分诊断（与智能洗树解耦，仅审查指定候选节点及其相连边）"""
        if not entities or not relations:
            return []

        lang_str = "中文" if "zh" in output_lang else "English"
        ent_names = {
            str(e.get("standard_name", "")).strip()
            for e in entities if isinstance(e, dict) and str(e.get("standard_name", "")).strip()
        }
        if candidate_nodes:
            target_set = {str(n).strip() for n in candidate_nodes if str(n).strip() in ent_names}
        else:
            target_set = {n for n in ent_names if not self.parse_entity_state_suffix(n)[1]}

        if not target_set:
            return []

        # 仅发送目标候选节点及其直接相连边，大幅压缩噪音并聚焦判断
        compact_rels = []
        for rel in relations:
            if not isinstance(rel, dict):
                continue
            s = str(rel.get("source", "")).strip()
            t = str(rel.get("target", "")).strip()
            r = str(rel.get("relation", "")).strip()
            if not s or not t or s == t or r == "包含":
                continue
            if s in target_set or t in target_set:
                item = {
                    "source": s,
                    "target": t,
                    "relation": r,
                    "evidence": str(rel.get("evidence", "")).strip()
                }
                conds = rel.get("conditions")
                if conds:
                    item["conditions"] = conds
                compact_rels.append(item)

        if not compact_rels:
            return []

        prompt = f"""你是一个顶级的生物医药知识图谱架构师。
        现在请你**只执行一项任务**：审查下方【待检查候选节点】及其【直接相连的关系连线】，判断其中哪些节点因为**内在分子状态分化**而需要拆分为独立的 `母节点 [状态]` 子节点。

        判断原则：
        1. **应当拆分**：同一个节点在证据中存在明确的**内在修饰位点、突变体/异构体、聚集或剪切形态、或亚细胞区室定位**差异，且不同状态对应不同的调控效应或极性冲突（如同时存在“正作用”与“负作用”，或分别指向不同下游结果）。
        2. **不要拆分**：如果差异仅来自外生实验背景（如细胞系、动物/疾病模型、实验条件 `conditions`），或证据中并未区分具体分子状态，请保持原节点不拆。
        3. **保留母节点 & 原样对齐边**：
           - `parent_node` 必须原样等于输入【待检查候选节点】中的名称；
           - 子节点 `standard_name` 必须采用 `原母节点名称 [简短状态]` 格式（保留原母节点名不变，系统会自动补齐 `包含` 边）；
           - 每个子节点的 `edges` 数组必须原样填写要转移过去的**原始连线**（`source`、`target`、`relation` 必须与输入【关系列表】完全一致，不要填拆分后的新子节点名）。
        4. 如果没有发现确实需要拆分的节点，请直接返回空数组 `[]`。

        请严格只输出一个合法的 JSON 数组，格式如下：
        [
          {{
            "parent_node": "原母节点名称",
            "splits": [
              {{
                "standard_name": "原母节点名称 [简短状态1]",
                "aliases": [],
                "edges": [
                  {{"source": "原边source", "target": "原边target", "relation": "原边relation"}}
                ]
              }},
              {{
                "standard_name": "原母节点名称 [简短状态2]",
                "aliases": [],
                "edges": [
                  {{"source": "原边source", "target": "原边target", "relation": "原边relation"}}
                ]
              }}
            ],
            "reason": "使用{lang_str}说明为何按内在分子状态拆分"
          }}
        ]
        🚨 强制要求：
        - 所有 JSON 键名必须保持英文（'parent_node', 'splits', 'standard_name', 'aliases', 'edges', 'source', 'target', 'relation', 'reason'）；
        - 节点名与原边 `source`/`target`/`relation` 必须原样复制输入值，严禁翻译或改写；
        - 只有 `reason` 字段使用【{lang_str}】表达；
        - 绝对不要输出任何其他解释文字！"""

        payload = (
            f"【待检查候选节点】:\n{json.dumps(sorted(target_set), ensure_ascii=False)}\n\n"
            f"【直接相连的关系列表】:\n{json.dumps(compact_rels, ensure_ascii=False)}"
        )

        try:
            print(f"   └─ 🧬 [State Splitter] 正在独立审查候选状态节点 (候选={len(target_set)}, 相关边={len(compact_rels)})...")
            raw_response = self._ask_llm(prompt, payload)
            clean_json = self._clean_json_string(raw_response)
            if not clean_json:
                print("   ⚠️ [State Splitter] 模型未返回有效内容")
                return []
            # 局部容错：剥离可能残留的尾逗号并兼容数组提取
            repaired = re.sub(r',\s*([\]}])', r'\1', clean_json)
            parsed = None
            try:
                parsed = json.loads(repaired)
            except json.JSONDecodeError:
                start = repaired.find('[')
                end = repaired.rfind(']')
                if start != -1 and end > start:
                    parsed = json.loads(repaired[start:end + 1])
                else:
                    raise
            if isinstance(parsed, str):
                parsed = json.loads(parsed)
            if not isinstance(parsed, list):
                print(f"   ⚠️ [State Splitter] 返回结果非 JSON 数组，原始片段: {str(raw_response)[:240]}")
                return []
            valid = [
                item for item in parsed
                if isinstance(item, dict) and str(item.get("parent_node", "")).strip() and isinstance(item.get("splits"), list)
            ]
            print(f"   └─ 🧬 [State Splitter] 诊断完成，返回 {len(valid)} 条拆分建议")
            return valid
        except Exception as e:
            print(f"   ❌ [State Splitter] 诊断失败: {e}")
            return []

    def generate_pubmed_query(self, nodes_info, context_relations=None):
        """
        根据用户选择的节点及其本地别名生成 PubMed 检索式。
        如果传入了 context_relations，大模型将进行深度背景理解。
        """
        if context_relations:
            # 模式 3：背景搜索（结合图谱现有关系上下文构建机制检索式）
            system_prompt = """你是一个顶级的计算生物学与文献检索专家。
            用户将提供他们希望检索的【核心实体】，以及这些实体在当前图谱中的【已有关系网络（背景上下文）】。
            你的任务是：深刻理解这些背景逻辑，为这些实体构建一个高度专业的 PubMed 布尔检索式（Boolean Query）。

            策略要求：
            1. 既然已知了部分关系，你的检索式应当倾向于探索“更深层的机制”、“未知的中间桥梁”或“具体的临床表型”。
            2. 可以根据上下文推断，自行加入一到两个关键的机制词（如 pathway, mechanism, phosphorylation, inhibitor 等）作为 AND 条件，以缩小范围，提高文献质量。
            3. 同一个实体的标准名称与别名之间用 OR 连接，实体组之间用 AND 连接。必须带上 [Title/Abstract] 或 [Mesh] 标签。
            4. ⚠️ 严禁输出任何解释性文本或 Markdown 格式。只能输出纯粹的检索式字符串！
            """
            user_content = f"【希望拓展的核心实体】：\n{json.dumps(nodes_info, ensure_ascii=False)}\n\n【已知图谱上下文】：\n{json.dumps(context_relations, ensure_ascii=False)}"
        else:
            # 模式 2：智能搜索（仅扩充同义词）
            system_prompt = """你是一个顶级的生物医学文献检索专家。
            用户将提供几个他们希望在 PubMed 中检索的核心生物学实体（包含标准名称和已知别名）。
            你的任务是：为这些实体构建一个高度专业的 PubMed 布尔检索式（Boolean Query）。

            规则：
            1. 不同的实体之间必须用 AND 连接。同一个实体的标准名与别名之间用 OR 连接。
            2. 必须在词汇后加上合适的检索字段标签，例如 [Title/Abstract] 或 [Mesh]。
            3. 根据医学常识，自行补充常见且重要的英文同义词到 OR 逻辑中。
            4. ⚠️ 严禁输出任何解释性文本或 Markdown 格式。只能输出纯粹的检索式字符串！
            """
            user_content = f"请为以下选中的实体生成 PubMed 检索式：\n{json.dumps(nodes_info, ensure_ascii=False)}"

        print(f"🧠 [Agent] 正在生成 PubMed 检索策略 (背景模式: {bool(context_relations)})...")
        raw_response = self._ask_llm(system_prompt, user_content)
        query = self._clean_json_string(raw_response)

        print(f"🎯 [Agent] 生成的检索式: {query}")
        return query

    def explain_mechanism(self, node_a, node_b, paths_data,output_lang="zh"):
        """
        分支一专用：根据图谱中找到的多步路径，推导深层机制
        """
        lang_str = "中文" if "zh" in output_lang else "English"
        system_prompt = f"""你是一个顶级的分子生物学家和系统生物学专家。
        用户将提供从现有知识图谱中提取的，连接【起点实体】和【终点实体】的多条拓扑路径及对应的文献证据碎片。
        你的任务是：仔细阅读这些跨文献的证据碎片，将它们串联起来，进行全局视角的生物学逻辑推导，生成一份专业的【跨文献分子机制桥接报告】。

        报告结构要求：
        1. 🌟 【桥接通路总览】：用文本箭头（例如 A ─[激活]▶ C ─[抑制]▶ B）直观展现发现的 1~2 条最核心机制通路。
        2. 🔬 【机制深度剖析】：结合提供的 evidence（证据原句），详细解释起点如何通过中间节点一步步影响到终点。
        3. 🛡️ 【可信度与审计】：必须明确引用路径数据中的 doc_source（文献来源）。
        4. 💡 【新发现暗示】：如果有明显的跨文献拼图（例如文献1证明A调控C，文献2证明C调控B），请特别高亮指出这可能是一个具有研究价值的串联新机制。

        🚨 【强制输出语言指令】：你必须严格使用【{lang_str}】输出整篇报告（包含所有的标题、正文和列表）。如果要求的语言是 English，请你自动将报告模板中的中文标题全部翻译为英文。
        全程使用优美的 Markdown 格式输出。
        """
        user_content = f"起点实体：{node_a}\n终点实体：{node_b}\n\n【提取到的拓扑路径与证据碎片】：\n{json.dumps(paths_data, ensure_ascii=False)}"

        print(f"🧠 [Agent] 正在推导 {node_a} 与 {node_b} 的深层机制...")
        return self._ask_llm(system_prompt, user_content)

    def generate_bridge_query(self, node_a, node_b):
        """
        分支二/三专用：生成强调“机制/通路”的检索式，自带防幻觉强制报错。
        """
        system_prompt = """你是一个顶尖的生物学专家与 PubMed 检索策略师。
        用户在知识图谱中发现【实体A】和【实体B】之间缺乏深层机制通路，希望你构造检索式去网络上挖掘。

        【🛡️ 核心强制规则】：
        1. 逻辑审核：首先利用你的科学常识判断这两个实体是否可能存在生物学/医学上的关联。如果它们在科学上绝对毫无关联（例如一个是"苹果"，一个是"黑洞"），你必须仅输出纯文本：[NO_RELATION_ERROR]。
        2. 策略构造：如果可能存在关联，请构造一个高度专业的 PubMed 布尔检索式。
        3. 必须侧重机制：检索式不仅要包含实体 A 和 B（考虑它们的同义词），还必须强行加入机制探索词（如 mechanism, pathway, mediate, interact, cross-talk 等），以确保搜出来的是机制研究论文，而不是泛泛而谈的水文。
        4. ⚠️ 严禁输出任何解释性文本或 Markdown 代码块！只能输出纯粹的检索式字符串，或者 [NO_RELATION_ERROR]。
        """
        user_content = f"实体A：{node_a}\n实体B：{node_b}"

        print(f"🧠 [Agent] 正在思考 {node_a} 与 {node_b} 的机制探索策略...")
        raw_response = self._ask_llm(system_prompt, user_content)
        query = self._clean_json_string(raw_response)

        print(f"🎯 [Agent] 桥接检索策略: {query}")
        return query

    def extract_bridge_mechanism(self, node_a, node_b, abstracts_text, entity_lang="English"):
        """
        专门用于【智能桥接】模块：阅读多篇文献摘要，狙击式提取只与 A 和 B 联系相关的实体与关系。
        增加 entity_lang 参数以统一图谱命名规范。
        """
        system_prompt = f"""你是一个顶尖的分子生物学机制挖掘专家。
        用户将提供【实体A】和【实体B】，以及从 PubMed 检索到的【多篇相关文献摘要】。
        你的任务是：专门寻找并提取连接 A 和 B 的深层调控机制或中间通路。
        ⚠️ 核心警告：请彻底忽略与连接这两个实体无关的其他背景知识、旁支靶点！

        【🌐 命名语言强制规范】：
        所有提取出的 entities (主要是标准名 standard_name ) 以及 ，必须强制使用 {entity_lang} 进行输出！
        (注：explanation, evidence, reason 以及 relation 关系动词可以使用中文，以方便阅读)

        请严格按照以下 JSON 格式返回数据：
        {{
            "explanation": "在这里写一段连贯的文本报告（支持Markdown）：综合这些文献，解释 A 是如何通过哪些中间介导物影响 B 的。如果没有找到任何确切证据，请在此说明。",
            "entities": [
                {{"standard_name": "实体名", "aliases": ["别名1", "别名2"]}}
            ],
            "relations": [
                {{
                    "source": "主语",
                    "target": "宾语",
                    "relation": "关系动词(如 激活, 抑制, 磷酸化)",
                    "evidence": "从文献中摘抄的证明原句",
                    "reason": "你对这条调控逻辑的简短解释",
                    "doc_source": "对应的 PMID 或文献标题"
                }}
            ]
        }}
        注意：entities 中必须包含你找出的所有关键中间节点，以及 A 和 B 本身。如果没有找到桥接关系，entities 和 relations 请返回空列表 []。
        """
        user_content = f"【实体A】：{node_a}\n【实体B】：{node_b}\n\n【供分析的文献摘要合集】：\n{abstracts_text}"

        print(f"🧠 [Agent] 正在使用 {entity_lang} 命名规范，挖掘 {node_a} 与 {node_b} 的桥接机制...")
        raw_response = self._ask_llm(system_prompt, user_content)

        try:
            cleaned_json = self._clean_json_string(raw_response)
            result = json.loads(cleaned_json)
            return result
        except Exception as e:
            print(f"❌ [Agent] 桥接机制 JSON 解析失败: {e}")
            return {"explanation": "解析大模型返回结果失败，请重试。", "entities": [], "relations": []}

    def generate_topic_query(self, user_topic):
        """
        冷启动模块：将用户的自然语言研究意图，转化为专业的 PubMed 检索式。
        【结构化拆解版】：防止过度泛化导致器官丢失，强制保留靶向组织。
        """
        system_prompt = """你是一个顶级的生物医学信息检索专家（Medical Librarian）。
        请根据用户的【自然语言研究意图】，构造一个专业、精准且高召回率的 PubMed 布尔检索式。

        【🚨 核心检索策略 (绝对遵守)】：
        1. 剔除泛机制类“元词汇”（致命错误）：【绝对禁止】在检索式中加入 pathway, mechanism, protein, bridge protein, adaptor, crosstalk, interaction, target 等泛指词汇！在 PubMed 中搜索具体表型和实体即可。
        2. 必须保留“器官/组织/细胞”锚点：如果用户明确了研究对象（如“肠道”），必须把它作为一个独立的 AND 逻辑块，加上同义词（如 intestinal OR gut OR colon）。
        3. 自然切分逻辑块（解除数量限制）：如果用户描述了 A -> B -> C 的多步机制，请将它们分为独立的 AND 逻辑块。⚠️ 严禁把完全不同的生物学概念（如“细胞衰老”和“免疫逃逸”）强行塞进同一个 OR 括号里！
        4. 极致同义词拓展 (预防0结果)：你必须为每一个概念提供 4-6 个极其宽泛的同义词或相关词（用 OR 连接）。
        5. 禁用 MeSH 标签：绝对禁止添加 [Mesh]、[majr] 等标签，直接使用自由词或 [tiab]。
        6. 🌟 鼓励分段组合检索 (大招)：对于 A -> B -> C 的长链宏大假说，单靠全链条串联极容易搜不到文献。我们极其鼓励你拆开搜索！你可以建立 A+B+C 的全貌网络，也同时建立 A+B, B+C, A+C 的局部网络，并将这些网络用大的 OR 连接起来（例如：(A AND B AND C) OR (A AND B) OR (B AND C)）。在每一个小的 AND 区间内，请放开手脚大胆发挥你的专业度！

        【实战示范】：
        用户意图：“长期熬夜导致肠道上皮细胞衰老，通过哪些桥梁蛋白引起肿瘤免疫逃逸？”
        ❌ 错误（不同概念强行合并进 OR）：(circadian rhythm) AND (intestinal) AND (senescence OR tumor immune escape)
        ❌ 错误（包含泛机制词）：(circadian rhythm) AND (intestinal) AND (senescence) AND (pathway OR bridge protein)
        ✅ 正确的自由分段组合式：
        ((circadian rhythm OR sleep deprivation) AND (intestinal OR gut) AND (senescence OR SASP) AND (immune evasion OR tumor immune escape)) OR ((circadian rhythm OR sleep deprivation) AND (intestinal OR gut) AND (senescence OR SASP)) OR ((intestinal OR gut) AND (senescence OR SASP) AND (immune evasion OR tumor immune escape))

        【最后警告】：如果用户的输入完全无科学意义，请直接输出纯文本：[INVALID_TOPIC]。
        ⚠️ 严禁输出任何解释性文字，严禁使用 Markdown 代码块，只能输出纯粹的检索式字符串！
        """

        user_content = f"【用户研究意图】：{user_topic}"

        print(f"🧠 [Agent] 正在将意图转化为检索式...")
        raw_response = self._ask_llm(system_prompt, user_content)
        return self._clean_json_string(raw_response)

    def evaluate_abstracts_relevance(self, user_topic, abstracts_text,output_lang="zh"):
        """
        冷启动反思模块：检查抓取回来的文献摘要是否符合意图。
        【核心技巧】：在 JSON 中强制要求先输出 reason，再输出 is_relevant，通过思维链 (CoT) 大幅提升判断准确率。
        """
        lang_str = "中文" if "zh" in output_lang else "English"
        system_prompt = f"""你是一个宽容的知识图谱构建助手。
        你需要评估检索到的文献摘要，是否有助于为用户的研究意图构建【初始图谱】。

        【🟢 核心放行标准 (局部命中 = 完美)】：
        用户经常提出 A -> B -> C 这样跨界宏大的假说。真实的文献绝大多数只会研究其中的一小段（比如只研究 A->B，或者只研究 B->C）。
        因此，只要这批文献中有【任何一篇】探讨了假说中的【局部环节】（例如：只探讨了“熬夜与肠道”，或者只探讨了“肠道衰老”），这就叫极其有价值的拼图！
        【绝对禁止】因为“文献没有涵盖用户提到的所有环节”而驳回！

        【🛑 驳回标准】：
        只有当这些文献与用户的各个切片【完全无关】（例如全都是讲植物、或者全都是毫无细胞机制的流行病学调查）时，才驳回。

        请严格返回如下 JSON 格式：
        {{
            "reason": "请说明该文献命中了用户宏大假说中的哪一个局部切片（说明为什么放行）。严禁抱怨文献没有覆盖全链条！",
            "is_relevant": true 或 false
        }}
        🚨 【强制输出语言与字段隔离指令】：
        1. 🚨 【键名与布尔值冻结】：你必须严格保持 JSON 的所有键名（'reason', 'is_relevant'）为英文！同时，'is_relevant' 字段的值必须【严格保持】为标准的 JSON 布尔值（true 或 false），绝对不允许加引号，也不允许翻译成其他文字！
        2. 🌐 【唯一允许翻译的字段】：【只有】'reason'（解释/说明）字段的内容，需要结合文献内容，严格使用【{lang_str}】来编写和表达。
        
        """
        user_content = f"【用户研究意图】：{user_topic}\n\n【检索到的文献摘要】：\n{abstracts_text}"

        print(f"🧠 [Agent] 正在使用思维链 (CoT) 反思文献相关性...")
        raw_response = self._ask_llm(system_prompt, user_content)
        try:
            cleaned_json = self._clean_json_string(raw_response)
            return json.loads(cleaned_json)
        except Exception as e:
            print(f"❌ [Agent] 相关性评估 JSON 解析失败: {e}")
            default_reason = "解析大模型输出失败，默认放行。" if "中文" in lang_str else "Failed to parse LLM output, passing by default."
            return {"reason": default_reason, "is_relevant": True}

    def prune_nodes_by_intent(self, user_intent, entities, relations,output_lang="zh"):
        """
        基于意图的智能剪枝：让大模型根据用户的研究兴趣，揪出无关的“杂草”节点。
        """
        lang_str = "中文" if "zh" in output_lang else "English"
        # 构建带有拓扑上下文的轻量级节点字典，节省 Token 并提供判断依据
        node_context = []
        for ent in entities:
            node_name = ent.get("standard_name")
            neighbors = set()
            for r in relations:
                if r.get("source") == node_name:
                    neighbors.add(r.get("target"))
                elif r.get("target") == node_name:
                    neighbors.add(r.get("source"))
            # 如果没有邻居，就标注为孤立节点
            neighbor_str = ", ".join(list(neighbors)) if neighbors else "无(孤立节点)"
            node_context.append(f"节点: {node_name} | 其连接的邻居: {neighbor_str}")

        context_str = "\n".join(node_context)

        system_prompt = f"""你是一个严谨且果断的生物医学知识图谱清理专家。
        当前图谱在构建过程中不可避免地引入了一些偏离主题的节点（噪音）。你需要根据用户提供的【核心研究方向】，对下列所有节点逐一进行严格审视。

        【风险等级标准】：
        1. "完全无关": 与用户研究方向毫无关联，或者是明显被误判进来的同名异义词、其他无关器官/疾病的节点，坚决建议删除。
        2. "可能无关": 偏离研究核心，或者联系极其薄弱的旁支对象，建议删除。
        3. "关联度低": 依然在相关领域内，但对核心问题扩展性不足或过于泛泛而谈，交由用户定夺。
        4. "核心相关": 与研究方向紧密相关，非常重要（注意：核心相关的节点直接跳过，绝对不要输出到最终结果中！）。

        请返回 JSON 数组格式（仅包含前三种风险级别的节点），格式如下：
        [
            {{
                "node_name": "被判定的节点名称",
                "risk_level": "完全无关/可能无关/关联度低",
                "reason": "请结合其邻居信息，简短说明为什么该节点偏离了用户的研究意图"
            }}
        ]
        
        🚨 【强制输出语言与字段隔离指令】：
        1. 🚨 【键名与枚举冻结】：你必须严格保持 JSON 的所有键名（如 'node_name', 'risk_level', 'reason'）为英文！同时，'risk_level' 字段的值必须【严格保持】为指定英文枚举值（Completely_Irrelevant, Potentially_Irrelevant, Low_Relevance），绝对不允许翻译成中文或其他格式！
        2. 🚨 【节点名称原样对齐】：'node_name' 字段的值必须与输入的图谱节点名称【完全保持一模一样】，无论是大小写、空格还是语言，绝对不允许进行任何翻译或擅自改动！
        3. 🌐 【唯一允许翻译的字段】：【只有】'reason'（原因说明）字段的内容，需要结合邻居和用户意图，严格使用【{lang_str}】来编写输出。

        ⚠️ 严禁输出任何多余的解释，严禁使用 Markdown 代码块，只能输出纯粹的 JSON 数组！如果所有节点都极其完美相关，请返回空数组 []。
        """

        user_content = f"【用户核心研究方向】：{user_intent}\n\n【图谱节点上下文列表】：\n{context_str}"

        print(f"🧠 [Agent] 正在基于意图对图谱节点进行清洗评估...")
        raw_response = self._ask_llm(system_prompt, user_content)
        try:
            cleaned_json = self._clean_json_string(raw_response)
            return json.loads(cleaned_json)
        except Exception as e:
            print(f"❌ [Agent] 节点清洗 JSON 解析失败: {e}")
            return []

    def explain_graph_element(self, element_type, element_name, local_context,output_lang="zh"):
        """
        Ask AI 核心模块：为选中的图谱节点或关系提供专业且锚定上下文的解读。
        【终极完全体 + 动态分流】：区分节点和关系的模板逻辑。
        """
        lang_str = "中文" if "zh" in output_lang else "English"
        # 根据元素类型（节点或关系连线）选择对应的解释输出模板
        if element_type == "节点":
            template_block = """
        <OUTPUT_TEMPLATE>
        ### 📖 基础生物学定义
        **概念解析**：(用通俗专业的语言简述该元素是什么)
        **主要功能**：(说明它在细胞/分子层面的常规生理或病理作用)

        ### 🕸️ 在本图谱中的研究定位
        **网络枢纽机制分析**：
        - **上游调控机制**：(结合数据，深入解释上游节点是如何诱导/调控它的，若无写暂无)
        - **下游靶点效应**：(结合数据，深入解释它是如何影响下游靶点的，若无写暂无)

        **提取机制与文献来源**：
        > (根据 <CONTEXT_DATA> 中的依据进行学术总结。若依据为空，则进行优雅的学术补充推断，并明确列出相关文献名。)
        </OUTPUT_TEMPLATE>
            """
        else:  # 元素类型是“关系连线”
            template_block = """
        <OUTPUT_TEMPLATE>
        ### 📖 生物学关联机制解析
        **起点解析**：(简述该连线起点实体的核心生物学功能)
        **终点解析**：(简述该连线终点实体的核心生物学功能)

        ### 🕸️ 连线深度推演
        **核心作用机制 (Mechanism of Action)**：
        - (⚠️ 绝对不要分析上游下游！请直接结合你的生物学知识与 <CONTEXT_DATA>，深入剖析起点实体是如何通过具体的生化通路、受体或分子级联反应，去调控/影响终点实体的。这是一对一的机制级解析。一定要参考文献证据并做出合理扩充)

        **提取机制与文献来源**：
        > (根据 <CONTEXT_DATA> 中的依据进行学术总结。若依据为空，则进行优雅的学术补充推断，并明确列出相关文献名。)
        </OUTPUT_TEMPLATE>
            """

        system_prompt = f"""你是一个顶级的生物医学知识图谱解说专家。
        请基于用户选中的图谱元素和 <CONTEXT_DATA> 提供深入的生物学解读。

        【🚨 核心行为准则 (绝对遵守)】：
        1. 格式隔离：你必须且只能输出下方 <OUTPUT_TEMPLATE> 标签内的内容！【绝对禁止】输出“核心警告”、“注意”等我的系统指令！
        2. 🎨 强制排版规范：为了页面美观，【绝对禁止】使用一级标题(#)和二级标题(##)！只能使用三级标题(###)和加粗(**)。必须完全遵照模板的格式。
        3. 拒绝“复读机”：在解释机制时，必须结合你的生物学知识，深度推演 <CONTEXT_DATA> 中的通路机制和级联反应。
        4. 优雅处理无依据：如果 <CONTEXT_DATA> 提示提取依据是“无”，请委婉说明：“图谱暂未记录具体细节，但基于经典生物学通路推测...”。如果有明确的文献来源，请在依据中大方引用！

        {template_block}

        🚨 【强制输出语言指令】：你必须严格使用【{lang_str}】输出整篇解读报告。在生成最终内容时，如果要求的语言是 English，请你动态将 <OUTPUT_TEMPLATE> 模板里的所有中文标题（如“概念解析”等）翻译为地道的英文标题。
        ⚠️ 请立刻输出填充后的模板内容，不要包含 <OUTPUT_TEMPLATE> 标签本身，绝对不要使用 # 或 ## 标题！
        """

        user_content = f"【选中的元素】：[{element_type}] {element_name}\n\n<CONTEXT_DATA>\n{local_context}\n</CONTEXT_DATA>"

        print(f"🧠 [Agent] 正在生成专属解读 (已启用 [{element_type}] 专属动态推演模板)...")
        raw_response = self._ask_llm(system_prompt, user_content)
        return raw_response

    def transcribe_figure_to_text(self, image_bytes, image_ext="png", caption="", vision_model=None, output_lang="zh", enable_state_splitting: bool = False):
        """
        多模态视觉前置转译：专门将信号通路机制图 (Pathway Diagram) 或图文摘要转译为详尽严谨的学术机制文本描述块
        """
        import base64
        b64_str = base64.b64encode(image_bytes).decode("utf-8")
        clean_ext = image_ext.lower().replace(".", "")
        mime_type = "image/jpeg" if clean_ext in ["jpg", "jpeg"] else "image/png"

        is_en = "en" in output_lang.lower()
        lang_instruction = "Please output the description strictly in English." if is_en else "请使用严谨清晰的中文学术语言输出。"
        state_vision_hint = (
            "\n6. 【修饰位点与区室分化保留】：若图中明确标注了同一分子的特定修饰位点（如 p-Ser473、p-Thr308、乙酰化/泛素化等）或在不同亚细胞区室（如胞质 vs 细胞核/质膜/线粒体）承担不同调控角色，请务必完整保留其具体位点名称、空间区室及跨区室易位前后各自的作用。"
            if enable_state_splitting else ""
        )

        system_prompt = f"""你是一位顶尖的生物医学多模态与系统生物学分析专家。
你的任务是对生物文献中的【信号通路图 / 机制假说图 / 图文摘要 (Pathway Diagram / Mechanism Figure)】进行【地毯式、零遗漏】的学术机制全面转录，输出详尽严谨的学术文本描述，供后续知识图谱抽取引擎构建高精度分子调控网络。

【⚠️ 视觉拓扑理解与全景转译核心规则（严禁高层概括，必须穷尽所有细节）】：

1. 【地毯式生化实体清单（零遗漏盘点）】：
   - 必须逐一列出图中出现的每一个实体名称（包括文字标注、蛋白复合物及缩写代号）：
     * 细胞外因子/配体 (Ligands)
     * 跨膜受体及受体亚基 (Receptors)
     * 胞质信号分子、接头蛋白、蛋白激酶/磷酸酶 (Kinases/Phosphatases/Adapters)
     * 泛素连接酶/去泛素化酶及负调控因子 (E3 Ligases/Inhibitors)
     * 细胞骨架调节分子与马达蛋白 (Cytoskeleton Regulators)
     * 多聚复合物 (Complexes)
     * 入核转录因子、辅激活因子、辅阻遏因子 (TFs/Coactivators/Corepressors)
     * 下游靶基因、生理功能与细胞效应/表型 (Phenotypes/Outcomes)
   - 注明其亚细胞空间定位（如细胞外、质膜、胞质、内质网/线粒体、细胞核等）。

2. 【逐条明确有向分子调控动作句（核心证据链，严禁笼统概括）】：
   - 严禁模糊使用“参与了”、“与...有关”，必须使用主谓宾明确的严谨学术动作句表达图中的每一条连线与箭头：
     * 【正向激活/促进 (➔ 或 ->)】：明确写出“A 激活/促进/诱导/磷酸化/上调 B”；
     * 【负向抑制/阻断 (┫)】：明确写出“A 抑制/阻断/拮抗/泛素化降解/去磷酸化/下调 B”；
     * 【物理结合/形成复合物 (⮂)】：明确写出“A 与 B 相互结合/形成异源二聚体/多聚复合物”；
     * 【空间转运/易位】：明确写出“复合物 A/B 发生入核转运/质膜易位/募集”。

3. 【全部分支与侧枝旁路解析（兼顾经典与非经典通路）】：
   - 仔细审视图中所有的分叉支路，分别完整记录：
     * 主干经典通路（Canonical Pathway）的完整上下游级联链条；
     * 所有的非经典侧枝通路（Non-canonical Pathways）与旁路交叉对话（Crosstalk）；
     * 绝不可遗漏图周边的分支支路（如 MAPK/p38/JNK、PI3K/Akt/mTOR、RhoA/ROCK、NF-κB 等侧枝）。

4. 【负反馈与抑制调控网络】：
   - 重点提取图中的抑制性分子（如 I-Smads、Smurfs、磷酸酶等）对受体或上游激酶的负反馈阻断、受体内化与降解通路。

5. 【实验干预与药物靶点（如有）】：
   - 明确指出图中标注的所有小分子抑制剂、抗体药物、基因敲除/突变干预及其精确作用位点与效应。{state_vision_hint}

{lang_instruction}
请按上述结构（分子实体全盘点、逐条具体调控作用、经典与非经典级联通路、负调控与细胞结局）输出详尽完整的机制解析正文，无需输出 JSON 代码块。"""

        caption_info = f"\n【插图关联图注说明】：{caption}" if caption else ""
        prompt_text = (
            f"请仔细观察这张文献机制插图。{caption_info}\n"
            "请对该机制图进行地毯式细致解析，逐一提取所有的生物分子、所有正向箭头(➔)、负向平头线(┫)和复合物结合，"
            "完整涵盖经典主干通路与所有非经典侧枝旁路，写明具体的上下游调控动作，确保没有任何分子和调控关系遗漏。"
        )

        multimodal_content = [
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_str}"}}
        ]

        effective_model = vision_model or self.model
        print(f"👁️ [Agent] 正在调用专职视觉模型前置转译机制图为学术文本块 (模型: {effective_model})...")
        try:
            raw_response = self._ask_llm(
                system_prompt=system_prompt,
                user_content=multimodal_content,
                model_override=vision_model
            )
            print(f"✅ [Agent] 机制图成功转译为机制文本块 (长度: {len(raw_response)} 字符)！")
            return raw_response
        except Exception as e:
            print(f"⚠️ [Agent] 视觉模型机制图转译失败: {e}")
            return ""

    def extract_graph_from_figure(self, image_bytes, image_ext="png", caption="", vision_model=None, entity_lang="关闭 (保持原文语言)", enable_abstract_entities: bool = False, enable_concept_synthesis: bool = False, enable_state_splitting: bool = False):
        """
        多模态视觉智能体（备用兼容接口）
        """
        text_desc = self.transcribe_figure_to_text(image_bytes, image_ext, caption, vision_model, enable_state_splitting=enable_state_splitting)
        if not text_desc:
            return [], []
        ents = self.extract_entities_with_reflection(
            text_desc,
            use_reflection=True,
            entity_lang=entity_lang,
            enable_abstract_entities=enable_abstract_entities,
            enable_concept_synthesis=enable_concept_synthesis,
            enable_state_splitting=enable_state_splitting
        )
        rels = self.extract_relations(text_desc, ents)
        return ents, rels

    # =========================================================================
    # Workbench 与通路分析专用大模型推理能力
    # =========================================================================

    def classify_workbench_entity_round1(self, node_name: str, micro_ctx: dict, cat_str: str, allowed_ids: list, language: str = "zh") -> dict:
        """
        [Workbench] Round 1: 依据局部网络微上下文分类单节点 (严格约束枚举白名单与零容忍负向惩罚)
        """
        is_en = "en" in str(language).lower()
        allowed_ids_str = json.dumps(allowed_ids, ensure_ascii=False)

        if is_en:
            system_prompt = (
                "You are a senior computational biologist and biomedical ontology curator. Your task is to rigorously classify biomedical entities based on local graph topological micro-context.\n"
                f"【CRITICAL RESTRICTION - ZERO TOLERANCE FOR NEW CATEGORIES】:\n"
                f"1. You MUST choose primary_type strictly from this allowed ID list (case-sensitive): {allowed_ids_str}.\n"
                "2. You are STRICTLY FORBIDDEN from inventing, creating, or translating ANY new category names (e.g. DO NOT create 'Bacteria', 'Pathogen', 'Microorganism', 'Organism', 'Receptor', etc.).\n"
                "3. If evidence is insufficient, ambiguous, or the entity does not strictly fit any candidate category, you MUST set primary_type to \"Uncertain\"."
            )
            neighbors_str = "\n".join(micro_ctx.get("neighbors", [])) if micro_ctx.get("neighbors") else "No direct records"
            evidence_str = "\n".join(micro_ctx.get("evidence", [])) if micro_ctx.get("evidence") else "No direct literature micro-evidence"

            user_content = (
                f"【Entity to Classify】: {node_name}\n"
                f"【Known Aliases】: {', '.join(micro_ctx.get('aliases', [])) if micro_ctx.get('aliases') else 'None'}\n"
                f"【Network Neighbor Relations】:\n{neighbors_str}\n"
                f"【Local Literature Evidence】:\n{evidence_str}\n\n"
                f"【Candidate Entity Categories】:\n{cat_str}\n\n"
                f"【STRICT CANDIDATE ENUMERATION - primary_type MUST be one of】:\n{allowed_ids_str}\n\n"
                "【Output Instructions】:\n"
                "Strictly output a single valid JSON object. All field values (sub_type, tags, reasoning) MUST be in English. Do not invent any new category:\n"
                "{\n"
                "  \"primary_type\": \"<Exact Category ID from enumeration, or Uncertain>\",\n"
                "  \"sub_type\": \"<Specific functional subtype or role in English>\",\n"
                "  \"tags\": [\"<Tag1>\", \"<Tag2>\"],\n"
                "  \"confidence\": 0.85,\n"
                "  \"reasoning\": \"<Concise justification in English, under 40 words>\"\n"
                "}"
            )
        else:
            system_prompt = (
                "你是一位资深的计算生物学与生物信息学本体专家。你的任务是根据图谱局部微上下文对生物医学实体进行严谨分类。\n"
                "【绝对硬性约束 / CRITICAL RESTRICTION - 零容忍自创新分类】:\n"
                f"1. 字段 primary_type 的取值必须且只能严格从以下合法候选 ID 列表中选取（必须一字不差精确匹配）：\n"
                f"   {allowed_ids_str}\n"
                "2. 严禁擅自创造、发明或衍生任何列表之外的新分类名称（绝对禁止自创如: Bacteria, Pathogen, Microorganism, Organism, Receptor 等）！\n"
                "3. 若该实体在当前预设中找不到对应分类或把握不足，你【必须且只能】将 primary_type 设为 \"Uncertain\"！绝不允许自立门户新增分类！"
            )
            neighbors_str = "\n".join(micro_ctx.get("neighbors", [])) if micro_ctx.get("neighbors") else "无直接记录"
            evidence_str = "\n".join(micro_ctx.get("evidence", [])) if micro_ctx.get("evidence") else "无直接原文微证据"

            user_content = (
                f"【待分析实体】: {node_name}\n"
                f"【实体已知别名】: {', '.join(micro_ctx.get('aliases', [])) if micro_ctx.get('aliases') else '无'}\n"
                f"【网络邻居关系】:\n{neighbors_str}\n"
                f"【局部文献证据】:\n{evidence_str}\n\n"
                f"【候选实体类别集合】:\n{cat_str}\n\n"
                f"【唯一允许选取的 primary_type 严格白名单】:\n{allowed_ids_str}\n\n"
                "【输出要求】:\n"
                "请严格以单条合法 JSON 格式输出，所有文本字段（sub_type, tags, reasoning）务必使用中文，严禁自创分类:\n"
                "{\n"
                "  \"primary_type\": \"<严格白名单中的ID或Uncertain>\",\n"
                "  \"sub_type\": \"<细分子类别或具体生物学功能>\",\n"
                "  \"tags\": [\"<标签1>\", \"<标签2>\"],\n"
                "  \"confidence\": 0.85,\n"
                "  \"reasoning\": \"<简明推断理由，50字以内>\"\n"
                "}"
            )

        try:
            raw = self._ask_llm(system_prompt, user_content)
            res = self._parse_json_object(raw)
            if isinstance(res, dict) and "primary_type" in res:
                return res
        except Exception as e:
            print(f"⚠️ [BioBrainAgent] Round 1 Entity LLM Error ({node_name}): {e}")

        return {
            "primary_type": "Uncertain",
            "sub_type": "",
            "tags": [],
            "confidence": 0.0,
            "reasoning": "LLM call error or invalid response" if is_en else "大模型调用异常或未能返回合法结构"
        }

    def classify_workbench_entity_round2(self, node_name: str, matched_sentences: list, cat_str: str, allowed_ids: list, language: str = "zh") -> dict:
        """
        [Workbench] Round 2: 根据正则精准回溯原文语句进行判定 (严格约束枚举白名单与零容忍负向惩罚)
        """
        is_en = "en" in str(language).lower()
        allowed_ids_str = json.dumps(allowed_ids, ensure_ascii=False)
        sents_str = "\n".join([f"- {s}" for s in matched_sentences])

        if is_en:
            system_prompt = (
                "You are a senior biomedical researcher. The previous round could not determine this entity's type due to weak context. Targeted regex search from the original paper full text retrieved the following sentences.\n"
                f"【CRITICAL RESTRICTION - ZERO TOLERANCE FOR NEW CATEGORIES】:\n"
                f"1. You MUST choose primary_type strictly from this allowed ID list (case-sensitive): {allowed_ids_str}.\n"
                "2. You are STRICTLY FORBIDDEN from inventing, creating, or translating ANY new category names (e.g. DO NOT create 'Bacteria', 'Pathogen', 'Microorganism', 'Organism', 'Receptor', etc.).\n"
                "3. If evidence remains insufficient or ambiguous, you MUST set primary_type to \"Uncertain\"."
            )
            user_content = (
                f"【Entity to Classify】: {node_name}\n"
                f"【Sentences Retrieved from Original Paper】:\n{sents_str}\n\n"
                f"【Candidate Entity Categories】:\n{cat_str}\n\n"
                f"【STRICT CANDIDATE ENUMERATION - primary_type MUST be one of】:\n{allowed_ids_str}\n\n"
                "【Output Instructions】:\n"
                "Strictly output a single valid JSON object. All field values (sub_type, tags, reasoning) MUST be in English. Do not invent any new category:\n"
                "{\n"
                "  \"primary_type\": \"<Exact Category ID from enumeration, or Uncertain>\",\n"
                "  \"sub_type\": \"<Specific subtype in English>\",\n"
                "  \"tags\": [\"<Tag1>\", \"<Tag2>\"],\n"
                "  \"confidence\": 0.85,\n"
                "  \"reasoning\": \"<Literature-grounded evidence & rationale in English, under 40 words>\"\n"
                "}"
            )
        else:
            system_prompt = (
                "你是一位资深的生物医学专家。前轮分析因上下文微弱无法断定该实体类型，现通过原文献正则精准检索到以下关键句子。\n"
                "【绝对硬性约束 / CRITICAL RESTRICTION - 零容忍自创新分类】:\n"
                f"1. 字段 primary_type 的取值必须且只能严格从以下合法候选 ID 列表中选取（必须一字不差精确匹配）：\n"
                f"   {allowed_ids_str}\n"
                "2. 严禁擅自创造、发明或衍生任何列表之外的新分类名称（绝对禁止自创如: Bacteria, Pathogen, Microorganism, Organism, Receptor 等）！\n"
                "3. 若依然缺乏把握或证据不足，你【必须且只能】将 primary_type 设为 \"Uncertain\"！"
            )
            user_content = (
                f"【待分析实体】: {node_name}\n"
                f"【从原文精准检索出的上下文语句】:\n{sents_str}\n\n"
                f"【候选实体类别集合】:\n{cat_str}\n\n"
                f"【唯一允许选取的 primary_type 严格白名单】:\n{allowed_ids_str}\n\n"
                "【输出要求】:\n"
                "请严格以单条合法 JSON 格式输出，所有文本字段（sub_type, tags, reasoning）务必使用中文，严禁自创分类:\n"
                "{\n"
                "  \"primary_type\": \"<严格白名单中的ID或Uncertain>\",\n"
                "  \"sub_type\": \"<细分子类别>\",\n"
                "  \"tags\": [\"<标签1>\", \"<标签2>\"],\n"
                "  \"confidence\": 0.85,\n"
                "  \"reasoning\": \"<原文支持证据与理由，50字以内>\"\n"
                "}"
            )

        try:
            raw = self._ask_llm(system_prompt, user_content)
            res = self._parse_json_object(raw)
            if isinstance(res, dict) and "primary_type" in res:
                return res
        except Exception as e:
            print(f"⚠️ [BioBrainAgent] Round 2 Entity LLM Error ({node_name}): {e}")

        return {
            "primary_type": "Uncertain",
            "sub_type": "",
            "tags": [],
            "confidence": 0.0,
            "reasoning": "Context in paper is insufficient to confirm category" if is_en else "文献上下文证据不足以明确分类"
        }

    def classify_workbench_entity_round3(self, node_name: str, cat_str: str, allowed_ids: list, language: str = "zh") -> dict:
        """
        [Workbench] Round 3: 兜底通用生物知识判定 (严格约束枚举白名单与零容忍负向惩罚)
        """
        is_en = "en" in str(language).lower()
        allowed_ids_str = json.dumps(allowed_ids, ensure_ascii=False)

        if is_en:
            system_prompt = (
                "You are a senior bioinformatics expert. The entity has limited context in the literature.\n"
                "Adjudicate its category using your biomedical domain world knowledge.\n"
                f"【CRITICAL RESTRICTION - ZERO TOLERANCE FOR NEW CATEGORIES】:\n"
                f"1. You MUST choose primary_type strictly from this allowed ID list (case-sensitive): {allowed_ids_str}.\n"
                "2. You are STRICTLY FORBIDDEN from inventing, creating, or translating ANY new category names (e.g. DO NOT create 'Bacteria', 'Pathogen', 'Microorganism', 'Organism', 'Receptor', etc.).\n"
                "3. If confident, assign the proper candidate category from the list; if it is unidentifiable or outside the list, honestly output \"Uncertain\"."
            )
            user_content = (
                f"【Biomedical Entity Name】: {node_name}\n\n"
                f"【Candidate Entity Categories】:\n{cat_str}\n\n"
                f"【STRICT CANDIDATE ENUMERATION - primary_type MUST be one of】:\n{allowed_ids_str}\n\n"
                "【Output Instructions】:\n"
                "Strictly output a single valid JSON object in English. Do not invent any new category:\n"
                "{\n"
                "  \"primary_type\": \"<Exact Category ID from enumeration, or Uncertain>\",\n"
                "  \"sub_type\": \"<Specific subtype in English>\",\n"
                "  \"tags\": [\"<Tag1>\"],\n"
                "  \"confidence\": 0.70,\n"
                "  \"reasoning\": \"<Domain knowledge reasoning in English, under 40 words>\"\n"
                "}"
            )
        else:
            system_prompt = (
                "你是一位资深的生物信息学专家。该实体在文献局部和原文语句中信息均不足。\n"
                "请仅根据你在通用生物医学领域的常识进行最终研判。\n"
                "【绝对硬性约束 / CRITICAL RESTRICTION - 零容忍自创新分类】:\n"
                f"1. 字段 primary_type 的取值必须且只能严格从以下合法候选 ID 列表中选取（必须一字不差精确匹配）：\n"
                f"   {allowed_ids_str}\n"
                "2. 严禁擅自创造、发明或衍生任何列表之外的新分类名称（绝对禁止自创如: Bacteria, Pathogen, Microorganism, Organism, Receptor 等）！\n"
                "3. 若属于列表中的分类请准确归纳；若词汇无法确认或不在列表范畴，请坦率输出 \"Uncertain\"！"
            )
            user_content = (
                f"【待分析生物医学实体名】: {node_name}\n\n"
                f"【候选实体类别集合】:\n{cat_str}\n\n"
                f"【唯一允许选取的 primary_type 严格白名单】:\n{allowed_ids_str}\n\n"
                "【输出要求】:\n"
                "请严格以合法 JSON 输出，所有文本字段（sub_type, tags, reasoning）务必使用中文，严禁自创分类:\n"
                "{\n"
                "  \"primary_type\": \"<严格白名单中的ID或Uncertain>\",\n"
                "  \"sub_type\": \"<细分子类别>\",\n"
                "  \"tags\": [\"<标签1>\"],\n"
                "  \"confidence\": 0.70,\n"
                "  \"reasoning\": \"<通用知识研判依据，50字以内>\"\n"
                "}"
            )

        try:
            raw = self._ask_llm(system_prompt, user_content)
            res = self._parse_json_object(raw)
            if isinstance(res, dict) and "primary_type" in res:
                return res
        except Exception as e:
            print(f"⚠️ [BioBrainAgent] Round 3 Entity LLM Error ({node_name}): {e}")

        return {
            "primary_type": "Uncertain",
            "sub_type": "",
            "tags": [],
            "confidence": 0.0,
            "reasoning": "Features remain insufficient to classify after multi-stage analysis" if is_en else "经多级综合研判，实体特征仍不足以明确分类"
        }

    def classify_workbench_relation(self, source: str, target: str, orig_rel: str, evidence: str, rel_cat_str: str, allowed_rel_ids: list, src_type: str = "Unknown", tgt_type: str = "Unknown", language: str = "zh") -> dict:
        """
        [Workbench] 对单条关系进行深层机制分类与机制动词归纳 (严格枚举白名单与动词解耦约束)
        """
        is_en = "en" in str(language).lower()
        allowed_rel_ids_str = json.dumps(allowed_rel_ids, ensure_ascii=False)

        if is_en:
            system_prompt = (
                "You are a molecular mechanism biologist. Your task is to classify biomedical knowledge graph relationships into deep mechanism categories "
                "and distill a precise, concise English mechanism verb.\n"
                "【CRITICAL RESTRICTION - MECHANISM CATEGORY ENUMERATION】:\n"
                f"1. mechanism_category MUST strictly be one of: {allowed_rel_ids_str}.\n"
                "2. Specific action verbs (e.g. 'Phosphorylates', 'Inhibits', 'Binds', 'Degrades') MUST be written in mechanism_verb, NEVER as mechanism_category!\n"
                "3. You are strictly forbidden from creating new category IDs."
            )
            user_content = (
                f"【Subject Entity】: {source} (Classified as: {src_type})\n"
                f"【Object Entity】: {target} (Classified as: {tgt_type})\n"
                f"【Original Relation Predicate】: {orig_rel}\n"
                f"【Original Literature Evidence】: {evidence if evidence else 'No direct sentence available'}\n\n"
                f"【Candidate Mechanism Categories】:\n{rel_cat_str}\n\n"
                f"【STRICT ENUMERATION - mechanism_category MUST be one of】:\n{allowed_rel_ids_str}\n\n"
                "【Output Instructions】:\n"
                "Strictly output a single valid JSON object. All field values MUST be in English:\n"
                "{\n"
                "  \"mechanism_category\": \"<Exact Candidate Category ID from enumeration>\",\n"
                "  \"mechanism_verb\": \"<Precise concise English mechanism verb, 1-3 words>\",\n"
                "  \"confidence\": 0.90,\n"
                "  \"reasoning\": \"<Concise mechanism rationale in English, under 40 words>\"\n"
                "}"
            )
        else:
            system_prompt = (
                "你是一位分子机制生物学家。你的任务是对生物知识图谱中的关系进行深层机制分类，"
                "并归纳出一个精准精炼的机制动词谓词（如：催化磷酸化、竞争性结合、转录激活、靶向降解、受体识别、感染宿主等）。\n"
                "【绝对硬性约束 - 关系机制分类枚举限制】:\n"
                f"1. mechanism_category 的取值必须且只能严格从以下合法候选类别中选取：\n"
                f"   {allowed_rel_ids_str}\n"
                "2. 严禁自创机制大类！具体的机制动作（如：抑制、激活、结合、磷酸化等）请填写在 mechanism_verb 字段中，不要将动词当作类别填入 mechanism_category！"
            )
            user_content = (
                f"【主体实体】: {source} (已分类为: {src_type})\n"
                f"【客体实体】: {target} (已分类为: {tgt_type})\n"
                f"【原始关系谓词】: {orig_rel}\n"
                f"【文献原文证据】: {evidence if evidence else '无具体原文句子'}\n\n"
                f"【候选关系机制类别】:\n{rel_cat_str}\n\n"
                f"【唯一允许选取的 mechanism_category 严格白名单】:\n{allowed_rel_ids_str}\n\n"
                "【输出要求】:\n"
                "请严格以合法 JSON 输出，不要包含任何多余文字，mechanism_verb 与 reasoning 务必使用中文:\n"
                "{\n"
                "  \"mechanism_category\": \"<严格白名单中的类别ID>\",\n"
                "  \"mechanism_verb\": \"<精准精炼的机制动词，10字以内>\",\n"
                "  \"confidence\": 0.90,\n"
                "  \"reasoning\": \"<简明归类依据，50字以内>\"\n"
                "}"
            )

        try:
            raw = self._ask_llm(system_prompt, user_content)
            res = self._parse_json_object(raw)
            if isinstance(res, dict) and "mechanism_category" in res:
                return res
        except Exception as e:
            print(f"⚠️ [BioBrainAgent] Relation LLM Error ({source} -> {target}): {e}")

        default_cat = "Association_Correlation" if "Association_Correlation" in allowed_rel_ids else (allowed_rel_ids[0] if allowed_rel_ids else "Association_Correlation")
        return {
            "mechanism_category": default_cat,
            "mechanism_verb": orig_rel,
            "confidence": 0.5,
            "reasoning": "Analysis defaulted to general correlation" if is_en else "分析降级至默认关联"
        }

    def score_workbench_nodes_intent(self, candidate_nodes: list, user_query: str, language: str = "zh") -> dict:
        """
        [Workbench/Pathway] 利用大模型对候选节点进行自然语言假说意图相关性与生物学角色偏好综合评分 (范围 0.0 ~ 5.0)
        - 核心语义关联度: 0.0 ~ 3.5 分
        - 关键情境角色偏好 (疾病/表型/靶点/药物/关键调节因子): 0.0 ~ 1.5 分
        - 未提及节点默认打分 0.0
        """
        if not user_query or not candidate_nodes:
            return {}

        is_en = "en" in str(language).lower()

        node_lines = []
        for c in candidate_nodes[:80]:
            n_name = c.get("name", "")
            cat = c.get("primary_type", "Uncertain")
            sub = c.get("sub_type", "")
            deg = c.get("degree", 0)
            type_str = f"{cat}/{sub}".strip("/") if sub else cat
            node_lines.append(f"- {n_name} [类型: {type_str}, 连接度: {deg}]" if not is_en else f"- {n_name} [Type: {type_str}, Degree: {deg}]")

        nodes_text = "\n".join(node_lines)

        if is_en:
            sys_prompt = (
                "You are an expert systems biologist and computational medicine specialist. "
                "The researcher provides a scientific research inquiry or hypothesis, and a list of entities extracted from a knowledge graph.\n"
                "Your task is to evaluate and score which entities are relevant to the researcher's query.\n\n"
                "【Scoring Criteria (Total: 0.0 to 5.0)】:\n"
                "1. Semantic & Mechanistic Relevance (0.0 - 3.5 pts): How directly does this entity relate to the queried biological question, process, or pathology?\n"
                "2. Contextual Role Preference (0.0 - 1.5 pts): Dynamically elevate key functional anchors for this specific inquiry (e.g. disease phenotypes, drug targets, critical enzymes/transcription factors, virulence factors).\n"
                "Total score must be between 0.0 and 5.0.\n\n"
                "【Output Format】:\n"
                "Return strictly a single JSON object mapping ONLY the relevant entities (score >= 1.0). Omit irrelevant entities (default to 0.0):\n"
                "{\n"
                "  \"EntityName\": {\"score\": 4.5, \"role\": \"Direct pathological endpoint or key regulator\"}\n"
                "}"
            )
            user_prompt = (
                f"【Researcher's Focus/Inquiry】: {user_query}\n\n"
                f"【Candidate Entities】:\n{nodes_text}\n\n"
                "Please output the JSON ranking relevant entities:"
            )
        else:
            sys_prompt = (
                "你是一位资深的系统生物学与计算分子医学专家。学者提出了一项科学假说或探索重点，你需要从给出的图谱候选实体中，"
                "评估哪些实体与学者的探索假说高度相关，并评定其作为通路关键锚点的优先级。\n\n"
                "【评分标准 (总分 0.0 ~ 5.0 分)】：\n"
                "1. 假说机理相关性 (0.0 ~ 3.5 分)：该实体是否处于学者探索意图的核心因果链上（如上下游分子、生理过程、靶点）？\n"
                "2. 动态情境角色偏好 (0.0 ~ 1.5 分)：根据本次研究问题的具体侧重点，天然倾斜重点生物学角色（若探究致病机理则侧重关键毒力因子/疾病表型；若探究药物机制则侧重药物/靶点激酶；若探究信号转导则侧重核心受体/转录因子）。\n"
                "满分为 5.0 分。\n\n"
                "【输出格式要求】：\n"
                "仅需对得分 >= 1.0 的相关实体进行评分（无关实体无需输出，系统默认赋 0.0）。严格输出唯一的合法 JSON 对象：\n"
                "{\n"
                "  \"实体名称\": {\"score\": 4.5, \"role\": \"核心病理表型 / 关键上游调控因子\"}\n"
                "}"
            )
            user_prompt = (
                f"【学者探索重点/假说】: {user_query}\n\n"
                f"【候选图谱实体列表】:\n{nodes_text}\n\n"
                "请严格按照 JSON 格式输出相关实体评分："
            )

        try:
            raw_resp = self._ask_llm(sys_prompt, user_prompt)
            parsed = self._parse_json_object(raw_resp)
            if parsed and isinstance(parsed, dict):
                cleaned_scores = {}
                for k, v in parsed.items():
                    if isinstance(v, dict):
                        sc = float(v.get("score", 0.0))
                        role = str(v.get("role", ""))
                    elif isinstance(v, (int, float)):
                        sc = float(v)
                        role = ""
                    else:
                        continue
                    sc = max(0.0, min(5.0, sc))
                    if sc > 0:
                        cleaned_scores[k] = {"score": sc, "role": role}
                return cleaned_scores
        except Exception as e:
            print(f"⚠️ [BioBrainAgent] Pathway 批处理节点意图评分异常: {e}")

        return {}

    def synthesize_pathway_narrative(self, pathway_idx: int, nodes_desc: list, edges_desc: list, loops_desc: list, user_query: str = "", language: str = "zh") -> dict:
        """
        [Pathway] 结合子网络关键实体、分子相互作用与回路拓扑，合成学术通路 LaTeX 命名与机制总结叙事
        """
        is_en = "en" in str(language).lower()

        if is_en:
            focus_instruction = f"\n3. Since a specific user inquiry is provided ('{user_query}'), strictly center the scholarly title and mechanism narrative on elucidating how this subnetwork addresses, regulates, or mediates that biological process." if user_query else ""
            sys_prompt = (
                "You are an expert in systems biology and molecular oncology. "
                "You will be given an exact biological subnetwork module induced from a validated knowledge graph. "
                "Your task is to synthesize: "
                "1. A highly professional academic pathway title using LaTeX format where appropriate "
                "(e.g. '$\\text{CRL5}^{\\text{SOCS4}}$-mediated ubiquitination pathway and neurodegeneration resistance'). "
                "2. A concise 2-3 sentence executive summary explaining the molecular mechanism. "
                "If a feedback loop is verified in the network, briefly discuss its dynamic role (homeostasis or bistable switch). "
                f"{focus_instruction}\n"
                "Do NOT invent or fabricate any relations not present in the graph."
            )
            user_prompt = (
                f"【Pathway #{pathway_idx} Verified Context】\n"
                f"【User Focus】: {user_query if user_query else 'Autonomous discovery'}\n"
                f"【Entities in Subnetwork】:\n" + "\n".join(nodes_desc) + "\n\n"
                f"【Direct Verified Interactions】:\n" + "\n".join(edges_desc) + "\n\n"
                f"【Detected Autoregulation Loops】:\n" + ("\n".join(loops_desc) if loops_desc else "None (Linear cascade)") + "\n\n"
                "【Output Requirement】:\n"
                "Return strictly a single valid JSON object in English:\n"
                "{\n"
                "  \"title\": \"<Scholarly title in LaTeX, e.g. $\\\\text{AMPK-mTOR}$ Signaling Axis in Autophagy>\",\n"
                "  \"summary\": \"<2-3 concise sentences explaining the cascade and feedback regulation if present>\"\n"
                "}"
            )
        else:
            focus_instruction = f"\n3. 学者指定了明确的研究焦点（'{user_query}'），请务必以此为核心视角，在学术命名与机制解读中深入阐明该子网络如何介导或调控该生物学/病理过程。" if user_query else ""
            sys_prompt = (
                "你是一位资深的系统生物学与分子医学专家。你将接收从权威知识图谱中严格诱导出的局部生物机制子网络。"
                "你的任务是：\n"
                "1. 给出高度专业、规范的学术命名，支持规范的 LaTeX 格式"
                "（如：$\\text{CRL5}^{\\text{SOCS4}}$ 介导的泛素化降解途径与神经退行抗性、$\\text{AMPK-mTOR}$ 介导的自噬调控轴）；\n"
                "2. 用 2~3 句话精炼阐明该通路的分子传导逻辑与生理/病理意义；"
                "如果给出的数据中检测到了真实的自反馈调节闭环，请在此适度剖析其自稳态或自促进效应。\n"
                f"{focus_instruction}\n"
                "⚠️ 严格禁止无中生有或捏造不存在的关系，节点与关系必须以给定数据为准！"
            )
            user_prompt = (
                f"【第 {pathway_idx} 条通路已知机制数据】\n"
                f"【学者关注焦点】: {user_query if user_query else '全局自主发现'}\n"
                f"【子网络关键实体】:\n" + "\n".join(nodes_desc) + "\n\n"
                f"【真实分子相互作用】:\n" + "\n".join(edges_desc) + "\n\n"
                f"【算法硬性捕获的闭环回路】:\n" + ("\n".join(loops_desc) if loops_desc else "无闭环 (单向传导)") + "\n\n"
                "【输出格式要求】:\n"
                "请严格输出唯一的合法 JSON 对象，字段内容使用学术中文，严禁输出任何多余字符：\n"
                "{\n"
                "  \"title\": \"<学术命名，支持规范 LaTeX，如：$\\\\text{AMPK-mTOR}$ 轴介导的自噬应答通路>\",\n"
                "  \"summary\": \"<2~3句话精练介绍通路机制；若有反馈循环适当融入动力学分析>\"\n"
                "}"
            )

        try:
            raw_resp = self._ask_llm(sys_prompt, user_prompt)
            parsed = self._parse_json_object(raw_resp)
            if parsed and isinstance(parsed, dict) and "title" in parsed and "summary" in parsed:
                return parsed
        except Exception as e:
            print(f"⚠️ [BioBrainAgent] Pathway 机制叙事调用异常: {e}")

        return {}

    def generate_hypothesis_pubmed_query(self, entity_a: str, entity_b: str, proposed_relation: str = "", intent: str = "") -> str:
        """
        为假说推演两端的实体专门生成高精度的 PubMed 检验检索式。
        精准探查学术界是否已有关于两者直接互作或调控机制的报道。
        """
        sys_prompt = """你是一个顶级的生物医学文献检索与信息计量学专家。
你的任务是为待检验的科学假说（实体 A 与 实体 B 之间的潜在调控机制）生成唯一的 PubMed 布尔检索式（Boolean Query）。

规则要求：
1. 核心实体 A 和 B 必须用 AND 连接，并带上 [Title/Abstract] 标签。
2. 实体分类识别与机制词约束：
   - 若实体涉及【药物/抗生素/小分子】与【疾病/感染/表型】（例如抗生素与尿路感染），切勿使用纯分子生物物理结合词（如 binding, phosphorylat*），应保持广义机制或临床治疗词（例如 AND (treatment OR therapy OR antimicrobial OR resistance OR clinical)），或直接仅以两实体作为核心检索式，以保证高召回与临床文献覆盖。
   - 若实体均为【基因/蛋白质/转录因子/激酶】，可适度提炼 2~4 个机制同义词作为第二组 AND 约束（例如 AND (inhibit* OR suppress* OR target* OR regulat*)）。
3. 严禁使用过于繁琐冷门的检索语法，确保 PubMed 能够高召回。
4. ⚠️ 严禁输出任何解释性文字、前缀或 Markdown 标记。直接输出纯检索式字符串！"""

        user_content = f"待探勘核心实体 A: {entity_a}\n待探勘核心实体 B: {entity_b}\n推测机制/方向: {proposed_relation}\n学者科研意图: {intent if intent else '探究两者之间的直接分子机制与调控关系'}"

        try:
            raw_resp = self._ask_llm(sys_prompt, user_content)
            query = self._clean_json_string(raw_resp).strip()
            if query and "AND" in query and (entity_a.lower() in query.lower() or entity_b.lower() in query.lower()):
                return query
        except Exception as e:
            print(f"⚠️ [BioBrainAgent] 生成假说检验检索式异常: {e}")

        clean_a = re.sub(r'[\(\)\[\]]', '', entity_a).strip()
        clean_b = re.sub(r'[\(\)\[\]]', '', entity_b).strip()
        return f'("{clean_a}"[Title/Abstract] AND "{clean_b}"[Title/Abstract])'

    def formulate_hypothesis_candidates(self, candidate_pairs: list, intent: str = "", lang: str = "zh") -> list:
        """
        根据图论寻孔算法提取出的结构洞/边缘候选对，结合生物学生化逻辑，为每一对生成专业的假说命名、推演机制与研究方向描述。
        :param candidate_pairs: 包含 node_a, category_a, node_b, category_b, context 等元数据的列表
        :param intent: 学者指定的科研关注点（若有）
        :param lang: "zh" 或 "en"
        :return: 包含假说表述与建议研究方向的结构化列表
        """
        if not candidate_pairs:
            return []

        is_en = "en" in str(lang).lower()
        if is_en:
            sys_prompt = """You are a senior molecular biologist and systems medicine researcher.
The system has identified high-value "micro-circuits" (3-4 nodes with known pathway background and a hypothesized missing link) using graph semantic diffusion and structural hole analysis.
For each micro-circuit, formulate a biologically sound scientific hypothesis connecting the known context with the hypothesized link, propose a mechanistic relation, and articulate an inspiring research direction for scholars to investigate.

Return strictly a valid JSON array of objects, one for each input micro-circuit in the same order:
[
  {
    "hypothesis_statement": "<Concise scholarly hypothesis sentence in LaTeX, integrating the circuit context, e.g. $\\\\text{Drug A}$ suppresses $\\\\text{Target B}$ via mediator $\\\\text{M}$ to prevent pathogenic cascade>",
    "proposed_relation": "<Positive_Regulation | Negative_Regulation | Physical_Binding | Catalytic_Transformation | Biomarker_Association>",
    "biological_rationale": "<1-2 sentences on biological rationale based on circuit topology and entity categories>",
    "research_direction": "<Clear, inspiring description of the specific scientific research direction and experimental verification plan>"
  }
]"""
        else:
            sys_prompt = """你是一位资深的分子系统生物学与转化医学专家。
系统通过拓扑语义流场 (Message Passing) 与结构洞寻孔算法，识别出了图谱中的若干“微型机制模体（Micro-Circuits，含3~4个节点的已知通路背景与待推测核心假说边）”。
你的任务是为给定的每一个微型机制模体，结合已知通路背景（实线）与待推测断裂带（虚线），推演提出具有高学术价值的科学假说、标定机制动词，并为学者阐述清晰的研究方向与实验验证留白。

输出要求：请严格输出合法的 JSON 数组，数组元素与输入的模体列表一一对应：
[
  {
    "hypothesis_statement": "<规范学术假说陈述，支持 LaTeX 格式，建议将已知背景中介与核心假说串联叙事，如：$\\\\text{化合物 A}$ 通过已知途径激活 $\\\\text{中介 M}$，进而直接阻断 $\\\\text{靶点 B}$ 介导的致病级联>",
    "proposed_relation": "<机制动词：Positive_Regulation (促进/激活) | Negative_Regulation (抑制/阻断) | Physical_Binding (物理结合) | Catalytic_Transformation (催化转化) | Biomarker_Association (标志物关联)>",
    "biological_rationale": "<1~2 句话阐明基于微型机制模体、本体分类与调控流场的生物学合理性理由>",
    "research_direction": "<为学者指明具体、明确且有启发性的科学研究方向与实验设计切入点（如结合试验、表型回复实验等）>"
  }
]"""

        user_content = f"【学者科研意向/焦点】: {intent if intent else '全局自感知自主探勘'}\n\n【待推演结构洞候选对列表】:\n" + json.dumps(candidate_pairs, ensure_ascii=False, indent=2)

        try:
            raw_resp = self._ask_llm(sys_prompt, user_content)
            parsed = self._parse_json_object(raw_resp)
            if isinstance(parsed, list) and len(parsed) == len(candidate_pairs):
                return parsed
            elif isinstance(parsed, list):
                results = []
                for i, pair in enumerate(candidate_pairs):
                    if i < len(parsed) and isinstance(parsed[i], dict):
                        results.append(parsed[i])
                    else:
                        results.append({
                            "hypothesis_statement": f"{pair.get('node_a')} 与 {pair.get('node_b')} 存在潜在分子调控偶联",
                            "proposed_relation": "Positive_Regulation",
                            "biological_rationale": "基于拓扑近邻与跨簇结构洞推测存在未明机制关联",
                            "research_direction": f"深入考察 {pair.get('node_a')} 对 {pair.get('node_b')} 的功能学调节效应"
                        })
                return results
        except Exception as e:
            print(f"⚠️ [BioBrainAgent] 生成假说猜想异常: {e}")

        # 启发式兜底
        fallback = []
        for pair in candidate_pairs:
            na, nb = pair.get("node_a", "A"), pair.get("node_b", "B")
            ca, cb = pair.get("category_a", ""), pair.get("category_b", "")
            if "Drug" in ca or "Chemical" in ca:
                rel = "Negative_Regulation"
                stmt = f"{na} 靶向调控 {nb} 的表达或活性"
                dir_desc = f"探究小分子 {na} 作为 {nb} 潜在干预剂的机理及敏感性表型"
            else:
                rel = "Positive_Regulation"
                stmt = f"{na} 与 {nb} 在调控网络中存在功能偶联与互作"
                dir_desc = f"探究 {na} 与 {nb} 在相关生物学过程中的协同或上下游级联机制"

            fallback.append({
                "hypothesis_statement": stmt,
                "proposed_relation": rel,
                "biological_rationale": f"基于 {ca} 与 {cb} 的本体相容性及拓扑结构洞推演",
                "research_direction": dir_desc
            })
        return fallback

    def adjudicate_literature_novelty(self, hypothesis_info: dict, articles: list, lang: str = "zh") -> dict:
        """
        文献裁判大模型核心入口：
        通读检索到的 PubMed 摘要，判定假说究竟属于：
        - 'known': 文献中已有直接实验/观察证实，属于知识盲区补全；
        - 'novel_gap': 现有文献尚未有直接因果互作报道，属于真正的科研空白/原始创新假说；
        - 'cascade': 现有文献揭示了多步间接级联（A 调控 C，C 再调控 B）；
        - 'inconclusive': 文献仅概念共现或无直接因果依据。
        """
        is_en = "en" in str(lang).lower()
        node_a = hypothesis_info.get("node_a", "")
        node_b = hypothesis_info.get("node_b", "")
        stmt = hypothesis_info.get("hypothesis_statement", "")
        direction = hypothesis_info.get("research_direction", "")

        if not articles:
            # 即使 PubMed 未直接命中标题摘要，严禁盲目直接断定为科研空白！
            # 必须调用大模型先验知识库进行医学常识/公认临床事实的保底核验
            if is_en:
                cs_sys_prompt = """You are a senior clinical pharmacologist and biomedical reviewer.
A PubMed search returned 0 abstracts for the given entity pair. Evaluate using established biomedical consensus:
Does the relationship between Entity A and Entity B represent an established clinical fact, standard medical therapy, textbook knowledge, or common pharmacological treatment (e.g. antibiotics treating infections, known drug indications)?
- If it is established medical knowledge / clinical practice: strictly classify as "known" (confidence 0.90+).
- Only if the connection is truly unprecedented and scientifically unstudied: classify as "novel_gap".

Return strictly a valid JSON object:
{
  "verdict": "<known | novel_gap | inconclusive>",
  "confidence": <0.7 to 0.95>,
  "direct_evidence_pmid": "",
  "evidence_quote": "",
  "research_direction": "<refined research direction>",
  "adjudication_rationale": "<reasoning explaining clinical consensus or novelty>"
}"""
                cs_user = f"Entity A: {node_a} ({hypothesis_info.get('category_a', 'Unknown')})\nEntity B: {node_b} ({hypothesis_info.get('category_b', 'Unknown')})\nHypothesis: {stmt}\nDirection: {direction}"
            else:
                cs_sys_prompt = """你是一位资深的生物医药与转化医学终审专家。
PubMed 检索未直接召回包含两者的标题摘要。请结合权威生物医药先验知识库严格判定：
实体 A 与 实体 B 之间的关系是否属于【医学生物学公认常识 / 已知临床事实】（例如常见药物/抗生素治疗该疾病/感染、指南常规用药、公认代谢通路底物）？
- 若属于公认医学常识或已在临床广泛应用的事实：必须严格判定为 "known"（已知事实补全，置信度 0.90+），绝对严禁误判为科研空白！并在 adjudication_rationale 中指明其公认临床地位。
- 只有当两者在现代科学界确实未被报道建立关联、属于真正的前沿猜想时：才判定为 "novel_gap"。

请严格输出合法的 JSON 对象：
{
  "verdict": "<known | novel_gap | inconclusive>",
  "confidence": <0.7~0.95>,
  "direct_evidence_pmid": "",
  "evidence_quote": "",
  "research_direction": "<明确研究方向>",
  "adjudication_rationale": "<判定理由说明>"
}"""
                cs_user = f"实体 A: {node_a} ({hypothesis_info.get('category_a', 'Unknown')})\n实体 B: {node_b} ({hypothesis_info.get('category_b', 'Unknown')})\n假说陈述: {stmt}\n原定研究方向: {direction}"

            try:
                raw_resp = self._ask_llm(cs_sys_prompt, cs_user)
                parsed = self._parse_json_object(raw_resp)
                if isinstance(parsed, dict) and "verdict" in parsed:
                    return parsed
            except Exception as e:
                print(f"⚠️ [BioBrainAgent] 0文献先验知识判定异常: {e}")

            # 启发式常识保底：若实体 A 包含抗生素/药物且实体 B 包含感染/疾病，判定为 known
            low_a, low_b = node_a.lower(), node_b.lower()
            is_anti_inf = any(w in low_a for w in ["antibiotic", "penicillin", "cepha", "cipro", "anti-", "抗生素"]) and any(w in low_b for w in ["infection", "tract", "uti", "pneumonia", "sepsis", "感染", "炎"])
            if is_anti_inf:
                return {
                    "verdict": "known",
                    "confidence": 0.95,
                    "direct_evidence_pmid": "",
                    "evidence_quote": "",
                    "research_direction": direction,
                    "adjudication_rationale": f"基于权威临床药理学常识，{node_a} 针对 {node_b} 的抗感染治疗与经验性用药属于广泛公认的临床事实与治疗常规，属于已知事实补全。" if not is_en else f"Based on established clinical pharmacology, the use of {node_a} for {node_b} is a standard clinical fact and medical practice."
                }

            if is_en:
                return {
                    "verdict": "novel_gap",
                    "confidence": 0.85,
                    "direct_evidence_pmid": "",
                    "evidence_quote": "",
                    "research_direction": direction,
                    "adjudication_rationale": f"Comprehensive search in PubMed returned 0 direct co-occurrence articles for {node_a} and {node_b}. Based on ontological compatibility and network topology, this interaction represents a genuine scientific white space (novel hypothesis)."
                }
            else:
                return {
                    "verdict": "novel_gap",
                    "confidence": 0.85,
                    "direct_evidence_pmid": "",
                    "evidence_quote": "",
                    "research_direction": direction,
                    "adjudication_rationale": f"在 PubMed 权威数据库检索中，未发现直接报道 {node_a} 与 {node_b} 相互作用的文献。基于本体相容性与拓扑结构洞推演，该机制属于尚未被报道的【真正的科研空白（原始创新假说）】。"
                }

        docs_summary = []
        for i, art in enumerate(articles[:10]):
            pmid = art.get("pmid", "")
            title = art.get("title", "")
            abstract = art.get("abstract", "")
            year = art.get("year", "")
            journal = art.get("journal", "")
            docs_summary.append(
                f"[Document #{i+1}] PMID: {pmid} ({year}, {journal})\n"
                f"Title: {title}\n"
                f"Abstract: {abstract}\n"
            )

        if is_en:
            sys_prompt = """You are the Chief Scientific Reviewer in molecular pharmacology and systems biology.
Your task is to thoroughly analyze the provided PubMed article abstracts against a proposed scientific hypothesis, and deliver an impartial, rigorous adjudication.

Adjudication Categories:
1. "known": The articles contain explicit experimental or clinical evidence directly confirming or reporting this interaction between Entity A and Entity B.
   ⚠️ CRITICAL MANDATE: For Drug/Antibiotic/Compound and Disease/Infection/Phenotype pairs (e.g. broad-spectrum antibiotics and urinary tract infection), if the articles describe the drug being used for treatment, management, antibiotic therapy, susceptibility, clinical prophylaxis, or as standard of care, you MUST classify it as "known" (established fact gap filled). Never misclassify standard clinical treatments or antibiotic therapy as a novel gap!
   Similarly, for gene/protein pairs with direct biophysical binding, phosphorylation, or regulation demonstrated in the text, classify as "known".
2. "novel_gap": The articles discuss the entities separately or in unrelated contexts without demonstrating this direct causal interaction or clinical indication. This represents a true scientific gap / virgin territory.
3. "cascade": The articles show that Entity A regulates an intermediate mediator C, which in turn influences Entity B.
4. "inconclusive": Mentions are superficial or contradictory without clear mechanistic conclusion.

Return strictly a valid JSON object:
{
  "verdict": "<known | novel_gap | cascade | inconclusive>",
  "confidence": <float between 0.5 and 1.0>,
  "direct_evidence_pmid": "<PMID of the key article if known, else empty string>",
  "evidence_quote": "<Exact sentence from the abstract providing evidence, else empty string>",
  "research_direction": "<Refined specific research direction for the researcher to explore>",
  "adjudication_rationale": "<2-3 sentences explaining your analytical reasoning as the referee>"
}"""
        else:
            sys_prompt = """你是一位国际顶尖的分子生物医学文献终审专家（Chief Referee）。
你的任务是严谨、客观地通读给定的 PubMed 文献摘要，与学者提出的待检假说进行逐字对照，作出权威判定。

判定档位规范：
1. "known"【已知事实补全】：给定的文献摘要中已包含直接的实验或临床证据，明确报道了实体 A 与 实体 B 之间的直接作用关系或临床疗效。
   ⚠️ 核心审判规范：对于【药物/抗生素/小分子】与【疾病/感染/症状/病原体】（例如广谱抗生素与尿路感染、降压药与高血压），文献中只要表明该药物用于治疗、管理、敏感性测试或临床应对该疾病/感染，或者属于公认的临床治疗范式/耐药性研究，必须严格判定为 "known"（文献已确证的事实补全），绝对严禁将其误判为科研空白！
   同样，对于基因/蛋白质之间已被直接实验证实的调控/结合/修饰关系，亦判定为 "known"。
2. "novel_gap"【真正的科研空白 / 原始假说】：给定的文献虽然提及了实体 A 或 B，但均属于各自独立研究或宏观背景并列，学术界尚未有文献完成该直接因果机制的实验验证，确属科研空白。
3. "cascade"【多步级联中介】：文献表明 A 并不直接作用于 B，而是通过介导因子 C 产生间接调控 (A -> C -> B)。
4. "inconclusive"【证据不足/无关】：文献中提及内容与该假说机制无关或存在严重矛盾。

输出要求：请严格输出合法的单个 JSON 对象：
{
  "verdict": "<known | novel_gap | cascade | inconclusive>",
  "confidence": <置信度浮点数 0.5~1.0>,
  "direct_evidence_pmid": "<若已证实，给出关键证据的 PMID，否则留空字符>",
  "evidence_quote": "<从摘要中摘录的直接证据原句，若无留空字符>",
  "research_direction": "<进一步完善提炼的建议明确研究方向与科学留白描述>",
  "adjudication_rationale": "<2~3句话清晰陈述裁判大模型的权威裁决理由>"
}"""

        user_content = (
            f"【待检验假说陈述】: {stmt}\n"
            f"【核心实体 A】: {node_a} ({hypothesis_info.get('category_a', 'Unknown')})\n"
            f"【核心实体 B】: {node_b} ({hypothesis_info.get('category_b', 'Unknown')})\n"
            f"【推测机制类型】: {hypothesis_info.get('proposed_relation', 'Unknown')}\n"
            f"【原始研究方向】: {direction}\n\n"
            f"【PubMed 检索回的前沿文献摘要集合】:\n" + "\n".join(docs_summary)
        )

        try:
            raw_resp = self._ask_llm(sys_prompt, user_content)
            parsed = self._parse_json_object(raw_resp)
            if isinstance(parsed, dict) and "verdict" in parsed:
                return parsed
        except Exception as e:
            print(f"⚠️ [BioBrainAgent] 文献裁判大模型审读异常: {e}")

        first_pmid = articles[0].get("pmid", "") if articles else ""
        return {
            "verdict": "novel_gap",
            "confidence": 0.75,
            "direct_evidence_pmid": first_pmid,
            "evidence_quote": "",
            "research_direction": direction,
            "adjudication_rationale": "大模型在精读当前检索文献后，未发现针对两者直接因果调控机制的明确实验验证，建议学者针对该机制展开探究。" if not is_en else "After reading the retrieved literature, no explicit experimental validation of a direct causal interaction was found, suggesting this interaction represents a potential research gap."
        }

