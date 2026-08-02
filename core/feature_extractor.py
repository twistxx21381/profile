"""
需求4 —— 行为特征提取器

在 dialogue_act_classifier 完成行为分类后使用。
从已分类的会话轮次中，按不同类型提取特征：

  特征类别          数据源              提取目标
  ───────────────  ──────────────────  ──────────────────────
  重复模式          纯 REFINE（排除    用户反复提出的修改要求
                    INITIATE+REFINE）
  修正识别          仅 CORRECT 轮次     用户纠正/否定的内容
  稳定选择          INITIATE+REFINE    用户发起时自带的格式/内容要求（首轮多标签轮次）
  异常偏离          会话级统计信息      轮数/纠正数异常的会话

  TASK_INPUT 和 PROVIDE_INFO 轮次不进入本模块（分别由流水线下游和 memory_extractor 处理）。

输出: DraftProfile 列表，每个包含 ExtractedFeatures
"""

import json
import logging
import os
import re
from typing import List, Dict

from .llm_client import LLMClient
from .prompt_common import COMMON_PROMPT_CONSTRAINTS
from .semantic_dedup import semantic_deduplicate
from .feature_tracker import FeatureRegistry
from models.dialogue import Session
from models.profile import (
    ExtractedFeatures,
    FeatureItem,
    AbnormalDeviation,
    DraftProfile,
)

logger = logging.getLogger("FeatureExtractor")

DEFAULT_FEATURE_CHUNK_SIZE = 20
CORRECTION_FEATURE_CHUNK_SIZE = 15


# ── 安全构造器 ───────────────────────────────────────────────

def _safe_feature(item: dict) -> FeatureItem:
    """防御性构造 FeatureItem，避免 LLM 返回意外字段时崩溃"""
    return FeatureItem(
        description=str(item.get("description", "") or ""),
        evidence=str(item.get("evidence", "") or ""),
        segment_id=str(item.get("segment_id", "") or ""),
    )


def _safe_deviation(item: dict) -> AbnormalDeviation:
    """防御性构造 AbnormalDeviation"""
    return AbnormalDeviation(
        condition=str(item.get("condition", "") or ""),
        description=str(item.get("description", "") or ""),
        evidence=str(item.get("evidence", "") or ""),
    )


# ── 各分类的 system prompt ───────────────────────────────────
REPEAT_PATTERN_PROMPT = COMMON_PROMPT_CONSTRAINTS + """
你是一个用户习惯候选提取模块。请分析以下同一用户、同一 Profile 下的
「REFINE（额外细化）」类单个 Segment，提取其中明确表达的、可执行的新增要求。

【输入范围】

- 输入记录均来自同一 user_id 和同一 profile_name。
- 只分析后续轮次中的 REFINE 记录。
- 若某条记录同时包含 INITIATE，则它属于“首轮稳定选择”候选，
  不应在本任务中分析。

【处理边界】

- 每个输入 Segment 必须独立分析，不得跨 Segment 合并或补造证据。
- 每个输出项只能引用一个真实存在的 segment_id，evidence 只能来自该 Segment。
- 不统计 Session 数量、occurrence_count 或特征准入状态，这些由后续代码处理。
- 跨 Session 去重、证据合并和准入判断不属于本模块职责。

【判定规则】

1. 只提取当前 Segment 中明确表达的、可执行的新增要求。
2. 不要仅因出现相同关键词就生成或合并特征；目标和要求方向都必须一致。
3. 不要把多个不同要求概括为过于宽泛、不可执行的习惯。
4. 描述必须可以写入当前 Profile，且不得超出当前 Segment 证据。
5. 没有明确候选时，返回空数组。

【输出要求】

只返回 JSON，不要解释，不要 Markdown。

格式:
{
  "repeat_patterns": [
      {
      "segment_id": "输入中真实存在的 Segment ID",
      "description": "当前 Segment 中明确表达的可执行要求",
      "evidence": "当前 Segment 中支持该候选的原文"
    }
  ]
}
"""


CORRECTION_PROMPT = COMMON_PROMPT_CONSTRAINTS + """
你是一个用户行为候选提取模块。请分析以下同一用户、同一 Profile 下的
「CORRECT（修正模型回答）」类单个 Segment，提取其中明确表达的修正内容。

【输入范围】

- 输入记录均来自同一 user_id 和同一 profile_name。
- 输入中的 CORRECT 已经过前序分类筛选，代表用户修正模型回答。

【处理边界】

- 每个输入 Segment 必须独立分析，不得跨 Segment 合并或补造证据。
- 每个输出项只能引用一个真实存在的 segment_id，evidence 只能来自该 Segment。
- 跨 Session 去重、证据合并和特征准入判断由后续代码完成。

【判定规则】

1. 只提取当前 Segment 中用户明确表达的修正内容。
2. 单次修正可以作为候选，但不能表述为已经确认的长期规则。
3. 不计算置信度，不生成黑名单或永久偏好结论。
4. 规则只适用于当前 profile_name，不得自动推广。
5. 没有明确修正候选时，返回空数组。

【输出要求】

只返回 JSON，不要解释，不要 Markdown。

格式:
{
  "corrections": [
    {
      "segment_id": "输入中真实存在的 Segment ID",
      "description": "当前 Segment 中明确表达的修正规则候选",
      "evidence": "当前 Segment 中支持该候选的原文"
    }
  ]
}
"""


STABLE_SELECTION_PROMPT = COMMON_PROMPT_CONSTRAINTS + """
你是一个用户偏好候选提取模块。请分析同一用户、同一 Profile 下的
首轮单个 Segment，提取用户主动带入的、可能形成稳定偏好的要求。

【输入范围】

- 只分析同时包含 INITIATE 和 REFINE 的首轮记录。
- 不分析仅包含 INITIATE 的记录。

【处理边界】

- 每个输入 Segment 必须独立分析，不得跨 Segment 合并或补造证据。
- 每个输出项只能引用一个真实存在的 segment_id，evidence 只能来自该 Segment。
- 当前任务的材料、实体、数据和一次性条件不属于稳定偏好。
- 跨 Session 去重、证据合并和准入判断由后续代码完成。

【判定规则】

1. 只关注当前 Segment 中用户主动提出的格式、重点、风格、篇幅、字段、
   流程、交付方式或信息来源要求。
2. 不要把当前任务材料、业务实体或一次性条件当成稳定偏好。
3. 不要输出抽象、不可执行的概括。
4. 跨 Session 是否成立由后续代码处理。
5. 没有明确候选时，返回空数组。

【输出要求】

只返回 JSON，不要解释，不要 Markdown。

格式:
{
  "stable_selections": [
    {
      "segment_id": "输入中真实存在的 Segment ID",
      "description": "当前 Segment 中明确表达的稳定偏好候选",
      "evidence": "当前 Segment 中支持该候选的原文"
    }
  ]
}
"""


def _chunk_list(items: List[str], chunk_size: int) -> List[List[str]]:
    """按固定条数切分输入，避免单次 LLM 请求过长。"""
    if chunk_size <= 0:
        return [items]
    return [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]


def _call_feature_llm(
    llm: LLMClient,
    system_prompt: str,
    user_prompt: str,
    output_key: str,
    log_label: str,
) -> List[FeatureItem]:
    """调用 LLM 并读取指定 key 下的 FeatureItem 列表。"""
    model = llm.get_pipeline_model("feature_extractor")
    try:
        raw = llm.chat_json(
            system_prompt,
            user_prompt,
            model=model,
            temperature=0.2,
        )
        return [_safe_feature(item) for item in raw.get(output_key, [])]
    except Exception as e:
        logger.warning(f"{log_label}失败: {e}")
        return []


def _format_segment_records(records: List[dict]) -> str:
    rows = []
    for record in records:
        rows.append(
            f"[{record['segment_id']}] "
            f"Session={record['session_id']} Turn={record['turn_id']} "
            f"Act={record['act']}\n"
            f"原始片段: {record['text']}"
        )
    return "\n".join(rows)


def _bind_segment_evidence(
    features: List[FeatureItem], records: List[dict]
) -> List[FeatureItem]:
    """Bind every LLM result to one validated source segment."""
    record_map = {record["segment_id"]: record for record in records}
    bound = []
    for feature in features:
        record = record_map.get(feature.segment_id)
        if not record:
            logger.warning(
                "LLM 返回无效或缺失 segment_id，丢弃特征: %s",
                feature.description[:60],
            )
            continue
        feature.session_id = record["session_id"]
        feature.turn_id = record["turn_id"]
        feature.evidence = (
            f"{record['session_id']}/{record['turn_id']}/"
            f"{record['segment_id']}「{record['text']}」"
        )
        bound.append(feature)
    return bound


def _extract_features_batched(
    records: List[dict],
    system_prompt: str,
    output_key: str,
    feature_label: str,
    prompt_header: str,
    llm: LLMClient,
    chunk_size: int,
) -> List[FeatureItem]:
    """
    分批提取局部特征，再统一合并。

    单批时保持原有行为；多批时局部阶段先保留候选，最终合并阶段再判断跨
    session 重复、父子包含与准入过滤。
    """
    if not records:
        return []

    chunks = _chunk_list(records, chunk_size)
    if len(chunks) == 1:
        user_prompt = (
            prompt_header
            + "\n\n每个 segment 必须独立判断，不要跨 segment 合并。"
            + "每个返回项必须带回对应的 segment_id。\n\n"
            + _format_segment_records(records)
        )
        return _bind_segment_evidence(_call_feature_llm(
            llm,
            system_prompt,
            user_prompt,
            output_key,
            feature_label,
        ), records)

    logger.info(
        f"{feature_label}输入共 {len(records)} 条，按每批 {chunk_size} 条切为 {len(chunks)} 批"
    )

    partial_features: List[FeatureItem] = []
    local_hint = (
        "注意：这是分批局部提取。本批只负责提取可执行的局部候选特征，"
        "不需要在本批内完成最终跨 session 频次判断；最终会在跨批合并阶段统一去重、"
        "合并和过滤。请仍然避免把当前任务材料误当成长期偏好。"
    )
    for idx, chunk in enumerate(chunks, 1):
        user_prompt = (
            f"{prompt_header}\n"
            f"当前为第 {idx}/{len(chunks)} 批，共 {len(chunk)} 条。\n"
            f"{local_hint}\n\n"
            + "每个 segment 必须独立判断，不要跨 segment 合并；每个返回项必须带回对应的 segment_id。\n\n"
            + _format_segment_records(chunk)
        )
        partial_features.extend(
            _bind_segment_evidence(_call_feature_llm(
                llm,
                system_prompt,
                user_prompt,
                output_key,
                f"{feature_label}第{idx}批提取",
            ), chunk)
        )

    # Keep every segment-level result; global semantic deduplication runs later.
    return partial_features



# ── 统计与异常检测 ───────────────────────────────────────────

def _iqr_upper_bound(values: List[float]) -> float:
    """计算 IQR 上界 (Q3 + 1.5*IQR)，用于异常检测"""
    if len(values) < 2:
        return float("inf")  # 样本不足时不做限制
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    q1 = sorted_vals[n // 4]
    q3 = sorted_vals[3 * n // 4]
    iqr = q3 - q1
    return q3 + 1.5 * iqr


def _compute_session_stats(sessions: List[Session]) -> dict:
    """
    计算会话级别统计信息，用 IQR 方法检测异常。
    返回:
    {
      "total_sessions": N,
      "session_stats": [...],
      "baseline": {"turn_iqr_upper", "correction_iqr_upper", "total_sessions"}
    }
    """
    stats = []
    for s in sessions:
        correction_count = sum(
            1 for t in s.turns if "CORRECT" in t.dialogue_acts
        )
        summary_parts = []
        for t in s.turns[:2]:
            summary_parts.append(t.user_message[:120])
        summary = " | ".join(summary_parts)

        stats.append({
            "session_id": s.session_id,
            "total_turns": len(s.turns),
            "correction_count": correction_count,
            "summary": summary,
        })

    turn_values = [st["total_turns"] for st in stats]
    corr_values = [st["correction_count"] for st in stats]

    baseline = {
        "turn_iqr_upper": _iqr_upper_bound(turn_values),
        "correction_iqr_upper": _iqr_upper_bound(corr_values),
        "total_sessions": len(sessions),
    }

    return {
        "total_sessions": len(sessions),
        "session_stats": stats,
        "baseline": baseline,
    }


# ── 四类特征提取 ─────────────────────────────────────────────

def _segment_records(
    sessions: List[Session],
    required_acts: set,
    require_turn_acts: set = None,
    exclude_turn_acts: set = None,
) -> List[dict]:
    records = []
    for session in sessions:
        for turn in session.turns:
            turn_acts = set(turn.dialogue_acts or [])
            if require_turn_acts and not require_turn_acts.issubset(turn_acts):
                continue
            if exclude_turn_acts and exclude_turn_acts & turn_acts:
                continue
            for index, segment in enumerate(turn.segments or []):
                if not isinstance(segment, dict):
                    continue
                text = str(segment.get("text", "") or "").strip()
                acts = set(segment.get("acts") or [])
                if not text or not required_acts.issubset(acts):
                    continue
                records.append({
                    "segment_id": f"{session.session_id}:{turn.turn_id}:{index}",
                    "session_id": session.session_id,
                    "turn_id": turn.turn_id,
                    "act": "+".join(sorted(acts)),
                    "text": text,
                })
    return records


def extract_abnormal_deviations(sessions: List[Session], llm: LLMClient = None) -> List[AbnormalDeviation]:
    """基于 IQR 统计阈值检测异常会话，不依赖 LLM"""
    stats = _compute_session_stats(sessions)

    if stats["total_sessions"] < 2:
        logger.info(f"会话数不足 ({stats['total_sessions']})，跳过异常偏离分析")
        return []

    baseline = stats["baseline"]
    deviations = []

    for s in stats["session_stats"]:
        is_abnormal = False
        reasons = []

        if s["total_turns"] > baseline["turn_iqr_upper"]:
            is_abnormal = True
            reasons.append(f"轮数{s['total_turns']}超出正常上限({baseline['turn_iqr_upper']:.1f})")

        if s["correction_count"] > baseline["correction_iqr_upper"]:
            is_abnormal = True
            reasons.append(f"CORRECT次数{s['correction_count']}超出正常上限({baseline['correction_iqr_upper']:.1f})")

        if is_abnormal:
            deviations.append(AbnormalDeviation(
                condition="触发条件待用户确认",
                description=f"会话 {s['session_id']} 异常: {'; '.join(reasons)}",
                evidence=s["summary"],
            ))

    if deviations:
        logger.info(f"检测到 {len(deviations)} 个异常会话")
    return deviations


# ── 跨类别去重 ────────────────────────────────────────────────

def _jaccard_similar(a: str, b: str) -> float:
    """中文字符级别的 Jaccard 相似度。"""
    set_a, set_b = set(a), set(b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


# ── 入口 ──────────────────────────────────────────────────────

def extract_repeat_patterns(sessions: List[Session], llm: LLMClient) -> List[FeatureItem]:
    records = _segment_records(
        sessions, {"REFINE"}, exclude_turn_acts={"INITIATE"}
    )
    if not records:
        return []
    return _extract_features_batched(
        records, REPEAT_PATTERN_PROMPT, "repeat_patterns", "重复模式",
        f"共 {len(records)} 个 REFINE 语义片段，请逐条提取候选特征：",
        llm, DEFAULT_FEATURE_CHUNK_SIZE,
    )


def extract_corrections(sessions: List[Session], llm: LLMClient) -> List[FeatureItem]:
    records = _segment_records(sessions, {"CORRECT"})
    if not records:
        return []
    return _extract_features_batched(
        records, CORRECTION_PROMPT, "corrections", "修正模式",
        f"共 {len(records)} 个 CORRECT 语义片段，请逐条提取候选特征：",
        llm, CORRECTION_FEATURE_CHUNK_SIZE,
    )


def extract_stable_selections(sessions: List[Session], llm: LLMClient) -> List[FeatureItem]:
    records = _segment_records(
        sessions, {"REFINE"}, require_turn_acts={"INITIATE", "REFINE"}
    )
    if not records:
        return []
    return _extract_features_batched(
        records, STABLE_SELECTION_PROMPT, "stable_selections", "稳定选择",
        f"共 {len(records)} 个 INITIATE+REFINE 语义片段，请逐条提取候选特征：",
        llm, DEFAULT_FEATURE_CHUNK_SIZE,
    )


def extract_features(
    profile: str,
    profile_name: str,
    sessions: List[Session],
    llm: LLMClient = None,
) -> ExtractedFeatures:
    """从已分类的会话中提取四类行为特征（按类型分组分别提取）"""
    if llm is None:
        llm = LLMClient.get_instance()

    logger.info(
        f"开始提取 Profile [{profile_name}] 的行为特征，"
        f"{len(sessions)} 个会话..."
    )

    repeat_patterns = extract_repeat_patterns(sessions, llm)
    corrections = extract_corrections(sessions, llm)
    stable_selections = extract_stable_selections(sessions, llm)
    abnormal_deviations = extract_abnormal_deviations(sessions, llm)

    raw = ExtractedFeatures(
        repeat_patterns=repeat_patterns,
        corrections=corrections,
        stable_selections=stable_selections,
        abnormal_deviations=abnormal_deviations,
    )
    # 思路一：Jaccard 跨类别去重（corrections > repeat > stable）
    deduped = _semantic_dedup_features(raw, llm)

    logger.info(
        f"Profile [{profile_name}] 提取结果: "
        f"重复={len(deduped.repeat_patterns)}, 纠正={len(deduped.corrections)}, "
        f"稳定={len(deduped.stable_selections)}, 异常={len(deduped.abnormal_deviations)}"
    )

    return deduped


MIN_FEATURE_SESSIONS = 3


def _evidence_session_ids(evidence: str, valid_session_ids: set) -> List[str]:
    """Extract distinct, valid Session IDs from an LLM evidence string."""
    if not evidence or not valid_session_ids:
        return []
    found = []
    for session_id in sorted(valid_session_ids, key=len, reverse=True):
        pattern = rf"(?<![A-Za-z0-9_-]){re.escape(session_id)}(?![A-Za-z0-9_-])"
        if re.search(pattern, str(evidence)):
            found.append(session_id)
    return found


def _filter_admissible_features(
    features: ExtractedFeatures,
    tracked_by_description: Dict[str, object],
) -> ExtractedFeatures:
    """Keep only features supported by three or more distinct Sessions."""
    def keep(items: List[FeatureItem]) -> List[FeatureItem]:
        result = []
        for item in items:
            tracked = tracked_by_description.get(item.description)
            source_sessions = set(getattr(tracked, "source_sessions", []))
            if len(source_sessions) >= MIN_FEATURE_SESSIONS:
                item.source_sessions = sorted(source_sessions)
                result.append(item)
            else:
                logger.info(
                    "特征未达到准入门槛，跳过维度映射: %s (sessions=%s)",
                    item.description[:60],
                    sorted(source_sessions),
                )
        return result

    return ExtractedFeatures(
        repeat_patterns=keep(features.repeat_patterns),
        corrections=keep(features.corrections),
        stable_selections=keep(features.stable_selections),
        abnormal_deviations=features.abnormal_deviations,
    )


def run_feature_extractor(
    user_id: str,
    profile_groups: Dict[str, List[Session]],
    llm: LLMClient = None,
) -> List[DraftProfile]:
    """特征提取阶段入口"""
    if llm is None:
        llm = LLMClient.get_instance()

    logger.info(f"========== 开始提取用户 [{user_id}] 的行为特征 ==========")
    profiles = {s["id"]: s["name"] for s in llm.get_profiles()}

    storage = llm.get_storage_config()
    data_dir = storage.get("data_dir", "./data_cache")
    os.makedirs(data_dir, exist_ok=True)

    draft_profiles = []
    for profile, sessions in profile_groups.items():
        profile_name = profiles.get(profile, profile)
        features = extract_features(profile, profile_name, sessions, llm)

        # 持久化跨 Session 特征注册表，供后续运行累计出现次数和证据 Session。
        registry = FeatureRegistry(profile_name, data_dir, user_id=user_id)
        registry.load()
        valid_session_ids = {session.session_id for session in sessions}
        tracked_by_description = {}
        for source_type, items in [
            ("repeat_pattern", features.repeat_patterns),
            ("correction", features.corrections),
            ("stable_selection", features.stable_selections),
        ]:
            for item in items:
                if not item.description:
                    continue
                session_ids = _evidence_session_ids(item.evidence, valid_session_ids)
                if not session_ids:
                    logger.warning(
                        "特征缺少可验证的原始 Session 证据，跳过注册: %s",
                        item.description[:60],
                    )
                    continue
                for session_id in session_ids:
                    tracked_by_description[item.description] = registry.register_feature(
                        item.description, session_id, source_type, llm
                    )
        features = _filter_admissible_features(features, tracked_by_description)
        logger.info(f"Profile [{profile_name}] 特征注册表统计: {registry.stats()}")

        draft = DraftProfile(
            profile=profile,
            profile_name=profile_name,
            raw_features=features,
            mapped_dimensions=None,
        )
        draft_profiles.append(draft)

    # 保存中间结果（按 profile 分文件，避免多 profile 时互相覆盖）
    storage = llm.get_storage_config()
    data_dir = storage.get("data_dir", "./data_cache")
    os.makedirs(data_dir, exist_ok=True)

    for dp in draft_profiles:
        export_data = {
            "user_id": user_id,
            "profile": dp.profile,
            "profile_name": dp.profile_name,
            "extracted_features": {
                "repeat_patterns": [
                    {"description": f.description, "evidence": f.evidence,
                     "segment_id": f.segment_id, "session_id": f.session_id,
                     "turn_id": f.turn_id, "source_sessions": f.source_sessions}
                    for f in dp.raw_features.repeat_patterns
                ],
                "corrections": [
                    {"description": f.description, "evidence": f.evidence,
                     "segment_id": f.segment_id, "session_id": f.session_id,
                     "turn_id": f.turn_id, "source_sessions": f.source_sessions}
                    for f in dp.raw_features.corrections
                ],
                "stable_selections": [
                    {"description": f.description, "evidence": f.evidence,
                     "segment_id": f.segment_id, "session_id": f.session_id,
                     "turn_id": f.turn_id, "source_sessions": f.source_sessions}
                    for f in dp.raw_features.stable_selections
                ],
                "abnormal_deviations": [
                    {"condition": f.condition, "description": f.description,
                     "evidence": f.evidence}
                    for f in dp.raw_features.abnormal_deviations
                ],
            },
        }

        file_path = os.path.join(data_dir, f"extracted_features_{user_id}_{dp.profile}.json")
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)
        logger.info(f"Profile [{dp.profile}] 特征已保存至: {file_path}")

    logger.info(f"用户 [{user_id}] 的特征提取完成，共 {len(draft_profiles)} 个 Profile")
    return draft_profiles


def _semantic_dedup_features(
    features: ExtractedFeatures,
    llm: LLMClient,
) -> ExtractedFeatures:
    """使用 profile-main 的语义去重策略，保留纠错规则优先级。"""
    categories = [
        ("corrections", features.corrections),
        ("repeat_patterns", features.repeat_patterns),
        ("stable_selections", features.stable_selections),
    ]
    all_items = [
        (category, item)
        for category, items in categories
        for item in items
        if item.description
    ]
    if len(all_items) <= 1:
        kept = {category: [] for category, _ in categories}
        for category, item in all_items:
            kept[category].append(item)
    else:
        kept_indices = set(semantic_deduplicate(
            [item.description for _, item in all_items], llm
        ))
        # Keep evidence from segments removed by semantic deduplication.
        kept_candidates = sorted(kept_indices)
        for index, (_, source_item) in enumerate(all_items):
            if index in kept_indices or not kept_candidates:
                continue
            source_chars = set(source_item.description)
            target_index = max(
                kept_candidates,
                key=lambda candidate: (
                    len(source_chars & set(all_items[candidate][1].description))
                    / max(1, len(source_chars | set(all_items[candidate][1].description)))
                ),
            )
            target_item = all_items[target_index][1]
            evidence_parts = [part for part in target_item.evidence.split("；") if part]
            if source_item.evidence and source_item.evidence not in evidence_parts:
                evidence_parts.append(source_item.evidence)
                target_item.evidence = "；".join(evidence_parts)
        kept = {category: [] for category, _ in categories}
        consumed = set()
        for priority in ("corrections", "repeat_patterns", "stable_selections"):
            for index, (category, item) in enumerate(all_items):
                if index in consumed or category != priority:
                    continue
                if index in kept_indices:
                    kept[category].append(item)
                    consumed.add(index)

    return ExtractedFeatures(
        repeat_patterns=kept["repeat_patterns"],
        corrections=kept["corrections"],
        stable_selections=kept["stable_selections"],
        abnormal_deviations=features.abnormal_deviations,
    )
