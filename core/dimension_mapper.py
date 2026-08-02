"""
需求4 —— 维度映射器

将阶段2提取的行为特征映射到 Profile 的七大维度。
维度定义与 ~/.claude/CLAUDE.md 中 Profile 七个维度一致。

v2: 输出格式改为 CandidateRule 列表，携带结构化 EvidenceTurn 证据。
    LLM 用整数轮次索引引用证据，后处理从 Session 数据解析。
"""

import json
import logging
import os
import re
from typing import List, Dict

from .llm_client import LLMClient
from .prompt_common import COMMON_PROMPT_CONSTRAINTS
from .semantic_dedup import semantic_deduplicate, semantic_match_existing
from .profile_manager import load_profile
from .profile_governance import split_governed_candidate_rules
from models.dialogue import Session
from models.profile import (
    ExtractedFeatures,
    ProfileDimensions,
    EvidenceTurn,
    CandidateRule,
    DraftProfile,
)

logger = logging.getLogger("DimensionMapper")

# Profile 八大维度（七大维度 + 场景记忆，与 CLAUDE.md 定义一致）
EIGHT_DIMENSIONS = {
    "applicable_scenario": "适用场景 — 何时启用、何时不启用、多场景如何选",
    "skill_dependencies": "技能依赖 — 本场景用到哪些 Skill、必选还是可选",
    "goal_criteria": "目标标准 — 业务目标、完成定义、价值取舍",
    "process_orchestration": "流程编排 — 多个 Skill 的执行顺序、并行与衔接",
    "collaboration_standards": "协作规范 — 暂停、汇报、异常与委托",
    "knowledge_presets": "知识预设 — 信源偏好、附件、Memory 取用",
    "delivery_standards": "交付规范 — 体裁、格式、篇幅、禁忌措辞",
    "scene_memory": "场景记忆 — 跨次执行的稳定事实键值对（工号、项目名、数据源等）",
}

# backward-compat alias
SEVEN_DIMENSIONS = {k: v for k, v in EIGHT_DIMENSIONS.items() if k != "scene_memory"}

# user_message 截断长度，控制 LLM prompt token
MAX_USER_MESSAGE_LEN = 300

# 候选规则去重阈值。中文短句用字符级 Jaccard，比词切分更稳一些。
RULE_DUPLICATE_THRESHOLD = 0.75

# scene_memory 最终会作为 YAML key 写入 Profile，提前限制为安全、稳定的键名。
MEMORY_FIELD_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
MIN_FEATURE_SESSIONS = 3


def _build_segment_index(sessions: List[Session]) -> List[dict]:
    """将已分类对话片段展平为唯一的证据索引。"""
    segment_index = []
    for session in sessions:
        for turn in session.turns:
            for index, segment in enumerate(turn.segments or []):
                if not isinstance(segment, dict):
                    continue
                text = str(segment.get("text", "") or "").strip()
                acts = list(segment.get("acts") or turn.dialogue_acts or [])
                if not text:
                    continue
                segment_id = str(
                    segment.get("segment_id")
                    or f"{session.session_id}:{turn.turn_id}:{index}"
                )
                segment_index.append({
                    "segment_id": segment_id,
                    "session_id": session.session_id,
                    "turn_id": turn.turn_id,
                    "dialogue_acts": acts or ["UNKNOWN"],
                    "text": text[:MAX_USER_MESSAGE_LEN],
                })
    return segment_index


def _build_features_dict(features: ExtractedFeatures) -> dict:
    """将 ExtractedFeatures 序列化为可送入 LLM 的字典"""
    return {
        "repeat_patterns": [
            {"description": f.description, "evidence": f.evidence,
             "segment_id": f.segment_id,
             "source_sessions": f.source_sessions}
            for f in features.repeat_patterns
        ],
        "corrections": [
            {"description": f.description, "evidence": f.evidence,
             "segment_id": f.segment_id,
             "source_sessions": f.source_sessions}
            for f in features.corrections
        ],
        "stable_selections": [
            {"description": f.description, "evidence": f.evidence,
             "segment_id": f.segment_id,
             "source_sessions": f.source_sessions}
            for f in features.stable_selections
        ],
        "abnormal_deviations": [
            {"condition": f.condition, "description": f.description, "evidence": f.evidence}
            for f in features.abnormal_deviations
        ],
    }


def _filter_mappable_features(features: ExtractedFeatures) -> ExtractedFeatures:
    """Defensive downstream admission check for feature-to-dimension mapping."""
    def keep(items):
        result = []
        for item in items:
            source_sessions = set(item.source_sessions or [])
            if len(source_sessions) >= MIN_FEATURE_SESSIONS:
                result.append(item)
            else:
                logger.info(
                    "跳过未达到三 Session 准入门槛的特征: %s (sessions=%s)",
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


def _filter_memory_candidates(
    memory_candidates: List[dict],
    valid_segment_ids: set = None,
) -> List[dict]:
    """只保留结构有效的 Memory 候选，最终是否写入由用户确认。"""
    filtered = []
    for candidate in memory_candidates:
        if not isinstance(candidate, dict):
            continue
        fact = candidate.get("fact", "")
        if not isinstance(fact, str) or not fact.strip():
            continue
        segment_id = str(candidate.get("segment_id", "") or "").strip()
        if valid_segment_ids is not None and segment_id not in valid_segment_ids:
            continue
        filtered.append(candidate)
    return filtered


def _build_memory_candidates_str(memory_candidates: List[dict]) -> str:
    """用 JSON 序列化 Memory 候选，避免拼接文本造成字段边界歧义。"""
    if not memory_candidates:
        return "（无）"
    return json.dumps(memory_candidates, ensure_ascii=False, indent=2)


def _resolve_evidence_segments(
    segment_index: List[dict],
    evidence_segment_ids: List[str],
) -> List[EvidenceTurn]:
    """将 LLM 返回的 segment_id 解析为精确的原始 Segment 证据。"""
    segment_map = {entry["segment_id"]: entry for entry in segment_index}
    evidence = []
    seen_ids = set()
    for raw_id in evidence_segment_ids:
        segment_id = str(raw_id or "").strip()
        if not segment_id or segment_id in seen_ids:
            continue
        entry = segment_map.get(segment_id)
        if not entry:
            logger.warning("LLM 返回无效 evidence_segment_id: %s", segment_id)
            continue
        seen_ids.add(segment_id)
        acts = entry["dialogue_acts"]
        act_str = "+".join(acts) if acts else "UNKNOWN"
        evidence.append(EvidenceTurn(
            session_id=entry["session_id"],
            turn_id=entry["turn_id"],
            segment_id=segment_id,
            dialogue_act=act_str,
            user_message=entry["text"],
        ))
    return evidence


def _normalize_rule_text(text: str) -> str:
    """归一化规则文本，用于轻量相似度去重。"""
    if not text:
        return ""
    normalized = text.lower()
    normalized = re.sub(r"^[\s\-*•·\d.、（）()]+", "", normalized)
    normalized = re.sub(r"[，。、“”‘’；：？！,.!?;:\s\-_—~～（）()【】\[\]{}<>《》]", "", normalized)
    for word in ("默认", "需要", "应当", "应该", "要求", "建议", "用户", "当前场景", "本场景"):
        normalized = normalized.replace(word, "")
    return normalized


def _jaccard_similar(a: str, b: str) -> float:
    """字符级 Jaccard 相似度。"""
    set_a, set_b = set(a), set(b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def _is_duplicate_rule_text(
    new_rule: str,
    existing_rule: str,
    llm: LLMClient = None,
) -> bool:
    """判断两条规则文本是否可视为重复。"""
    new_norm = _normalize_rule_text(new_rule)
    existing_norm = _normalize_rule_text(existing_rule)
    if not new_norm or not existing_norm:
        return False
    if new_norm in existing_norm or existing_norm in new_norm:
        return True
    if _jaccard_similar(new_norm, existing_norm) >= RULE_DUPLICATE_THRESHOLD:
        return True
    if llm is None:
        return False
    return semantic_match_existing(new_rule, [existing_rule], llm)


def _merge_evidence(target: CandidateRule, source: CandidateRule) -> None:
    """合并重复候选的证据轮次，避免通知时丢掉支撑材料。"""
    seen = {
        (e.session_id, e.turn_id, e.segment_id, e.dialogue_act, e.user_message)
        for e in target.evidence
    }
    for e in source.evidence:
        key = (e.session_id, e.turn_id, e.segment_id, e.dialogue_act, e.user_message)
        if key not in seen:
            target.evidence.append(e)
            seen.add(key)


def _dedup_candidate_rules_in_batch(rules: List[CandidateRule]) -> List[CandidateRule]:
    """
    对同一批候选规则去重。
    只比较相同 target_dimension 的规则；子 Profile 不参与文本去重。
    """
    kept: List[CandidateRule] = []
    for rule in rules:
        if not rule.target_dimension or rule.parent_profile_id:
            kept.append(rule)
            continue

        duplicate = None
        for existing in kept:
            if existing.target_dimension != rule.target_dimension:
                continue
            if existing.parent_profile_id:
                continue
            if rule.target_dimension == "scene_memory" and rule.memory_field != existing.memory_field:
                continue
            if _is_duplicate_rule_text(rule.candidate_rule, existing.candidate_rule):
                duplicate = existing
                break

        if duplicate:
            _merge_evidence(duplicate, rule)
        else:
            kept.append(rule)

    if len(kept) < len(rules):
        logger.info(f"同批候选规则去重: {len(rules)} → {len(kept)}")
    return kept


def _split_existing_dimension_rules(text: str) -> List[str]:
    """把现有 Profile 某一维度的大段 Markdown 文本拆成可比较的规则行。"""
    if not text:
        return []

    rules = []
    for line in text.splitlines():
        item = line.strip()
        item = re.sub(r"^\s*[-*•·]\s*", "", item)
        item = re.sub(r"^\s*\d+[.、]\s*", "", item)
        item = item.strip()
        if item:
            rules.append(item)

    return rules or [text.strip()]


def _filter_existing_profile_duplicates(
    user_id: str,
    profile: str,
    profile_name: str,
    rules: List[CandidateRule],
    llm: LLMClient,
) -> List[CandidateRule]:
    """过滤已经存在于当前 Profile 对应维度中的候选规则。"""
    existing_dims = load_profile(user_id, profile, profile_name, llm).to_dict()
    existing_by_dim = {
        dim: _split_existing_dimension_rules(value)
        for dim, value in existing_dims.items()
        if value
    }
    if not existing_by_dim:
        return rules

    kept = []
    removed = 0
    for rule in rules:
        if not rule.target_dimension or rule.target_dimension == "scene_memory":
            kept.append(rule)
            continue

        existing_rules = existing_by_dim.get(rule.target_dimension, [])
        is_duplicate = any(
            _is_duplicate_rule_text(rule.candidate_rule, existing, llm)
            for existing in existing_rules
        )
        if is_duplicate:
            removed += 1
            logger.info(
                f"候选规则已存在，跳过: profile={profile_name}, "
                f"dimension={rule.target_dimension}, rule={rule.candidate_rule[:60]}"
            )
        else:
            conflict_with = _find_conflicting_existing_rules(
                rule.candidate_rule, existing_rules, llm
            )
            rule.write_status = "conflict" if conflict_with else "new"
            rule.conflict_with = conflict_with
            kept.append(rule)

    if removed:
        logger.info(f"与现有 Profile 去重: {len(rules)} → {len(kept)}")
    return kept


def _find_conflicting_existing_rules(
    new_rule: str,
    existing_rules: List[str],
    llm: LLMClient,
) -> List[str]:
    """Return existing rules that may conflict with a new rule.

    This is deliberately narrower than a relation graph: duplicate detection is
    handled before this function, and the only remaining question is whether
    both rules can be active at the same time.  A failed/invalid LLM response
    is treated as no conflict, so it never blocks a candidate from reaching
    user confirmation.
    """
    if not new_rule or not existing_rules or llm is None:
        return []

    numbered_rules = "\n".join(
        f"{index}: {rule}" for index, rule in enumerate(existing_rules)
    )
    prompt = COMMON_PROMPT_CONSTRAINTS + f"""
你是 Profile 规则冲突检查器。重复规则已经由上游过滤，本次只判断“新规则”和已有规则是否存在冲突。
冲突定义：两条规则针对同一维度，但不能同时成立、执行一条会使另一条失效，或明确给出相反要求。
支持、细化、泛化、可并存都不算冲突。

新规则：{new_rule}
已有规则：
{numbered_rules}

只返回 JSON，不要输出解释：
{{"conflict_indices": [整数索引]}}
如果没有冲突，返回 {{"conflict_indices": []}}。
"""
    try:
        result = llm.chat_json(
            prompt,
            model=llm.get_pipeline_model("dimension_mapper"),
            temperature=0.1,
        )
        indices = result.get("conflict_indices", []) if isinstance(result, dict) else []
        conflicts = []
        for index in indices:
            if isinstance(index, int) and 0 <= index < len(existing_rules):
                conflicts.append(existing_rules[index])
        return conflicts
    except Exception as exc:
        logger.warning("规则冲突检查失败，按新规则候选处理: %s", exc)
        return []


def map_to_candidate_rules(
    profile_name: str,
    features: ExtractedFeatures,
    sessions: List[Session],
    memory_candidates: List[dict] = None,
    llm: LLMClient = None,
) -> List[CandidateRule]:
    """
    将提取到的行为特征 + Memory 候选映射为候选规则列表。

    核心流程：
      1. 展平 sessions 中所有 Segment 为稳定 ID 索引
      2. 构造 LLM prompt（Segment 索引 + 已提取特征 + Memory 候选）
      3. LLM 返回 candidate_rules（target_dimension 可为 8 个 key 之一，
         abnormal_deviations 来源带 parent_profile_id/sub_profile_condition）
      4. 后处理：将 evidence_segment_ids 解析为 EvidenceTurn

    返回 List[CandidateRule]（可能为空列表）。
    """
    if memory_candidates is None:
        memory_candidates = []
    if llm is None:
        llm = LLMClient.get_instance()

    logger.info(f"开始将 Profile [{profile_name}] 的特征映射为候选规则...")

    # ── Step 1: 构建 Segment 索引 ──
    segment_index = _build_segment_index(sessions)
    if not segment_index:
        logger.info(f"Profile [{profile_name}] 无可用 Segment，返回空规则列表")
        return []

    # ── Step 2: 构建特征摘要与 Memory 候选 ──
    features = _filter_mappable_features(features)
    has_mappable_features = any(
        [features.repeat_patterns, features.corrections, features.stable_selections]
    )
    if not has_mappable_features and not memory_candidates:
        logger.info(f"Profile [{profile_name}] 没有达到准入门槛的特征，跳过维度映射")
        return []
    features_dict = _build_features_dict(features)
    features_str = json.dumps(features_dict, ensure_ascii=False, indent=2)
    memory_candidates = _filter_memory_candidates(
        memory_candidates,
        {entry["segment_id"] for entry in segment_index},
    )
    memory_candidates_str = _build_memory_candidates_str(memory_candidates)
    segment_index_str = json.dumps(segment_index, ensure_ascii=False, indent=2)

    # ── Step 3: 构造 LLM prompt ──
    dim_desc = "\n".join(
        f"{i+1}. **{key}** ({label})"
        for i, (key, label) in enumerate(EIGHT_DIMENSIONS.items())
    )

    system_prompt = (
        COMMON_PROMPT_CONSTRAINTS
        + "你是一个用户行为分析专家。你的任务是将已提取的用户行为特征和 Memory 候选"
        "归纳为「候选规则」(candidate_rules) 列表。\n\n"
        "【八大维度定义】\n"
        f"{dim_desc}\n\n"
        "【模块边界】本模块只负责把已经通过上游准入过滤的特征和 Memory 候选映射到维度。"
        "不要重新提取特征、不要把未通过准入的特征补入结果、不要执行 Profile 写入。"
        "最终是否写入以及用户确认由外部流程处理。\n\n"
        "【已提取特征】（由上游行为特征提取器产出：repeat_patterns / corrections / "
        "stable_selections / abnormal_deviations。作为你的语义参考，但证据必须从下方的"
        "「对话 Segment 索引」中选取，不要引用这里的 evidence 字符串）\n"
        f"{features_str}\n\n"
        "【Memory 候选】（从 PROVIDE_INFO Segment 中提取的可持久化事实，"
        "每条包含 category / fact / rationale；是否写入最终由用户确认）\n"
        f"{memory_candidates_str}\n\n"
        "【对话 Segment 索引】（请用 evidence_segment_ids 字符串数组引用）\n"
        f"{segment_index_str}\n\n"
        "【输出要求】\n"
        "严格按照以下 JSON 格式返回（不要包含任何其他文字）：\n"
        "{\n"
        '  "candidate_rules": [\n'
        '    {\n'
        '      "target_dimension": "delivery_standards",\n'
        '      "candidate_rule": "根据输入证据归纳的一条可执行 Profile 规则",\n'
        '      "evidence_segment_ids": ["输入中真实存在的 Segment ID"],\n'
        '      "need_user_confirmation": true,\n'
        '      "parent_profile_id": "",\n'
        '      "sub_profile_name": "",\n'
        '      "sub_profile_condition": "",\n'
        '      "memory_field": ""\n'
        '    }\n'
        '  ]\n'
        "}\n\n"
        "【规则】\n"
        "1. candidate_rule: 一句中文自然语言，描述一条可记入 Profile 的约定。"
        "只描述确定的规则，不要写「可能」「也许」。\n"
        "2. target_dimension: 必须是八大维度的英文 key 之一。\n"
        "   - repeat_patterns / corrections / stable_selections → 映射到前 7 个维度\n"
        "   - abnormal_deviations 只是会话级统计异常信号，本阶段不要基于它生成 candidate_rule，"
        "也不要填写 parent_profile_id、sub_profile_name、sub_profile_condition；"
        "子 Profile 创建由下游孵化模块基于异常会话关键轮次单独判断。\n"
        "   - memory_candidates → target_dimension 设为 \"scene_memory\"\n"
        "3. evidence_segment_ids: 字符串数组。每条规则（包括 scene_memory）都必须引用"
        "至少一个实际存在的 Segment；scene_memory 必须引用 PROVIDE_INFO Segment。\n"
        "4. parent_profile_id / sub_profile_name / sub_profile_condition: 本阶段均留空字符串。\n"
        "5. memory_field: 仅 scene_memory 维度的规则需要填写，"
        "英文 snake_case YAML 键名，并且必须能从对应 fact 中直接提炼。"
        "从对应 memory_candidate 的 fact 中提炼键名。其他来源留空字符串。\n"
        "6. need_user_confirmation: 始终为 true。\n"
        "7. 不要为没有支撑证据的类别强行编造。candidate_rules 可以为空数组。"
    )
    user_prompt = (
        f"当前业务 Profile：{profile_name}\n"
        f"请基于上方 Segment 索引和已提取特征，归纳候选规则。"
    )

    model = llm.get_pipeline_model("dimension_mapper")
    raw = llm.chat_json(system_prompt, user_prompt, model=model, temperature=0.1)

    # ── Step 4: 后处理 — 将 evidence_segment_ids 解析为 EvidenceTurn ──
    raw_rules = raw.get("candidate_rules", [])
    if not isinstance(raw_rules, list):
        logger.warning(f"LLM 返回的 candidate_rules 不是列表: {type(raw_rules)}")
        raw_rules = []

    candidate_rules = []
    for i, rr in enumerate(raw_rules):
        if not isinstance(rr, dict):
            logger.warning(f"candidate_rules[{i}] 不是 dict, 已跳过")
            continue

        target_dim = rr.get("target_dimension", "")
        rule_text = rr.get("candidate_rule", "")
        segment_ids = rr.get("evidence_segment_ids", [])
        parent_id = rr.get("parent_profile_id", "")
        sub_name = rr.get("sub_profile_name", "")
        sub_condition = rr.get("sub_profile_condition", "")
        mem_field = rr.get("memory_field", "")

        # 当前阶段不负责生成子 Profile。忽略模型越权返回的子 Profile 字段。
        if parent_id or sub_name or sub_condition:
            logger.warning(f"candidate_rules[{i}] 包含不允许的子 Profile 字段, 已清空")
            parent_id = sub_name = sub_condition = ""

        if not isinstance(target_dim, str):
            logger.warning(f"candidate_rules[{i}] 的 target_dimension 不是字符串, 已跳过")
            continue
        target_dim = target_dim.strip()

        # 本阶段产出的每条规则都必须明确归属一个有效维度。
        if target_dim not in EIGHT_DIMENSIONS:
            logger.warning(f"candidate_rules[{i}] 的 target_dimension '{target_dim}' "
                           f"不是有效维度 key, 已跳过")
            continue

        # 校验规则文本
        if not isinstance(rule_text, str) or not rule_text.strip():
            logger.warning(f"candidate_rules[{i}] candidate_rule 为空或非字符串, 已跳过")
            continue
        rule_text = rule_text.strip()

        # 解析证据
        if not isinstance(segment_ids, list):
            segment_ids = [segment_ids] if isinstance(segment_ids, str) else []

        evidence = _resolve_evidence_segments(segment_index, segment_ids)
        if not evidence:
            logger.warning(f"candidate_rules[{i}] ('{rule_text[:40]}...') "
                           f"无有效证据轮次, 已跳过")
            continue

        if target_dim == "scene_memory":
            if not isinstance(mem_field, str) or not MEMORY_FIELD_PATTERN.fullmatch(mem_field.strip()):
                logger.warning(f"candidate_rules[{i}] scene_memory 的 memory_field 非法, 已跳过")
                continue
            mem_field = mem_field.strip()
            if not any("PROVIDE_INFO" in item.dialogue_act.split("+") for item in evidence):
                logger.warning(f"candidate_rules[{i}] scene_memory 未引用 PROVIDE_INFO 证据, 已跳过")
                continue
        else:
            # 普通维度不应携带 Memory 写回键，避免后续分发产生歧义。
            mem_field = ""

        candidate_rules.append(CandidateRule(
            profile_id=profile_name,
            target_dimension=target_dim,
            candidate_rule=rule_text,
            evidence=evidence,
            # 所有自动推断的画像规则都必须经用户确认，不能信任模型关闭该开关。
            need_user_confirmation=True,
            parent_profile_id=parent_id,
            sub_profile_name=sub_name,
            sub_profile_condition=sub_condition,
            memory_field=mem_field,
        ))

    logger.info(f"Profile [{profile_name}] 维度映射完成, "
                f"共 {len(candidate_rules)} 条候选规则")
    return candidate_rules


# ── backward-compat: 旧 map_to_dimensions 保留供内部使用（ProfileDimensions 输出）──

def map_to_dimensions(
    profile_name: str, features: ExtractedFeatures, llm: LLMClient = None
) -> tuple:
    """
    [deprecated] 将特征映射为 ProfileDimensions 扁平字符串。
    保留供 notification.py 或其他引用此函数的模块使用。
    新代码应使用 map_to_candidate_rules()。
    """
    if llm is None:
        llm = LLMClient.get_instance()

    features_dict = _build_features_dict(features)
    features_str = json.dumps(features_dict, ensure_ascii=False, indent=2)

    dim_desc = "\n".join(
        f"{i+1}. **{key}** ({label})"
        for i, (key, label) in enumerate(SEVEN_DIMENSIONS.items())
    )

    system_prompt = (
        COMMON_PROMPT_CONSTRAINTS
        + "你是一个用户行为分析专家。请将用户在当前 Profile 下的离散行为特征，"
        "结构化映射并归类到我们定义的「七大维度」中。\n"
        "请注意：只映射已知的信息，不要编造。如果某个维度没有对应的特征信息，"
        "对应字段留空字符串即可。\n\n"
        "【七大维度定义】\n"
        f"{dim_desc}\n\n"
        "请返回 JSON 格式数据，包含七个维度字段和一个 feature_dim_map 字段：\n"
        "{\n"
        '  "applicable_scenario": "该场景在何时触发、不触发条件的描述",\n'
        '  "skill_dependencies": "涉及哪些 Skill、必选或可选",\n'
        '  "goal_criteria": "业务目标、完成定义",\n'
        '  "process_orchestration": "Skill 执行顺序、并行策略",\n'
        '  "collaboration_standards": "暂停确认、汇报节奏、异常处理",\n'
        '  "knowledge_presets": "数据源偏好、自动关联信息",\n'
        '  "delivery_standards": "输出格式、体裁、篇幅、禁忌措辞",\n'
        '  "feature_dim_map": {"某条特征description": "dimension_key", ...}\n'
        "}\n"
        "feature_dim_map 的 key 是每条特征的 description，"
        "value 是该特征归属的维度 key（applicable_scenario / skill_dependencies / "
        "goal_criteria / process_orchestration / collaboration_standards / "
        "knowledge_presets / delivery_standards）。"
    )
    user_prompt = (
        f"当前业务 Profile：{profile_name}\n"
        f"提取到的行为特征：\n{features_str}"
    )

    model = llm.get_pipeline_model("dimension_mapper")
    raw = llm.chat_json(system_prompt, user_prompt, model=model, temperature=0.1)

    dimensions = ProfileDimensions(
        applicable_scenario=raw.get("applicable_scenario", ""),
        skill_dependencies=raw.get("skill_dependencies", ""),
        goal_criteria=raw.get("goal_criteria", ""),
        process_orchestration=raw.get("process_orchestration", ""),
        collaboration_standards=raw.get("collaboration_standards", ""),
        knowledge_presets=raw.get("knowledge_presets", ""),
        delivery_standards=raw.get("delivery_standards", ""),
    )
    feature_dim_map = raw.get("feature_dim_map", {})
    return dimensions, feature_dim_map


def _semantic_dedup_candidate_rules(
    rules: List[CandidateRule],
    llm: LLMClient,
) -> List[CandidateRule]:
    """按目标维度做语义去重，保留场景记忆和子 Profile 候选。"""
    special = [
        rule for rule in rules
        if not rule.target_dimension
        or rule.target_dimension == "scene_memory"
        or rule.parent_profile_id
    ]
    special_ids = {id(rule) for rule in special}
    normal = [rule for rule in rules if id(rule) not in special_ids]
    if len(normal) <= 1:
        return special + normal

    grouped = {}
    for rule in normal:
        grouped.setdefault(rule.target_dimension, []).append(rule)

    kept = []
    for dimension_rules in grouped.values():
        indices = semantic_deduplicate(
            [rule.candidate_rule for rule in dimension_rules], llm
        )
        kept.extend(dimension_rules[index] for index in indices)
    return special + kept


def _normalize_skill_key(value: str) -> str:
    value = str(value or "").strip().strip("`'\"")
    return value


def _declared_skill_keys(user_id: str, profile: str, profile_name: str, llm: LLMClient) -> set:
    """Read currently declared Skill keys from the Profile dependency field."""
    dimensions = load_profile(user_id, profile, profile_name, llm)
    text = dimensions.skill_dependencies or ""
    declared = set()
    for match in re.findall(
        r"(?:skill|技能)\s*[:：]?\s*([A-Za-z0-9][A-Za-z0-9_.:/-]*)",
        text,
        flags=re.IGNORECASE,
    ):
        declared.add(match.casefold())
    for line in text.splitlines():
        line = re.sub(r"^\s*[-*]\s*", "", line).strip()
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]*(?:\s*\([^)]*\))?", line):
            declared.add(line.split("(", 1)[0].strip().casefold())
    return declared


def build_skill_dependency_candidates(
    user_id: str,
    profile: str,
    profile_name: str,
    sessions: List[Session],
    llm: LLMClient,
) -> List[CandidateRule]:
    """Create pending candidates for Skills used but not declared by Profile."""
    declared = _declared_skill_keys(user_id, profile, profile_name, llm)
    used = {}
    for session in sessions:
        for raw_skill in session.skill_used or []:
            skill_key = _normalize_skill_key(raw_skill)
            if skill_key:
                used.setdefault(skill_key.casefold(), skill_key)

    candidates = []
    for normalized, skill_key in used.items():
        if normalized in declared:
            continue
        evidence = []
        for session in sessions:
            if not any(
                _normalize_skill_key(skill).casefold() == normalized
                for skill in session.skill_used or []
            ):
                continue
            for turn in session.turns:
                for index, segment in enumerate(turn.segments or []):
                    if not isinstance(segment, dict) or not str(segment.get("text", "")).strip():
                        continue
                    segment_id = str(
                        segment.get("segment_id")
                        or f"{session.session_id}:{turn.turn_id}:{index}"
                    )
                    evidence.append(EvidenceTurn(
                        session_id=session.session_id,
                        turn_id=turn.turn_id,
                        segment_id=segment_id,
                        dialogue_act="+".join(segment.get("acts") or []),
                        user_message=str(segment.get("text", "")),
                    ))
                    break
                if evidence and evidence[-1].session_id == session.session_id:
                    break

        candidates.append(CandidateRule(
            profile_id=profile_name,
            target_dimension="skill_dependencies",
            candidate_rule=skill_key,
            evidence=evidence,
            need_user_confirmation=True,
            skill_key=skill_key,
        ))
    return candidates


def run_dimension_mapper(
    user_id: str,
    draft_profiles: List[DraftProfile],
    profile_sessions: Dict[str, List[Session]],
    memory_candidates: Dict[str, List[dict]] = None,
    llm: LLMClient = None,
) -> List[DraftProfile]:
    """
    维度映射阶段入口：
    为每个 DraftProfile 调用 map_to_candidate_rules()，写入 dp.candidate_rules。
    保存结果至 candidate_rules_{user_id}.json。
    """
    if llm is None:
        llm = LLMClient.get_instance()
    if memory_candidates is None:
        memory_candidates = {}

    logger.info(f"========== 开始映射用户 [{user_id}] 的 Profile 维度 (v2) ==========")

    for dp in draft_profiles:
        sessions = profile_sessions.get(dp.profile, [])
        mc_list = memory_candidates.get(dp.profile, [])
        if not sessions:
            logger.warning(f"Profile [{dp.profile_name}] 无 session 数据，跳过维度映射")
            dp.candidate_rules = []
            continue
        skill_candidates = build_skill_dependency_candidates(
            user_id, dp.profile, dp.profile_name, sessions, llm
        )
        dp.candidate_rules = map_to_candidate_rules(
            dp.profile_name, dp.raw_features, sessions, mc_list, llm
        )
        dp.candidate_rules.extend(skill_candidates)
        dp.candidate_rules = _semantic_dedup_candidate_rules(dp.candidate_rules, llm)
        dp.candidate_rules = _filter_existing_profile_duplicates(
            user_id, dp.profile, dp.profile_name, dp.candidate_rules, llm
        )

    draft_profiles = split_governed_candidate_rules(user_id, draft_profiles, llm)

    # ── 保存结果 ──
    storage = llm.get_storage_config()
    data_dir = storage.get("data_dir", "./data_cache")
    os.makedirs(data_dir, exist_ok=True)

    all_rules = []
    for dp in draft_profiles:
        for rule in dp.candidate_rules:
            all_rules.append(rule.to_dict())

    file_path = os.path.join(data_dir, f"candidate_rules_{user_id}.json")
    existing_rules = []
    if os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                existing_rules = json.load(f).get("candidate_rules", [])
        except (OSError, json.JSONDecodeError) as e:
            logger.warning(f"读取既有候选规则失败，将仅保存本次结果: {e}")

    # 多个业务 Profile 顺序运行时保留其他 Profile 的候选；当前 Profile
    # 用本次结果替换，避免同一场景重复累积。
    updated_profile_ids = {dp.profile_name for dp in draft_profiles}
    merged_rules = [
        rule for rule in existing_rules
        if rule.get("profile_id") not in updated_profile_ids
    ] + all_rules
    export_data = {
        "user_id": user_id,
        "candidate_rules": merged_rules,
        "status": "awaiting_user_confirmation",
    }
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(export_data, f, ensure_ascii=False, indent=2)

    logger.info(f"用户 [{user_id}] 的维度映射完成 (v2), "
                f"共 {len(all_rules)} 条规则, 已保存至: {file_path}")
    return draft_profiles
