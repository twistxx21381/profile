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
from typing import List, Dict, Optional

from .llm_client import LLMClient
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


def _build_turn_index(sessions: List[Session]) -> List[dict]:
    """
    将所有 sessions 中的 turns 展平为带单调整数索引的列表。
    每个条目包含 LLM 引用证据时需要的全部字段。
    """
    turn_index = []
    idx = 0
    for s in sessions:
        for t in s.turns:
            acts = t.dialogue_acts if t.dialogue_acts else ["UNKNOWN"]
            msg = t.user_message or ""
            if len(msg) > MAX_USER_MESSAGE_LEN:
                msg = msg[:MAX_USER_MESSAGE_LEN] + "..."
            turn_index.append({
                "index": idx,
                "session_id": s.session_id,
                "turn_id": t.turn_id,
                "dialogue_acts": acts,
                "user_message": msg,
            })
            idx += 1
    return turn_index


def _build_features_dict(features: ExtractedFeatures) -> dict:
    """将 ExtractedFeatures 序列化为可送入 LLM 的字典"""
    return {
        "repeat_patterns": [
            {"description": f.description, "evidence": f.evidence}
            for f in features.repeat_patterns
        ],
        "corrections": [
            {"description": f.description, "evidence": f.evidence}
            for f in features.corrections
        ],
        "stable_selections": [
            {"description": f.description, "evidence": f.evidence}
            for f in features.stable_selections
        ],
        "abnormal_deviations": [
            {"condition": f.condition, "description": f.description, "evidence": f.evidence}
            for f in features.abnormal_deviations
        ],
    }


def _build_memory_candidates_str(memory_candidates: List[dict]) -> str:
    """将 memory_extractor 产出的候选序列化为 LLM 可消化的文本"""
    if not memory_candidates:
        return "（无）"
    items = []
    for i, mc in enumerate(memory_candidates):
        items.append(
            f"{i+1}. category={mc.get('category', '')}, "
            f"fact={mc.get('fact', '')}, "
            f"rationale={mc.get('rationale', '')}, "
            f"confidence={mc.get('confidence', 'medium')}"
        )
    return "\n".join(items)


def _resolve_evidence_turns(
    turn_index: List[dict],
    evidence_turn_indices: List[int],
) -> List[EvidenceTurn]:
    """
    将 LLM 返回的 evidence_turn_indices 解析为结构化 EvidenceTurn 列表。
    校验索引范围，丢弃无效索引并记录 warning。
    """
    evidence = []
    for raw_idx in evidence_turn_indices:
        if not isinstance(raw_idx, int):
            logger.warning(f"LLM 返回非整数 evidence index: {raw_idx}, 已跳过")
            continue
        if raw_idx < 0 or raw_idx >= len(turn_index):
            logger.warning(f"LLM 返回越界 evidence index: {raw_idx} (总轮次: {len(turn_index)}), 已跳过")
            continue
        entry = turn_index[raw_idx]
        acts = entry["dialogue_acts"]
        act_str = "+".join(acts) if acts else "UNKNOWN"
        evidence.append(EvidenceTurn(
            session_id=entry["session_id"],
            turn_id=entry["turn_id"],
            dialogue_act=act_str,
            user_message=entry["user_message"],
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


def _is_duplicate_rule_text(new_rule: str, existing_rule: str) -> bool:
    """判断两条规则文本是否可视为重复。"""
    new_norm = _normalize_rule_text(new_rule)
    existing_norm = _normalize_rule_text(existing_rule)
    if not new_norm or not existing_norm:
        return False
    if new_norm in existing_norm or existing_norm in new_norm:
        return True
    return _jaccard_similar(new_norm, existing_norm) >= RULE_DUPLICATE_THRESHOLD


def _merge_evidence(target: CandidateRule, source: CandidateRule) -> None:
    """合并重复候选的证据轮次，避免通知时丢掉支撑材料。"""
    seen = {
        (e.session_id, e.turn_id, e.dialogue_act, e.user_message)
        for e in target.evidence
    }
    for e in source.evidence:
        key = (e.session_id, e.turn_id, e.dialogue_act, e.user_message)
        if key not in seen:
            target.evidence.append(e)
            seen.add(key)


def _dedup_candidate_rules_in_batch(rules: List[CandidateRule]) -> List[CandidateRule]:
    """
    对同一批候选规则去重。
    只比较相同 target_dimension 的普通维度规则；子 Profile 和 scene_memory 暂不混入文本去重。
    """
    kept: List[CandidateRule] = []
    for rule in rules:
        if not rule.target_dimension or rule.target_dimension == "scene_memory":
            kept.append(rule)
            continue

        duplicate = None
        for existing in kept:
            if existing.target_dimension != rule.target_dimension:
                continue
            if existing.parent_profile_id or existing.target_dimension == "scene_memory":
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
            _is_duplicate_rule_text(rule.candidate_rule, existing)
            for existing in existing_rules
        )
        if is_duplicate:
            removed += 1
            logger.info(
                f"候选规则已存在，跳过: profile={profile_name}, "
                f"dimension={rule.target_dimension}, rule={rule.candidate_rule[:60]}"
            )
        else:
            kept.append(rule)

    if removed:
        logger.info(f"与现有 Profile 去重: {len(rules)} → {len(kept)}")
    return kept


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
      1. 展平 sessions 中所有 turns 为带整数索引的轮次表
      2. 构造 LLM prompt（轮次索引 + 已提取特征 + Memory 候选）
      3. LLM 返回 candidate_rules（target_dimension 可为 8 个 key 之一，
         abnormal_deviations 来源带 parent_profile_id/sub_profile_condition）
      4. 后处理：将 evidence_turn_indices 解析为 EvidenceTurn

    返回 List[CandidateRule]（可能为空列表）。
    """
    if memory_candidates is None:
        memory_candidates = []
    if llm is None:
        llm = LLMClient.get_instance()

    logger.info(f"开始将 Profile [{profile_name}] 的特征映射为候选规则...")

    # ── Step 1: 构建轮次索引 ──
    turn_index = _build_turn_index(sessions)
    if not turn_index:
        logger.info(f"Profile [{profile_name}] 无可用轮次，返回空规则列表")
        return []

    # ── Step 2: 构建特征摘要与 Memory 候选 ──
    features_dict = _build_features_dict(features)
    features_str = json.dumps(features_dict, ensure_ascii=False, indent=2)
    memory_candidates_str = _build_memory_candidates_str(memory_candidates)
    turn_index_str = json.dumps(turn_index, ensure_ascii=False, indent=2)

    # ── Step 3: 构造 LLM prompt ──
    dim_desc = "\n".join(
        f"{i+1}. **{key}** ({label})"
        for i, (key, label) in enumerate(EIGHT_DIMENSIONS.items())
    )

    system_prompt = (
        "你是一个用户行为分析专家。你的任务是将已提取的用户行为特征和 Memory 候选"
        "归纳为「候选规则」(candidate_rules) 列表。\n\n"
        "【八大维度定义】\n"
        f"{dim_desc}\n\n"
        "【已提取特征】（由上游行为特征提取器产出：repeat_patterns / corrections / "
        "stable_selections / abnormal_deviations。作为你的语义参考，但证据轮次必须从下方的"
        "「对话轮次索引」中选取，不要引用这里的 evidence 字符串）\n"
        f"{features_str}\n\n"
        "【Memory 候选】（从 PROVIDE_INFO 轮次中提取的可持久化事实，"
        "每条包含 category / fact / rationale / confidence。"
        "仅 confidence 为 high 或 medium 的候选值得纳入场景记忆）\n"
        f"{memory_candidates_str}\n\n"
        "【对话轮次索引】（按索引编号排列，请用 evidence_turn_indices 整数数组引用）\n"
        f"{turn_index_str}\n\n"
        "【输出要求】\n"
        "严格按照以下 JSON 格式返回（不要包含任何其他文字）：\n"
        "{\n"
        '  "candidate_rules": [\n'
        '    {\n'
        '      "target_dimension": "delivery_standards",\n'
        '      "candidate_rule": "周报默认包含在途项目进度和下周计划",\n'
        '      "evidence_turn_indices": [1, 4, 7],\n'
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
        "3. evidence_turn_indices: 整数数组。每条规则（包括 scene_memory）都必须引用"
        "至少一个支撑它的对话轮次；scene_memory 必须引用 PROVIDE_INFO 轮次。\n"
        "4. parent_profile_id / sub_profile_name / sub_profile_condition: 本阶段均留空字符串。\n"
        "5. memory_field: 仅 scene_memory 维度的规则需要填写，"
        "英文 snake_case YAML 键名（如 employee_id、default_project）。"
        "从对应 memory_candidate 的 fact 中提炼键名。其他来源留空字符串。\n"
        "6. need_user_confirmation: 始终为 true。\n"
        "7. 不要为没有支撑证据的类别强行编造。candidate_rules 可以为空数组。"
    )
    user_prompt = (
        f"当前业务 Profile：{profile_name}\n"
        f"请基于上方轮次索引和已提取特征，归纳候选规则。"
    )

    model = llm.get_pipeline_model("dimension_mapper")
    raw = llm.chat_json(system_prompt, user_prompt, model=model, temperature=0.1)

    # ── Step 4: 后处理 — 将 evidence_turn_indices 解析为 EvidenceTurn ──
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
        indices = rr.get("evidence_turn_indices", [])
        need_confirm = rr.get("need_user_confirmation", True)
        parent_id = rr.get("parent_profile_id", "")
        sub_name = rr.get("sub_profile_name", "")
        sub_condition = rr.get("sub_profile_condition", "")
        mem_field = rr.get("memory_field", "")

        # 子 Profile 创建：target_dimension 无意义，强制清空
        if parent_id:
            target_dim = ""

        # 校验维度 key（scene_memory 也在 EIGHT_DIMENSIONS 中；空字符串跳过校验）
        if target_dim and target_dim not in EIGHT_DIMENSIONS:
            logger.warning(f"candidate_rules[{i}] 的 target_dimension '{target_dim}' "
                           f"不是有效维度 key, 已跳过")
            continue

        # 校验规则文本
        if not rule_text or not isinstance(rule_text, str):
            logger.warning(f"candidate_rules[{i}] candidate_rule 为空或非字符串, 已跳过")
            continue

        # 解析证据
        if not isinstance(indices, list):
            indices = [indices] if isinstance(indices, int) else []

        evidence = _resolve_evidence_turns(turn_index, indices)
        if not evidence:
            logger.warning(f"candidate_rules[{i}] ('{rule_text[:40]}...') "
                           f"无有效证据轮次, 已跳过")
            continue

        candidate_rules.append(CandidateRule(
            profile_id=profile_name,
            target_dimension=target_dim,
            candidate_rule=rule_text,
            evidence=evidence,
            need_user_confirmation=bool(need_confirm),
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
        "你是一个用户行为分析专家。请将用户在特定业务场景下的离散行为特征，"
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
        dp.candidate_rules = map_to_candidate_rules(
            dp.profile_name, dp.raw_features, sessions, mc_list, llm
        )
        dp.candidate_rules = _dedup_candidate_rules_in_batch(dp.candidate_rules)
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
