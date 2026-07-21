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
from typing import List, Dict

from .llm_client import LLMClient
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
    )


def _safe_deviation(item: dict) -> AbnormalDeviation:
    """防御性构造 AbnormalDeviation"""
    return AbnormalDeviation(
        condition=str(item.get("condition", "") or ""),
        description=str(item.get("description", "") or ""),
        evidence=str(item.get("evidence", "") or ""),
    )


# ── 各分类的 system prompt ───────────────────────────────────
REPEAT_PATTERN_PROMPT = """
你是一个用户习惯挖掘专家。请分析以下同一用户、同一 Profile 下的
「REFINE（额外细化）」类对话记录，找出用户在不同会话中反复提出的、
可执行的新增要求。

【输入范围】

- 输入记录均来自同一 user_id 和同一 profile_name。
- 只分析后续轮次中的 REFINE 记录。
- 若某条记录同时包含 INITIATE，则它属于“首轮稳定选择”候选，
  不应在本任务中分析。

【判定规则】

1. 同一项具体要求必须出现在至少 2 个不同 session_id 中，才构成重复模式。
   如果输入明确说明“这是分批局部提取”，则本批可以先输出局部候选，
   最终是否满足跨 session 重复由后续合并阶段判断。
2. 同一会话中多次表达相同要求，只计为 1 个会话证据。
3. 重复不要求原句相同，但必须满足“目标相同 + 要求方向相同”。
4. 不要仅因出现相同关键词就合并：
   - “增加责任人字段”与“责任人列放最后”不是同一重复模式；
   - 前者是字段完整性要求，后者是字段位置要求。
5. 不要把多个不同要求概括为过于宽泛、不可执行的习惯。
   例如，用户分别要求“责任人”“技术风险”“严重等级”，
   不能概括为“用户每次都会指定重点方向”。
6. 描述必须是可以写入当前 Profile 的具体规则，不得超出原始证据。
7. 没有满足条件的模式时，返回空数组。

【示例】

输入:
  [S001/T002] 用户修改要求: 每个行动项补充负责人
  [S002/T003] 用户修改要求: 行动项里要写清楚责任人
  [S003/T002] 用户修改要求: 再加一列负责人

输出:
  {
    "repeat_patterns": [
      {
        "description": "会议纪要的行动项需要明确负责人",
        "evidence": "S001「每个行动项补充负责人」；S002「行动项里要写清楚责任人」；S003「再加一列负责人」"
      }
    ]
  }

输入:
  [S001/T002] 用户修改要求: 增加责任人字段
  [S002/T003] 用户修改要求: 责任人列放最后
  [S003/T002] 用户修改要求: 增加技术风险章节

输出:
  {"repeat_patterns": []}

【输出要求】

只返回 JSON，不要解释，不要 Markdown。

格式:
{
  "repeat_patterns": [
    {
      "description": "可执行的重复偏好规则",
      "evidence": "不同会话中的原始用户表述"
    }
  ]
}
"""


CORRECTION_PROMPT = """
你是一个用户行为分析专家。请分析以下同一用户、同一 Profile 下的
「CORRECT（修正模型回答）」类对话记录，找出用户反复修正的模型行为、
输出策略或执行规则。

【输入范围】

- 输入记录均来自同一 user_id 和同一 profile_name。
- 输入中的 CORRECT 已经过前序分类筛选，代表用户修正模型回答，
  不包括日期、审批人、请假类型、项目名等当前任务字段修正。
- 不要重新把当前业务字段误判为纠正规则。

【判定规则】

1. 只分析用户对模型已生成内容、格式、风格、流程、信源或执行策略的修正。
2. 同一种修正必须出现在至少 2 个不同 session_id 中，
   才可提炼为固定规则候选。
3. 同一会话内的重复表达只计为 1 个会话证据。
4. 单次修正也应记录，但只能描述为“低置信度候选”，
   不得表述成固定规则、黑名单或长期偏好。
5. 只有用户明确反复拒绝某个信源、风格、流程或策略时，
   才能形成对应的禁用规则或替代规则。
6. 不要从一次“改用 IDC”推断用户永久偏好 IDC；
   必须有跨会话重复证据。
7. 规则只适用于当前 profile_name，不得自动推广到其他场景。
8. 没有 CORRECT 记录时，返回空数组。

【示例】

输入:
  [S001/T003] 用户纠正: 你又用了 Gartner，别用它
  [S002/T002] 用户纠正: 不要用 Gartner，内部资料优先

输出:
  {
    "corrections": [
      {
        "description": "当前场景中避免使用 Gartner 作为信息来源，优先使用内部资料",
        "evidence": "S001「你又用了 Gartner，别用它」；S002「不要用 Gartner，内部资料优先」"
      }
    ]
  }

输入:
  [S001/T002] 用户纠正: 上一版太正式了，改成日常工作沟通风格

输出:
  {
    "corrections": [
      {
        "description": "低置信度候选：当前场景可能偏好日常工作沟通风格",
        "evidence": "S001「上一版太正式了，改成日常工作沟通风格」"
      }
    ]
  }

【输出要求】

只返回 JSON，不要解释，不要 Markdown。

格式:
{
  "corrections": [
    {
      "description": "修正规则或低置信度候选",
      "evidence": "不同会话中的原始用户表述"
    }
  ]
}
"""


STABLE_SELECTION_PROMPT = """
你是一个用户偏好分析专家。请分析同一用户、同一 Profile 下的首轮请求，
找出用户在发起任务时就主动带入、且跨会话重复出现的稳定偏好。

【输入范围】

- 只分析同时包含 INITIATE 和 REFINE 的首轮记录。
- 不分析仅包含 INITIATE 的记录。
- 首轮中出现的会议内容、邮件原文、周报素材、项目数据等属于 TASK_INPUT，
  不是稳定偏好。

【判定规则】

1. 只关注用户在第一次发起任务时主动提出的格式、重点、风格、篇幅、
   字段、流程、交付方式或信源要求。
2. 同一项具体要求必须出现在至少 2 个不同 session_id 中，
   才可认定为稳定选择。
   如果输入明确说明“这是分批局部提取”，则本批可以先输出局部候选，
   最终是否满足跨 session 重复由后续合并阶段判断。
3. 同一会话中的多个要求不能互相构成重复证据。
4. 语义相似可以合并，但必须满足“目标相同 + 要求方向相同”。
5. 不要因为用户在每次任务中都提出不同要求，就概括为模糊偏好。
   例如，责任人、技术风险、严重等级分别只出现一次时，
   不构成“用户喜欢指定重点方向”的稳定偏好。
6. 描述必须是可写入当前 Profile 的具体默认规则，
   不得输出抽象且不可执行的概括。
7. 没有满足条件的模式时，返回空数组。

【示例】

输入:
  [S006/T001] (INITIATE+REFINE) 用户: 整理需求评审会纪要，行动项必须写负责人
  [S007/T001] (INITIATE+REFINE) 用户: 设计评审纪要里每项行动都要明确责任人
  [S008/T001] (INITIATE+REFINE) 用户: 代码评审会纪要，行动项补充负责人

输出:
  {
    "stable_selections": [
      {
        "description": "用户发起评审纪要任务时，默认要求行动项明确负责人",
        "evidence": "S006「行动项必须写负责人」；S007「每项行动都要明确责任人」；S008「行动项补充负责人」"
      }
    ]
  }

输入:
  [S006/T001] (INITIATE+REFINE) 用户: 需求评审会纪要，重点突出遗留问题责任人
  [S007/T001] (INITIATE+REFINE) 用户: 设计评审会纪要，补充技术风险 mitigation
  [S008/T001] (INITIATE+REFINE) 用户: 代码评审会纪要，加每个问题的严重等级标签

输出:
  {"stable_selections": []}

【输出要求】

只返回 JSON，不要解释，不要 Markdown。

格式:
{
  "stable_selections": [
    {
      "description": "可执行的稳定偏好规则",
      "evidence": "不同会话中的原始用户表述"
    }
  ]
}
"""


MERGE_PARTIAL_FEATURES_PROMPT = """
你是一个用户偏好特征合并器。输入是一组由不同批次局部提取出的候选特征。
请把语义相同、目标相同或父子包含的候选特征合并为最终特征。

【合并规则】
1. 合并同义表达，例如“语气正式一点”和“用词书面化”可合并。
2. 合并父子包含关系，例如“包含截止时间字段”可并入“包含负责人、风险等级和截止时间”。
3. 合并后 evidence 要保留所有关键证据，可去重，但不要编造不存在的证据。
4. 不要输出过于宽泛、不可执行的特征。
5. repeat_patterns / stable_selections 最终应有至少 2 个不同 session 的证据。
6. corrections 中跨 session 重复的修正规则可作为稳定规则；单次修正只能保留为“低置信度候选：...”。
7. 若没有可保留的特征，返回空数组。

【输出要求】
只返回 JSON，不要解释，不要 Markdown。
输出 key 必须与输入要求一致。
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
        raw = llm.chat_json(system_prompt, user_prompt, model=model, temperature=0.2)
        return [_safe_feature(item) for item in raw.get(output_key, [])]
    except Exception as e:
        logger.warning(f"{log_label}失败: {e}")
        return []


def _format_partial_features(features: List[FeatureItem]) -> str:
    """将局部特征压缩为合并阶段输入。"""
    rows = []
    for i, f in enumerate(features, 1):
        rows.append(
            f"{i}. description: {f.description}\n"
            f"   evidence: {f.evidence}"
        )
    return "\n".join(rows)


def _merge_partial_features(
    partial_features: List[FeatureItem],
    output_key: str,
    feature_label: str,
    llm: LLMClient,
) -> List[FeatureItem]:
    """合并多批局部特征，形成最终特征列表。"""
    if not partial_features:
        return []

    user_prompt = (
        f"请合并以下 {len(partial_features)} 条「{feature_label}」局部候选特征。\n"
        f"返回 JSON key 必须为 {output_key}。\n\n"
        f"{_format_partial_features(partial_features)}"
    )
    return _call_feature_llm(
        llm,
        MERGE_PARTIAL_FEATURES_PROMPT,
        user_prompt,
        output_key,
        f"{feature_label}跨批合并",
    )


def _extract_features_batched(
    records: List[str],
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
    session 重复、父子包含与低置信度规则。
    """
    if not records:
        return []

    chunks = _chunk_list(records, chunk_size)
    if len(chunks) == 1:
        user_prompt = prompt_header + "\n\n" + "\n".join(records)
        return _call_feature_llm(
            llm,
            system_prompt,
            user_prompt,
            output_key,
            feature_label,
        )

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
            + "\n".join(chunk)
        )
        partial_features.extend(
            _call_feature_llm(
                llm,
                system_prompt,
                user_prompt,
                output_key,
                f"{feature_label}第{idx}批提取",
            )
        )

    return _merge_partial_features(partial_features, output_key, feature_label, llm)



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

def extract_repeat_patterns(sessions: List[Session], llm: LLMClient) -> List[FeatureItem]:
    """
    从纯 REFINE 轮次提取重复模式。
    排除 INITIATE+REFINE 多标签轮次（首轮自带要求的归 stable_selections）。
    """
    refine_texts = []
    for s in sessions:
        # 只取纯 REFINE（不含 INITIATE），排除首轮就带要求的轮次
        refine_turns = [
            t for t in s.turns
            if "REFINE" in t.dialogue_acts and "INITIATE" not in t.dialogue_acts
        ]
        for t in refine_turns:
            refine_texts.append(
                f"[{s.session_id}/{t.turn_id}] 用户修改要求: {t.user_message}"
            )

    if not refine_texts:
        return []

    return _extract_features_batched(
        records=refine_texts,
        system_prompt=REPEAT_PATTERN_PROMPT,
        output_key="repeat_patterns",
        feature_label="重复模式",
        prompt_header=f"共 {len(refine_texts)} 条纯 REFINE 记录，请分析重复模式：",
        llm=llm,
        chunk_size=DEFAULT_FEATURE_CHUNK_SIZE,
    )


def extract_corrections(sessions: List[Session], llm: LLMClient) -> List[FeatureItem]:
    """从 CORRECT 轮次提取纠正规则"""
    correct_texts = []
    for s in sessions:
        correct_turns = [t for t in s.turns if "CORRECT" in t.dialogue_acts]
        for t in correct_turns:
            correct_texts.append(
                f"[{s.session_id}/{t.turn_id}] 用户纠正: {t.user_message}"
            )

    if not correct_texts:
        return []

    return _extract_features_batched(
        records=correct_texts,
        system_prompt=CORRECTION_PROMPT,
        output_key="corrections",
        feature_label="修正模式",
        prompt_header=f"共 {len(correct_texts)} 条 CORRECT 记录，请分析纠正规则：",
        llm=llm,
        chunk_size=CORRECTION_FEATURE_CHUNK_SIZE,
    )


def extract_stable_selections(sessions: List[Session], llm: LLMClient) -> List[FeatureItem]:
    """
    从 INITIATE+REFINE 组提取稳定偏好。

    用户首轮请求中自带格式/内容要求的轮次会被分类为 INITIATE+REFINE（多标签）。
    过滤条件要求同时包含 INITIATE 和 REFINE。
    纯 INITIATE 只表示发起任务，纯 REFINE 的后续轮次（如"再加一列"）不进入本类。
    """
    stable_texts = []
    for s in sessions:
        stable_turns = [
            t for t in s.turns
            if "INITIATE" in t.dialogue_acts and "REFINE" in t.dialogue_acts
        ]
        for t in stable_turns:
            stable_texts.append(
                f"[{s.session_id}/{t.turn_id}] ({'+'.join(t.dialogue_acts)}) 用户: {t.user_message}"
            )

    if not stable_texts:
        return []

    return _extract_features_batched(
        records=stable_texts,
        system_prompt=STABLE_SELECTION_PROMPT,
        output_key="stable_selections",
        feature_label="稳定选择",
        prompt_header=(
            f"共 {len(stable_texts)} 条 INITIATE+REFINE 记录"
            "（用户发起任务时自带要求），请分析稳定偏好："
        ),
        llm=llm,
        chunk_size=DEFAULT_FEATURE_CHUNK_SIZE,
    )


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


# ── 语义去重（替换字符级 Jaccard）─────────────────────────────────

def _dedup_features(features: ExtractedFeatures, llm: LLMClient = None) -> ExtractedFeatures:
    """
    跨类别去重（repeat vs stable vs corrections）。

    优先级（保留更高优先级的）：corrections > repeat > stable。
    异常偏离(abnormal)与其他三类描述的内容性质不同，不参与去重。

    使用 LLM-based 语义去重替代字符级 Jaccard。
    """
    if llm is None:
        llm = LLMClient.get_instance()

    categories = [
        ("corrections", features.corrections),
        ("repeat_patterns", features.repeat_patterns),
        ("stable_selections", features.stable_selections),
    ]

    # 收集所有非空 description
    all_items = []
    for cat_name, items in categories:
        for item in items:
            if item.description:
                all_items.append((cat_name, item))

    if len(all_items) <= 1:
        return features

    # 提取所有描述文本
    texts = [item.description for _, item in all_items]
    kept_indices = set(semantic_deduplicate(texts, llm))

    # 按优先级处理：高优先级的不被低优先级的重复移除
    kept = {"corrections": [], "repeat_patterns": [], "stable_selections": []}
    seen_indices = set()

    # 先处理 corrections（最高优先级），再 repeat_patterns，最后 stable_selections
    priority_order = ["corrections", "repeat_patterns", "stable_selections"]
    for priority_cat in priority_order:
        for idx, (cat_name, item) in enumerate(all_items):
            if idx in seen_indices:
                continue
            if cat_name != priority_cat:
                continue
            if idx in kept_indices:
                kept[cat_name].append(item)
                seen_indices.add(idx)

    # 再处理剩余的被保留但非最高优先级的
    for idx, (cat_name, item) in enumerate(all_items):
        if idx in seen_indices:
            continue
        if idx in kept_indices:
            kept[cat_name].append(item)
            seen_indices.add(idx)

    before = (
        len(features.repeat_patterns)
        + len(features.corrections)
        + len(features.stable_selections)
    )
    after = sum(len(v) for v in kept.values())
    if after < before:
        logger.info(f"语义跨类别去重: {before} → {after}（移除 {before - after} 条重复）")

    return ExtractedFeatures(
        repeat_patterns=kept["repeat_patterns"],
        corrections=kept["corrections"],
        stable_selections=kept["stable_selections"],
        abnormal_deviations=features.abnormal_deviations,
    )


# ── 入口 ──────────────────────────────────────────────────────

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
    # 语义跨类别去重（corrections > repeat > stable）
    deduped = _dedup_features(raw, llm)

    logger.info(
        f"Profile [{profile_name}] 提取结果: "
        f"重复={len(deduped.repeat_patterns)}, 纠正={len(deduped.corrections)}, "
        f"稳定={len(deduped.stable_selections)}, 异常={len(deduped.abnormal_deviations)}"
    )

    return deduped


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

    draft_profiles = []
    for profile, sessions in profile_groups.items():
        profile_name = profiles.get(profile, profile)
        features = extract_features(profile, profile_name, sessions, llm)

        # ── Change 1: 注册特征到跨 session 特征追踪器 ──
        # 每条特征只注册一次，source_sessions 从 evidence 文本中解析
        registry = FeatureRegistry(profile_name, data_dir)
        registry.load()
        import re as _re
        for source_type, items in [
            ("repeat_pattern", features.repeat_patterns),
            ("correction", features.corrections),
            ("stable_selection", features.stable_selections),
        ]:
            for item in items:
                if not item.description:
                    continue
                # 从 evidence 文本中解析 session ID
                session_ids = _re.findall(r'\bS[\w-]+\b', str(item.evidence))
                if not session_ids:
                    session_ids = ["unknown"]
                for sid in session_ids:
                    registry.register_feature(item.description, sid, source_type, llm)
        logger.info(f"特征注册表统计: {registry.stats()}")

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
                    {"description": f.description, "evidence": f.evidence}
                    for f in dp.raw_features.repeat_patterns
                ],
                "corrections": [
                    {"description": f.description, "evidence": f.evidence}
                    for f in dp.raw_features.corrections
                ],
                "stable_selections": [
                    {"description": f.description, "evidence": f.evidence}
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
