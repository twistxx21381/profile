"""基于LLM的证据驱动结构化对话行为分类。

分类结果保留六类标签不变，并同时保存原文语义片段。每个片段必须是
当前用户消息中的连续原文，片段本身就是下游特征提取的证据。
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

from .llm_client import LLMClient
from .prompt_common import COMMON_PROMPT_CONSTRAINTS
from models.dialogue import Session, DialogueTurn

logger = logging.getLogger("DialogueActClassifier")

ACT_ORDER = [
    "INITIATE",
    "TASK_INPUT",
    "PROVIDE_INFO",
    "REFINE",
    "CORRECT",
    "CONTROL",
]
VALID_ACTS = set(ACT_ORDER)

CLASSIFICATION_SYSTEM_PROMPT = COMMON_PROMPT_CONSTRAINTS + """
你是一个对话行为分类器。请将当前用户请求切分为若干个最小语义行为片段，
并为每个片段分配一个或多个对话行为标签。

六类标签（只能使用以下标签）：
- INITIATE：发起新的独立任务或话题。
- TASK_INPUT：提供、补充、修改或替换当前任务所需的具体内容、数据、参数或业务事实。
- PROVIDE_INFO：提供用户本人长期有效的身份、档案或稳定个人信息。
- REFINE：补充原输出中缺少的内容，或新增输出要求、重点、结构、流程和执行约束。
- CORRECT：修改已有输出的格式、风格、结构、表达或执行方式，或明确否定已有输出。
- CONTROL：仅确认、继续、停止、取消或控制对话流程。

判定原则：
1. 关注用户本轮实际执行的行为，不要只根据关键词分类。
2. 一条请求可以包含多个片段，一个片段也可以有多个标签。
3. TASK_INPUT 是任务具体值或材料的变化；REFINE 是新增内容或要求；
   CORRECT 是对已有输出表现形式或方案的修改。
4. 上下文只用于理解当前请求，不要臆造用户没有表达的行为。
5. 片段的 text 必须是 user_message 中的连续原文，不能改写、概括或补充。
6. segments 必须按照片段在 user_message 中出现的顺序返回。
7. 只能返回 JSON，不要返回解释或 Markdown。

输出格式：
{
  "dialogue_acts": ["TASK_INPUT", "REFINE"],
  "segments": [
    {"text": "原文片段1", "acts": ["TASK_INPUT"]},
    {"text": "原文片段2", "acts": ["REFINE"]}
  ]
}
"""


def _ordered_acts(acts) -> List[str]:
    """清洗并按固定顺序返回标签；不额外应用上下文规则。"""
    if isinstance(acts, str):
        import re
        acts = re.split(r"[+,，、/\\\s]+", acts)
    elif not isinstance(acts, list) and acts is not None:
        acts = list(acts)
    if not isinstance(acts, list):
        return []
    found = {str(act).strip().upper() for act in acts}
    return [act for act in ACT_ORDER if act in found]


def _validate_segments(raw_segments, user_message: str) -> List[dict]:
    """校验LLM片段是否为当前用户消息中的原文连续片段。"""
    if not isinstance(raw_segments, list):
        return []

    result = []
    search_from = 0
    for item in raw_segments:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            continue

        # 必须保留原文；按顺序搜索，避免重复片段被错误匹配。
        start = user_message.find(text, search_from)
        if start < 0:
            continue
        acts = _ordered_acts(item.get("acts", []))
        if not acts:
            continue
        result.append({"text": text, "acts": acts})
        search_from = start + len(text)

    return result


def _fallback_result(t: DialogueTurn) -> Tuple[List[str], List[dict]]:
    """LLM失败时的兜底：首轮按assistant_context为空判断为INITIATE。"""
    acts = ["INITIATE"] if not t.assistant_context else []
    segments = [{"text": t.user_message, "acts": acts}] if acts else []
    return acts, segments


def _build_turn_input(t: DialogueTurn) -> str:
    parts = [f"turn_id: {t.turn_id}"]
    if t.previous_turns_summary:
        parts.append("previous_turns_summary:")
        for summary in t.previous_turns_summary[-2:]:
            if isinstance(summary, dict):
                parts.append(f"  - {summary.get('summary', '')}")
            else:
                parts.append(f"  - {summary}")
    parts.append(f"user_message: {t.user_message}")
    return "\n".join(parts)


def _classify_single_turn(
    session_id: str, t: DialogueTurn, llm: LLMClient, model: str
) -> Tuple[List[str], List[dict]]:
    user_prompt = (
        f"Session: {session_id}\n"
        "请分类下面这一条用户消息，并返回规定的JSON：\n\n"
        + _build_turn_input(t)
    )

    retries = max(1, int(llm.get_pipeline_setting("classifier_retries", 2)))
    fallback_acts = []
    for attempt in range(retries):
        attempt_prompt = user_prompt
        if attempt:
            attempt_prompt += (
                "\n\n上一次结果缺少有效 segments。请必须返回 segments，"
                "其中 text 必须是用户原文连续片段，且每个片段必须带 acts。"
            )
        try:
            raw = llm.chat_json(
                CLASSIFICATION_SYSTEM_PROMPT,
                attempt_prompt,
                model=model,
                temperature=0.1,
            )
            segments = _validate_segments(raw.get("segments", []), t.user_message)

            # 以片段标签为唯一事实来源，避免整体标签与片段标签不一致。
            acts = _ordered_acts(
                act for segment in segments for act in segment.get("acts", [])
            )
            if segments and acts:
                return acts, segments

            fallback_acts = _ordered_acts(raw.get("dialogue_acts", []))
        except Exception as e:
            logger.warning(
                f"LLM分类失败 (session={session_id}, turn={t.turn_id}, "
                f"attempt={attempt + 1}/{retries}): {e}"
            )

    # 如果模型多次只返回整体标签，仍使用原文构造一个完整 Segment，
    # 避免后续特征提取因缺少 Segment 而完全跳过。
    if fallback_acts:
        return fallback_acts, [{"text": t.user_message, "acts": fallback_acts}]

    return _fallback_result(t)


def classify_session_turns(session: Session, llm: LLMClient) -> Session:
    """读取已准备好的前两轮摘要，执行结构化分类。"""
    if not session.turns:
        return session

    model = llm.get_pipeline_model("classifier")
    for index, turn in enumerate(session.turns):
        previous_turn = session.turns[index - 1] if index > 0 else None
        turn.previous_user_message = previous_turn.user_message if previous_turn else ""
        turn.dialogue_acts, turn.segments = _classify_single_turn(
            session.session_id, turn, llm, model
        )

    return session


def run_classifier(
    user_id: str,
    profile_groups: Dict[str, List[Session]],
    llm: LLMClient = None,
) -> Dict[str, List[Session]]:
    if llm is None:
        llm = LLMClient.get_instance()

    logger.info(f"========== 开始对话行为分类: user={user_id} ==========")
    total_sessions = 0
    total_turns = 0
    act_counts = {act: 0 for act in ACT_ORDER}

    for sessions in profile_groups.values():
        for session in sessions:
            classify_session_turns(session, llm)
            total_sessions += 1
            total_turns += len(session.turns)
            for turn in session.turns:
                for act in turn.dialogue_acts:
                    if act in act_counts:
                        act_counts[act] += 1

    logger.info(
        f"分类完成: {total_sessions} 个会话, {total_turns} 个轮次, 分布: {act_counts}"
    )
    return profile_groups
