"""对已完成的对话轮次生成并复用简短摘要。"""

from __future__ import annotations

import logging

from .llm_client import LLMClient
from .prompt_common import COMMON_PROMPT_CONSTRAINTS
from models.dialogue import Session

logger = logging.getLogger("ContextSummary")

SUMMARY_SYSTEM_PROMPT = COMMON_PROMPT_CONSTRAINTS + """
你负责生成对话轮次摘要，供后续对话行为分类使用。

要求：
1. 只保留理解后续用户请求所需的任务、内容、要求和已确定事实；
2. 不要加入推测、评价或模型没有表达的内容；
3. 不要绑定具体业务领域字段；
4. 摘要使用简洁中文，一轮只返回一个 summary 字符串；
5. 区分用户明确表达的内容与助手的推测；助手的建议、未确认方案不当作用户要求；
6. 当前任务中的临时实体、数字、时间和一次性安排不要概括为长期偏好；
7. 只返回 JSON，不要返回解释或 Markdown。

输出格式：
{"summary": "……"}
"""


def generate_turn_summary(
    user_message: str,
    assistant_message: str,
    llm: LLMClient,
    model: str,
) -> str:
    """为一轮已经完成的 user-assistant 对话生成摘要。"""
    if not user_message and not assistant_message:
        return ""

    prompt = (
        "请摘要下面这一轮已经完成的对话。\n\n"
        f"user: {user_message}\n"
        f"assistant: {assistant_message}"
    )
    try:
        raw = llm.chat_json(SUMMARY_SYSTEM_PROMPT, prompt, model=model, temperature=0.1)
        summary = raw.get("summary", "") if isinstance(raw, dict) else ""
        if isinstance(summary, str) and summary.strip():
            return summary.strip()
    except Exception as exc:
        logger.warning("对话摘要生成失败: %s", exc)
    return ""


def prepare_session_summaries(
    session: Session,
    llm: LLMClient,
    model: str,
) -> Session:
    """在分类前生成摘要，并填充每个turn的前两轮摘要输入。

    当前数据约定：turn[i].assistant_context 是 turn[i-1] 的助手回复。
    因此只能为存在下一轮助手回复的已完成轮次生成摘要。
    """
    for index in range(1, len(session.turns)):
        current_turn = session.turns[index]
        previous_turn = session.turns[index - 1]
        if not previous_turn.summary and current_turn.assistant_context:
            previous_turn.summary = generate_turn_summary(
                previous_turn.user_message,
                current_turn.assistant_context,
                llm,
                model,
            )

    for index, turn in enumerate(session.turns):
        turn.previous_turns_summary = [
            {
                "turn_id": old_turn.turn_id,
                "summary": old_turn.summary,
            }
            for old_turn in session.turns[max(0, index - 2):index]
            if old_turn.summary
        ]
    return session
