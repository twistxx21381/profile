"""
需求4 —— Memory 候选信息提取器

用户补充信息（PROVIDE_INFO）轮次不用于特征提取，而是作为 Memory 更新的候选源。
本模块从 PROVIDE_INFO 轮次中提取结构化信息，判断哪些值得持久化到 Profile Memory。

判定标准：
  - 该信息是否会在下一次执行同一场景时被复用？
  - 代表「自动带上」「无需每次重复填写」的事实

提取结果会被传递到 Profile 最终写入阶段，与 dimension_mapper 的产出一起
决策是否写入 Profile Memory。
"""

from __future__ import annotations

import json
import logging
from typing import Dict, List, Optional

from .llm_client import LLMClient
from models.dialogue import Session, DialogueTurn

logger = logging.getLogger("MemoryExtractor")

# ── 信息抽取 prompt ──────────────────────────────────────────

MEMORY_EXTRACT_SYSTEM_PROMPT = (
    "你是一个用户记忆管理专家。你的任务是从用户的补充信息中提取出"
    "「值得持久化的稳定事实」。\n\n"
    "【什么值得存】\n"
    "- 工号、姓名、部门等身份信息\n"
    "- 习惯使用的项目名称、产品名称、团队名称\n"
    "- 常见数据源偏好（如「R 语言数据通常从 ERP 拉取」）\n"
    "- 常用的协作对象或角色\n"
    "- 业务场景中默认应该携带的上下文\n\n"
    "【什么不值得存】\n"
    "- 仅本次对话相关的一次性事实（如「这周要出差」）\n"
    "- 情绪化表达\n"
    "- 确认性回应（「好的」「是的」「收到了」）\n\n"
    "请返回 JSON 格式：\n"
    "{\n"
    '  "memory_candidates": [\n'
    "    {\n"
    '      "category": "personal_info | project_info | data_source | collaboration | other",\n'
    '      "fact": "具体的事实描述",\n'
    '      "rationale": "为什么值得持久化",\n'
    '      "confidence": "high | medium | low"\n'
    "    }\n"
    "  ]\n"
    "}\n"
    "如果没有值得提取的信息，请返回空列表。"
)


def extract_from_provide_info_turns(
    profile_name: str,
    turns: List[DialogueTurn],
    llm: LLMClient,
) -> List[dict]:
    """
    从 PROVIDE_INFO 轮次中提取 Memory 候选信息。
    返回 [{"category", "fact", "rationale", "confidence"}, ...]
    """
    if not turns:
        return []

    # 提取 PROVIDE_INFO 轮次
    info_turns = [t for t in turns if "PROVIDE_INFO" in t.dialogue_acts]
    if not info_turns:
        return []

    # 构造 LLM 输入
    turns_text = []
    for t in info_turns:
        turns_text.append(
            f"[{t.turn_id}] 用户补充: {t.user_message}"
        )

    user_prompt = (
        f"Profile: {profile_name}\n"
        f"用户在以下轮次中补充了信息，请判断哪些值得持久化到 Memory：\n\n"
        + "\n".join(turns_text)
    )

    model = llm.get_pipeline_model("feature_extractor")
    try:
        raw = llm.chat_json(
            MEMORY_EXTRACT_SYSTEM_PROMPT,
            user_prompt,
            model=model,
            temperature=0.2,
        )
        return raw.get("memory_candidates", [])
    except Exception as e:
        logger.warning(f"Memory 提取失败 (profile={profile_name}): {e}")
        return []


def run_memory_extraction(
    user_id: str,
    profile_groups: Dict[str, List[Session]],
    llm: LLMClient = None,
) -> Dict[str, List[dict]]:
    """
    Memory 提取阶段入口。

    对每个 Profile 的 PROVIDE_INFO 轮次提取候选信息。

    返回: {profile: [memory_candidate, ...], ...}
    """
    if llm is None:
        llm = LLMClient.get_instance()

    logger.info(f"========== 开始 Memory 候选提取: user={user_id} ==========")

    results = {}
    for profile, sessions in profile_groups.items():
        all_turns = []
        for s in sessions:
            all_turns.extend(s.turns)

        candidates = extract_from_provide_info_turns(profile, all_turns, llm)
        results[profile] = candidates
        logger.info(f"  Profile [{profile}]: 提取到 {len(candidates)} 个 Memory 候选")

    return results
