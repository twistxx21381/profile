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
from .prompt_common import COMMON_PROMPT_CONSTRAINTS
from models.dialogue import Session

logger = logging.getLogger("MemoryExtractor")

# ── 信息抽取 prompt ──────────────────────────────────────────

MEMORY_EXTRACT_SYSTEM_PROMPT = COMMON_PROMPT_CONSTRAINTS + (
    "你是一个用户记忆管理模块。你的任务是从用户的补充信息中提取出"
    "「值得持久化的稳定事实」。\n\n"
    "【什么值得存】\n"
    "- 工号、姓名、部门等身份信息\n"
    "- 习惯使用的项目名称、产品名称、团队名称\n"
    "- 经用户明确说明、且在同一 Profile 场景中可能复用的数据来源或工具偏好\n"
    "- 常用的协作对象或角色\n"
    "- 业务场景中默认应该携带的上下文\n\n"
    "【什么不值得存】\n"
    "- 仅本次对话相关的一次性事实（如「这周要出差」）\n"
    "- 情绪化表达\n"
    "- 确认性回应（「好的」「是的」「收到了」）\n\n"
    "【处理边界】\n"
    "- 逐个 Segment 判断，不跨 Segment 合并事实。\n"
    "- 当前任务中的临时实体、日期、数量和一次性安排不能直接作为长期记忆。\n"
    "- 不要推断输入中没有明确表达的身份、关系或偏好。\n\n"
    "请返回 JSON 格式：\n"
    "{\n"
    '  "memory_candidates": [\n'
    "    {\n"
    '      "category": "personal_info | project_info | data_source | collaboration | other",\n'
    '      "fact": "具体的事实描述",\n'
    '      "rationale": "为什么值得持久化",\n'
    '      "segment_id": "S001:T002:0"\n'
    "    }\n"
    "  ]\n"
    "}\n"
    "如果没有值得提取的信息，请返回空列表。"
)


def extract_from_provide_info_segments(
    profile_name: str,
    sessions: List[Session],
    llm: LLMClient,
) -> List[dict]:
    """从 PROVIDE_INFO Segment 中提取 Memory 候选。"""
    if not sessions:
        return []

    segments = []
    for session in sessions:
        for turn in session.turns:
            for index, segment in enumerate(turn.segments or []):
                if not isinstance(segment, dict):
                    continue
                acts = set(segment.get("acts") or [])
                text = str(segment.get("text", "") or "").strip()
                if "PROVIDE_INFO" not in acts or not text:
                    continue
                segments.append({
                    "segment_id": str(
                        segment.get("segment_id")
                        or f"{session.session_id}:{turn.turn_id}:{index}"
                    ),
                    "session_id": session.session_id,
                    "turn_id": turn.turn_id,
                    "text": text,
                })

    if not segments:
        return []

    segment_text = "\n".join(
        f"[{item['segment_id']}] Session={item['session_id']} "
        f"Turn={item['turn_id']} 用户补充: {item['text']}"
        for item in segments
    )
    user_prompt = (
        f"Profile: {profile_name}\n"
        "请逐个 Segment 判断哪些信息值得持久化到 Memory。"
        "每个候选必须返回对应的 segment_id，不得跨 Segment 编造信息：\n\n"
        + segment_text
    )

    model = llm.get_pipeline_model("feature_extractor")
    try:
        raw = llm.chat_json(
            MEMORY_EXTRACT_SYSTEM_PROMPT,
            user_prompt,
            model=model,
            temperature=0.2,
        )
        candidates = raw.get("memory_candidates", [])
        if not isinstance(candidates, list):
            return []
        valid_ids = {item["segment_id"] for item in segments}
        result = []
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            segment_id = str(candidate.get("segment_id", "") or "").strip()
            fact = str(candidate.get("fact", "") or "").strip()
            if segment_id not in valid_ids or not fact:
                continue
            result.append({
                "category": str(candidate.get("category", "other") or "other"),
                "fact": fact,
                "rationale": str(candidate.get("rationale", "") or ""),
                "segment_id": segment_id,
            })
        return result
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

    对每个 Profile 的 PROVIDE_INFO Segment 提取候选信息。

    返回: {profile: [memory_candidate, ...], ...}
    """
    if llm is None:
        llm = LLMClient.get_instance()

    logger.info(f"========== 开始 Memory 候选提取: user={user_id} ==========")

    results = {}
    for profile, sessions in profile_groups.items():
        candidates = extract_from_provide_info_segments(profile, sessions, llm)
        results[profile] = candidates
        logger.info(f"  Profile [{profile}]: 提取到 {len(candidates)} 个 Memory 候选")

    return results
