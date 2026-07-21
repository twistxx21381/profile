"""
Unified Extractor — 合并特征提取 + 候选生成为单步 LLM 调用

从已分类的对话轮次直接产出原子候选规则，跳过中间的 4 类特征分类。
证据验证阶段负责独立校验每条候选。

流程:
  已分类 turns (含 dialogue_acts)
    → Unified Extractor (1次 LLM)
    → 原子候选 (AtomicCandidate[])
    → 注册到 FeatureRegistry
    → 送入 EvidenceVerifier
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Dict, List

from .llm_client import LLMClient
from .feature_tracker import FeatureRegistry
from models.dialogue import Session
from models.profile import AtomicCandidate

logger = logging.getLogger("UnifiedExtractor")

# 每条 turn 截断长度
MAX_USER_MESSAGE_LEN = 300
# 分批大小
EXTRACT_BATCH_SIZE = 20

# ── 统一提取 prompt ────────────────────────────────────────────

UNIFIED_EXTRACT_PROMPT = """
你是一个用户偏好挖掘专家。输入是同一用户在同一业务场景下的多轮对话记录，
每条记录包含 session_id、turn_id、dialogue_acts（行为分类标签）和 user_message。

你的任务：从这些对话记录中提取可复用的、原子的候选规则。

【原子化原则】
1. 每条候选只能包含**一个**明确、独立、可执行的规则。
2. 规则描述必须确定，禁止使用"可能""也许""大概""有时候"等模糊措辞。
3. 每条规则必须能从输入对话中找到明确的支撑证据。

【重点关注】
1. 用户反复提出的修改/补充要求（REFINE 标签）。
2. 用户纠正模型输出时表达的要求（CORRECT 标签）。
3. 用户首次发起任务时自带的格式/内容偏好（INITIATE+REFINE 多标签）。
4. 用户补充的长期个人信息（PROVIDE_INFO 标签）。
5. 不要基于单次出现就生成规则——优先关注跨 session 重复的模式。
   单次出现但有明确偏好表达的也应列为候选（标注为低证据），
   后续的证据验证阶段会独立判断。

【需要忽略的】
- 仅本次任务相关的一次性事实（日期、项目名、审批人等属于 TASK_INPUT）
- 流程控制（"好的""继续""停"等 CONTROL）
- 情绪表达和无关闲聊

【输出要求】
只返回 JSON，不要 Markdown。

格式:
{
  "atomic_candidates": [
    {
      "text": "会议纪要的行动项需要明确负责人",
      "evidence_session_ids": ["S001", "S003"],
      "evidence_turns": [
        {"session_id": "S001", "turn_id": "T002", "snippet": "用户在该轮次要求补充负责人"},
        {"session_id": "S003", "turn_id": "T002", "snippet": "用户补充了负责人列"}
      ]
    }
  ]
}

- text: 原子规则文本（一句确定的中文自然语言）
- evidence_session_ids: 支撑该规则的独立 session ID 列表
- evidence_turns: 支撑该规则的关键轮次（每个 session 最多 2 条），snippet 是一句话证据摘要

如果没有可提取的候选规则，返回 {"atomic_candidates": []}。
"""


def _truncate(text: str, limit: int = MAX_USER_MESSAGE_LEN) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def _build_turn_input(sessions: List[Session]) -> List[dict]:
    """从 sessions 构建输入轮次列表"""
    turns = []
    for s in sessions:
        for t in s.turns:
            acts = t.dialogue_acts if t.dialogue_acts else ["UNKNOWN"]
            act_str = "+".join(acts)
            turns.append({
                "session_id": s.session_id,
                "turn_id": t.turn_id,
                "dialogue_acts": act_str,
                "user_message": _truncate(t.user_message or ""),
            })
    return turns


def _extract_in_batch(
    turn_inputs: List[dict],
    profile_name: str,
    llm: LLMClient,
) -> List[dict]:
    """对一批 turn inputs 调用 LLM 提取原子候选"""
    if not turn_inputs:
        return []

    turns_json = json.dumps(turn_inputs, ensure_ascii=False, indent=2)
    user_prompt = (
        f"当前业务场景: {profile_name}\n"
        f"共 {len(turn_inputs)} 条对话轮次（按 session 分组）:\n\n"
        f"{turns_json}\n\n"
        "请从以上对话中提取可复用的原子候选规则。"
    )

    model = llm.get_pipeline_model("feature_extractor")
    try:
        raw = llm.chat_json(
            UNIFIED_EXTRACT_PROMPT,
            user_prompt,
            model=model,
            temperature=0.1,
        )
        candidates = raw.get("atomic_candidates", [])
        if not isinstance(candidates, list):
            logger.warning(f"atomic_candidates 不是列表: {type(candidates)}")
            return []
        return candidates
    except Exception as e:
        logger.error(f"统一提取失败: {e}")
        return []


def extract_atomic_candidates(
    profile_name: str,
    sessions: List[Session],
    llm: LLMClient,
) -> List[AtomicCandidate]:
    """
    从已分类的会话轮次中直接提取原子候选规则。

    参数:
        profile_name: 业务场景名称
        sessions: 已分类的 Session 列表（含 dialogue_acts）
        llm: LLM 客户端

    返回: AtomicCandidate 列表
    """
    if not sessions:
        logger.info(f"Profile [{profile_name}] 无会话数据")
        return []

    turn_inputs = _build_turn_input(sessions)
    if not turn_inputs:
        logger.info(f"Profile [{profile_name}] 无可用轮次")
        return []

    logger.info(
        f"统一提取开始: profile={profile_name}, "
        f"sessions={len(sessions)}, turns={len(turn_inputs)}"
    )

    all_session_ids = {s.session_id for s in sessions}
    raw_candidates = []

    # 分批处理
    if len(turn_inputs) <= EXTRACT_BATCH_SIZE:
        raw_candidates = _extract_in_batch(turn_inputs, profile_name, llm)
    else:
        for start in range(0, len(turn_inputs), EXTRACT_BATCH_SIZE):
            batch = turn_inputs[start:start + EXTRACT_BATCH_SIZE]
            raw_candidates.extend(_extract_in_batch(batch, profile_name, llm))

    # 转换为 AtomicCandidate
    candidates = []
    for i, rc in enumerate(raw_candidates):
        if not isinstance(rc, dict):
            continue
        text = rc.get("text", "")
        if not text or not isinstance(text, str):
            continue

        evidence_session_ids = rc.get("evidence_session_ids", [])
        if not isinstance(evidence_session_ids, list):
            evidence_session_ids = []

        # 验证 session IDs
        valid_sessions = [sid for sid in evidence_session_ids if sid in all_session_ids]
        # 如果没有有效的 session ID，尝试从 evidence_turns 中提取
        if not valid_sessions:
            evidence_turns = rc.get("evidence_turns", [])
            if isinstance(evidence_turns, list):
                for et in evidence_turns:
                    sid = et.get("session_id", "")
                    if sid in all_session_ids and sid not in valid_sessions:
                        valid_sessions.append(sid)

        candidate_id = f"UC{i + 1:03d}"
        candidates.append(AtomicCandidate(
            candidate_id=candidate_id,
            text=text,
            source_type="unified",
            source_sessions=valid_sessions,
            source_feature_ids=[],
        ))

    # ── 语义去重 ──
    if len(candidates) > 1:
        from .semantic_dedup import semantic_deduplicate
        texts = [c.text for c in candidates]
        kept_idx = set(semantic_deduplicate(texts, llm))
        candidates = [c for i, c in enumerate(candidates) if i in kept_idx]
        # 重新编号
        for j, c in enumerate(candidates):
            c.candidate_id = f"UC{j + 1:03d}"

    logger.info(
        f"统一提取完成: profile={profile_name}, "
        f"candidates={len(candidates)}"
    )
    return candidates


# ── 特征注册（from candidates）───────────────────────────────────

def register_candidates_to_tracker(
    candidates: List[AtomicCandidate],
    profile_name: str,
    data_dir: str,
    llm: LLMClient,
) -> FeatureRegistry:
    """
    将原子候选注册到 FeatureRegistry。

    每条候选注册一次，source_sessions 来自 candidate.source_sessions。
    """
    registry = FeatureRegistry(profile_name, data_dir)
    registry.load()

    for candidate in candidates:
        session_ids = candidate.source_sessions if candidate.source_sessions else ["unknown"]
        for sid in session_ids:
            registry.register_feature(
                candidate.text,
                sid,
                candidate.source_type,
                llm,
            )

    logger.info(f"特征注册表统计 (from candidates): {registry.stats()}")
    return registry


def save_candidates(
    candidates: List[AtomicCandidate],
    profile_name: str,
    data_dir: str = "./data_cache",
) -> str:
    """保存原子候选到 data_cache"""
    os.makedirs(data_dir, exist_ok=True)
    safe = re.sub(r'[\\/:*?"<>|]', "_", profile_name)
    file_path = os.path.join(data_dir, f"atomic_candidates_{safe}.json")

    payload = {
        "profile": profile_name,
        "source": "unified_extractor",
        "candidates": [c.to_dict() for c in candidates],
    }
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    logger.info(f"原子候选已保存: {len(candidates)} 条 → {file_path}")
    return file_path
