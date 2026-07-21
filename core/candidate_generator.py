"""
Change 3-A — 候选生成器

将特征提取阶段产出的特征 + Memory 候选转化为原子的、可独立验证的候选规则。
此阶段只生成候选，不做置信度判断，不做证据验证。
"""

from __future__ import annotations

import json
import logging
import os
from typing import Dict, List

from .llm_client import LLMClient
from models.profile import (
    ExtractedFeatures,
    AtomicCandidate,
    TrackedFeature,
)

logger = logging.getLogger("CandidateGenerator")

CANDIDATE_GEN_BATCH_SIZE = 15

# ── 候选生成 prompt ────────────────────────────────────────────

CANDIDATE_GENERATION_PROMPT = """
你是一个规则原子化器。将输入的用户行为特征和 Memory 候选转化为
「原子候选规则」列表。每条候选必须是独立、可验证的单条规则。

【原子化原则】
1. 每条候选只能包含一个明确的规则，不能是多条规则的组合。
   例如："行动项需要添加负责人和截止时间" 应拆为两条候选：
     - "行动项需要明确负责人"
     - "行动项需要明确截止时间"
2. 规则描述必须是确定的、可执行的。
   禁止使用 "可能"、"也许"、"大概"、"有时候" 等模糊措辞。
3. 每条规则必须能从输入特征中找到明确来源。
4. 不要编造输入中不存在的规则。
5. 同一个语义规则只出现一次。

【输入说明】
输入包含以下四类特征：
- repeat_patterns: 用户反复提出的修改要求
- corrections: 用户纠正/否定的内容
- stable_selections: 用户发起时自带的格式/内容要求
- memory_candidates: 从 PROVIDE_INFO 提取的 Memory 候选

每条特征包含 description（描述）和 evidence（证据来源）。

【输出要求】
只返回 JSON，不要 Markdown。

格式:
{
  "atomic_candidates": [
    {
      "text": "会议纪要的行动项需要明确负责人",
      "source_type": "repeat_pattern",
      "source_sessions": ["S001", "S003"]
    }
  ]
}

- text: 原子规则文本（一句中文自然语言）
- source_type: 来源类型（repeat_pattern | correction | stable_selection | memory）
- source_sessions: 从 evidence 文本中提取的 session ID 列表（如 "S001"、"S002"）。
  如果 evidence 中没有明确的 session ID，可以留空数组。

如果没有可生成的候选，返回 {"atomic_candidates": []}。
"""


def _extract_session_ids(evidence_text: str) -> List[str]:
    """从 evidence 文本中提取 session ID（如 S001, S002）。"""
    import re
    ids = re.findall(r'\bS[\w-]+\b', str(evidence_text))
    return list(dict.fromkeys(ids))  # 去重保序


def _format_features(features: ExtractedFeatures) -> str:
    """将 ExtractedFeatures 序列化为候选生成器的输入文本"""
    parts = []

    if features.repeat_patterns:
        parts.append("【重复模式 repeat_patterns】")
        for i, f in enumerate(features.repeat_patterns, 1):
            parts.append(f"{i}. {f.description}")
            parts.append(f"   证据: {f.evidence}")
        parts.append("")

    if features.corrections:
        parts.append("【修正模式 corrections】")
        for i, f in enumerate(features.corrections, 1):
            parts.append(f"{i}. {f.description}")
            parts.append(f"   证据: {f.evidence}")
        parts.append("")

    if features.stable_selections:
        parts.append("【稳定选择 stable_selections】")
        for i, f in enumerate(features.stable_selections, 1):
            parts.append(f"{i}. {f.description}")
            parts.append(f"   证据: {f.evidence}")
        parts.append("")

    return "\n".join(parts)


def _format_memory_candidates(memory_candidates: List[dict]) -> str:
    """格式化 Memory 候选"""
    if not memory_candidates:
        return ""
    parts = ["【Memory 候选 memory】"]
    for i, mc in enumerate(memory_candidates, 1):
        parts.append(
            f"{i}. fact={mc.get('fact', '')}, "
            f"category={mc.get('category', '')}, "
            f"rationale={mc.get('rationale', '')}"
        )
    parts.append("")
    return "\n".join(parts)


def generate_atomic_candidates(
    profile_name: str,
    features: ExtractedFeatures,
    memory_candidates: List[dict],
    sessions: list,
    llm: LLMClient,
) -> List[AtomicCandidate]:
    """
    从已提取特征生成原子候选规则。

    参数:
        profile_name: 业务场景名称
        features: 特征提取器产出的 ExtractedFeatures
        memory_candidates: Memory 提取候选
        sessions: 当前 Profile 的所有 Session 列表
        llm: LLM 客户端

    返回: AtomicCandidate 列表
    """
    if features.is_empty() and not memory_candidates:
        logger.info(f"Profile [{profile_name}] 无可用特征和 Memory，跳过候选生成")
        return []

    # 收集所有 session IDs
    all_session_ids = {s.session_id for s in sessions}

    # 构建输入
    features_text = _format_features(features)
    memory_text = _format_memory_candidates(memory_candidates)

    if not features_text and not memory_text:
        return []

    user_prompt = (
        f"当前业务场景: {profile_name}\n"
        f"可用 session ID: {', '.join(sorted(all_session_ids))}\n\n"
        f"{features_text}\n{memory_text}"
    )

    model = llm.get_pipeline_model("feature_extractor")
    try:
        raw = llm.chat_json(
            CANDIDATE_GENERATION_PROMPT,
            user_prompt,
            model=model,
            temperature=0.1,
        )
    except Exception as e:
        logger.error(f"候选生成失败: {e}")
        return []

    raw_candidates = raw.get("atomic_candidates", [])
    if not isinstance(raw_candidates, list):
        logger.warning(f"atomic_candidates 不是列表: {type(raw_candidates)}")
        return []

    candidates = []
    for i, rc in enumerate(raw_candidates):
        if not isinstance(rc, dict):
            continue

        text = rc.get("text", "")
        if not text or not isinstance(text, str):
            continue

        source_type = rc.get("source_type", "unknown")
        source_sessions = rc.get("source_sessions", [])

        # 验证 session IDs
        valid_sessions = [sid for sid in source_sessions if sid in all_session_ids]

        candidate_id = f"C{i + 1:03d}"
        candidates.append(AtomicCandidate(
            candidate_id=candidate_id,
            text=text,
            source_type=source_type,
            source_sessions=valid_sessions,
        ))

    logger.info(
        f"Profile [{profile_name}] 候选生成完成: "
        f"{len(candidates)} 条原子候选"
    )
    return candidates


def save_atomic_candidates(
    candidates: List[AtomicCandidate],
    profile_name: str,
    data_dir: str = "./data_cache",
) -> str:
    """保存原子候选到 data_cache"""
    os.makedirs(data_dir, exist_ok=True)
    import re
    safe = re.sub(r'[\\/:*?"<>|]', "_", profile_name)
    file_path = os.path.join(data_dir, f"atomic_candidates_{safe}.json")

    payload = {
        "profile": profile_name,
        "candidates": [c.to_dict() for c in candidates],
    }
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    logger.info(f"原子候选已保存: {len(candidates)} 条 → {file_path}")
    return file_path
