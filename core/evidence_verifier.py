"""
Change 3-B — 证据验证器

对每条候选规则，逐条对话轮次判断支持/反对/无关。
只有满足条件的候选才能进入画像：
  - 至少 2 个独立 session 支持
  - 不存在高强度反证
  - 反证强度总和 < 支持强度总和
"""

from __future__ import annotations

import json
import logging
import os
from typing import Dict, List, Optional

from .llm_client import LLMClient
from models.dialogue import Session
from models.profile import (
    AtomicCandidate,
    VerificationResult,
    CandidateVerificationSummary,
)

logger = logging.getLogger("EvidenceVerifier")

# 验证批处理大小：同一候选规则 + N 条相关轮次
VERIFY_BATCH_SIZE = 10

# 过滤阈值
MIN_SUPPORTING_SESSIONS = 3       # 至少 3 个独立 session 支持
MAX_CONTRADICT_STRENGTH = 0.7     # 单条反证强度上限
MAX_CONTRADICT_RATIO = 0.5        # 总反证强度 / 总支持强度 < 0.5

# ── 证据验证 prompt ────────────────────────────────────────────

EVIDENCE_VERIFY_PROMPT = """
你是一个证据验证器。给定一条候选规则和若干对话轮次，
逐条判断每个对话轮次是支持、反对还是与该规则无关。

【判定规则】
1. support：该轮次中用户明确表达或暗示了与候选规则一致的要求/偏好。
   不必逐字匹配，语义一致即可。
2. contradict：该轮次中用户明确表达了与候选规则相反的要求/偏好。
   例如候选规则要求 "行动项需要负责人"，但用户在该轮次中说 "不用写负责人"。
3. irrelevant：该轮次与该候选规则无关，既不支持也不反对。

4. 只有非常明确的反证才标 contradict。轻微的不一致标 irrelevant。
5. 不要因为用户在某轮次中没提到该要求就标 contradict。
6. strength 取值范围 0.0-1.0，表示证据强度：
   - 0.9-1.0: 用户非常明确地表达
   - 0.7-0.89: 用户较为明确地表达
   - 0.5-0.69: 用户间接表达
   - 0.3-0.49: 弱暗示
   - 0.0-0.29: 极弱关联

【输出要求】
只返回 JSON，不要 Markdown。

格式:
{
  "verifications": [
    {
      "turn_index": 0,
      "relation": "support",
      "strength": 0.85,
      "rationale": "用户在该轮次中明确要求补充负责人字段"
    }
  ]
}
"""


def _truncate_message(msg: str, limit: int = 300) -> str:
    if len(msg) <= limit:
        return msg
    return msg[:limit] + "..."


def _build_turn_snippets(
    sessions: List[Session],
    target_session_ids: Optional[List[str]] = None,
) -> List[dict]:
    """
    构建所有/指定 session 中的轮次摘要，用于证据验证。

    返回: [{"turn_index": i, "session_id": "S001", "turn_id": "T001",
            "user_message": "...", "dialogue_acts": [...]}, ...]
    """
    snippets = []
    idx = 0
    target = set(target_session_ids) if target_session_ids else None

    for s in sessions:
        if target and s.session_id not in target:
            continue
        for t in s.turns:
            snippets.append({
                "turn_index": idx,
                "session_id": s.session_id,
                "turn_id": t.turn_id,
                "user_message": _truncate_message(t.user_message or ""),
                "dialogue_acts": t.dialogue_acts or [],
            })
            idx += 1
    return snippets


def verify_single_candidate(
    candidate: AtomicCandidate,
    turn_snippets: List[dict],
    llm: LLMClient,
) -> CandidateVerificationSummary:
    """
    对单个候选规则在所有相关轮次上做证据验证。

    参数:
        candidate: 原子候选规则
        turn_snippets: 轮次摘要列表
        llm: LLM 客户端

    返回: CandidateVerificationSummary
    """
    if not turn_snippets:
        return CandidateVerificationSummary(
            candidate=candidate,
            passes_filter=False,
        )

    results: List[VerificationResult] = []

    # 分批验证
    for start in range(0, len(turn_snippets), VERIFY_BATCH_SIZE):
        batch = turn_snippets[start:start + VERIFY_BATCH_SIZE]

        # 构造 batch input
        batch_lines = []
        for item in batch:
            acts = "+".join(item["dialogue_acts"]) if item["dialogue_acts"] else "NONE"
            batch_lines.append(
                f"[{item['turn_index']}] session={item['session_id']}, "
                f"turn={item['turn_id']}, acts={acts}\n"
                f"     message: {item['user_message']}"
            )

        user_prompt = (
            f"候选规则: {candidate.text}\n\n"
            "对话轮次:\n" + "\n\n".join(batch_lines)
        )

        model = llm.get_pipeline_model("classifier")
        try:
            raw = llm.chat_json(
                EVIDENCE_VERIFY_PROMPT,
                user_prompt,
                model=model,
                temperature=0.1,
            )
        except Exception as e:
            logger.warning(f"证据验证失败 (candidate={candidate.candidate_id}): {e}")
            continue

        verifications = raw.get("verifications", [])
        if not isinstance(verifications, list):
            continue

        for v in verifications:
            if not isinstance(v, dict):
                continue
            turn_idx = v.get("turn_index", -1)
            if not isinstance(turn_idx, int) or turn_idx < 0:
                continue

            # 找到对应的 snippet
            matched = next((item for item in batch if item["turn_index"] == turn_idx), None)
            if not matched:
                continue

            relation = str(v.get("relation", "irrelevant"))
            if relation not in ("support", "contradict", "irrelevant"):
                relation = "irrelevant"

            strength = float(v.get("strength", 0.0))
            strength = max(0.0, min(1.0, strength))

            results.append(VerificationResult(
                candidate_id=candidate.candidate_id,
                session_id=matched["session_id"],
                turn_id=matched["turn_id"],
                relation=relation,
                strength=strength,
                rationale=str(v.get("rationale", "")),
            ))

    # ── 汇总 ──
    supporting_sessions = list(set(
        r.session_id for r in results if r.relation == "support"
    ))
    contradicting_sessions = list(set(
        r.session_id for r in results if r.relation == "contradict"
    ))

    supporting_results = [r for r in results if r.relation == "support"]
    contradicting_results = [r for r in results if r.relation == "contradict"]

    total_support_strength = sum(r.strength for r in supporting_results)
    total_contradict_strength = sum(r.strength for r in contradicting_results)
    max_contradict = max(
        (r.strength for r in contradicting_results),
        default=0.0,
    )

    # ── 过滤判断 ──
    has_enough_support = len(supporting_sessions) >= MIN_SUPPORTING_SESSIONS
    has_strong_contradict = max_contradict >= MAX_CONTRADICT_STRENGTH
    contradict_outweighs = (
        total_support_strength > 0
        and (total_contradict_strength / total_support_strength) >= MAX_CONTRADICT_RATIO
    )

    passes_filter = has_enough_support and not has_strong_contradict and not contradict_outweighs

    summary = CandidateVerificationSummary(
        candidate=candidate,
        verification_results=results,
        supporting_sessions=supporting_sessions,
        contradicting_sessions=contradicting_sessions,
        supporting_count=len(supporting_results),
        contradicting_count=len(contradicting_results),
        max_contradict_strength=max_contradict,
        total_support_strength=total_support_strength,
        total_contradict_strength=total_contradict_strength,
        passes_filter=passes_filter,
    )

    logger.info(
        f"验证 [{candidate.candidate_id}] \"{candidate.text[:40]}...\": "
        f"support_sessions={len(supporting_sessions)}, "
        f"contradict={len(contradicting_sessions)}, "
        f"passes={passes_filter}"
    )

    return summary


def verify_candidates(
    candidates: List[AtomicCandidate],
    sessions: List[Session],
    llm: LLMClient,
) -> List[CandidateVerificationSummary]:
    """
    对所有候选规则执行证据验证。

    参数:
        candidates: 原子候选规则列表
        sessions: 当前 Profile 的所有 Session
        llm: LLM 客户端

    返回: CandidateVerificationSummary 列表（含 passes_filter 标记）
    """
    if not candidates:
        logger.info("无候选规则，跳过证据验证")
        return []

    # 构建全局轮次摘要（所有 session）
    turn_snippets = _build_turn_snippets(sessions)

    if not turn_snippets:
        logger.warning("无可用轮次，跳过证据验证")
        return [
            CandidateVerificationSummary(candidate=c, passes_filter=False)
            for c in candidates
        ]

    logger.info(
        f"开始证据验证: {len(candidates)} 条候选 × {len(turn_snippets)} 条轮次"
    )

    summaries = []
    for candidate in candidates:
        summary = verify_single_candidate(candidate, turn_snippets, llm)
        summaries.append(summary)

    passed = sum(1 for s in summaries if s.passes_filter)
    logger.info(
        f"证据验证完成: {passed}/{len(summaries)} 条候选通过过滤"
    )

    return summaries


def save_verification_results(
    summaries: List[CandidateVerificationSummary],
    profile_name: str,
    data_dir: str = "./data_cache",
) -> str:
    """保存证据验证结果到 data_cache"""
    os.makedirs(data_dir, exist_ok=True)
    import re
    safe = re.sub(r'[\\/:*?"<>|]', "_", profile_name)
    file_path = os.path.join(data_dir, f"verification_results_{safe}.json")

    results_data = []
    for summary in summaries:
        results_data.append({
            "candidate_id": summary.candidate.candidate_id,
            "candidate_text": summary.candidate.text,
            "passes_filter": summary.passes_filter,
            "supporting_sessions": summary.supporting_sessions,
            "contradicting_sessions": summary.contradicting_sessions,
            "supporting_count": summary.supporting_count,
            "contradicting_count": summary.contradicting_count,
            "max_contradict_strength": summary.max_contradict_strength,
            "total_support_strength": summary.total_support_strength,
            "total_contradict_strength": summary.total_contradict_strength,
            "verification_results": [
                {
                    "session_id": vr.session_id,
                    "turn_id": vr.turn_id,
                    "relation": vr.relation,
                    "strength": vr.strength,
                    "rationale": vr.rationale,
                }
                for vr in summary.verification_results
                if vr.relation != "irrelevant"
            ],
        })

    payload = {
        "profile": profile_name,
        "passed_count": sum(1 for s in summaries if s.passes_filter),
        "total_count": len(summaries),
        "results": results_data,
    }
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    logger.info(f"验证结果已保存: {file_path}")
    return file_path
