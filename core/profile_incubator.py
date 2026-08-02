import json
import logging
import os
import re
from collections import defaultdict
from datetime import datetime
from typing import Dict, List

from .llm_client import LLMClient
from .prompt_common import COMMON_PROMPT_CONSTRAINTS
from models.dialogue import Session
from models.profile import CandidateRule, DraftProfile, EvidenceTurn

logger = logging.getLogger("ProfileIncubator")

MIN_EVIDENCE_SESSIONS = 3
DEFAULT_BATCH_SIZE = 8
MAX_KEY_TURNS_PER_SESSION = 5
MAX_USER_MESSAGE_LEN = 300

DELIVERABLE_KEYWORDS = (
    "邮件", "周报", "日报", "月报", "申请", "方案", "PPT", "表格", "汇报",
    "通知", "总结", "同步", "跟进", "纪要", "报告", "文档", "清单", "计划",
)

SUB_PROFILE_INFERENCE_PROMPT = COMMON_PROMPT_CONSTRAINTS + """
你是一个 Profile 子场景归因模块。系统已经识别出若干会话相对父 Profile 存在异常偏离，
但尚不知道偏离成了什么新业务场景。请根据每个异常会话中截取的关键用户轮次，
判断是否存在稳定、可复用的子 Profile 场景。

【判定要求】
1. 只有至少 3 个不同会话共同支撑同一个新场景时，才允许建议创建子 Profile。
2. 不要因为单个会话特殊、或只是普通细化要求，就创建子 Profile。
3. 子 Profile 必须是父 Profile 下的业务子场景，不是普通规则或格式偏好。
4. 不要编造证据，只能使用输入中出现的 session_id。
5. 只能根据输入会话的关键轮次判断，不要根据领域常识补充场景名称、触发条件或规则。
6. 输出必须是 JSON，不要 Markdown，不要解释。

【输出格式】
{
  "sub_profile_candidates": [
    {
      "should_create": true,
      "sub_profile_name": "输入证据支持的具体子场景",
      "trigger_condition": "输入证据明确支持的触发条件",
      "applicable_scenario": "输入证据明确支持的适用场景",
      "evidence_sessions": ["输入中真实存在的 Session ID"]
    }
  ]
}

如果没有稳定子场景，返回：
{"sub_profile_candidates": []}
"""


def _extract_abnormal_session_ids(draft: DraftProfile) -> List[str]:
    session_ids = []
    seen = set()
    for deviation in draft.raw_features.abnormal_deviations:
        text = f"{deviation.description} {deviation.evidence}"
        matches = re.findall(r"会话\s+([^\s:：，,；;]+)\s+异常", text)
        matches.extend(re.findall(r"\bS[\w-]+\b", text))
        for match in matches:
            if match not in seen:
                session_ids.append(match)
                seen.add(match)
    return session_ids


def _truncate(text: str, limit: int = MAX_USER_MESSAGE_LEN) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def _is_key_turn(turn, index: int, total: int) -> bool:
    acts = set(turn.dialogue_acts or [])
    message = turn.user_message or ""
    if index > 0 and "INITIATE" in acts:
        return True
    if index >= max(0, total - 2):
        return True
    if any(keyword in message for keyword in DELIVERABLE_KEYWORDS):
        return True
    if "CORRECT" in acts and any(word in message for word in ("不是", "改成", "不要", "换成")):
        return True
    return False


def _key_turn_snippet(session: Session) -> dict:
    key_turns = []
    for index, turn in enumerate(session.turns):
        if _is_key_turn(turn, index, len(session.turns)):
            key_turns.append({
                "turn_id": turn.turn_id,
                "dialogue_acts": turn.dialogue_acts or [],
                "user_message": _truncate(turn.user_message or ""),
            })

    if not key_turns and session.turns:
        first = session.turns[0]
        last = session.turns[-1]
        fallback_turns = [first] if first is last else [first, last]
        key_turns = [
            {
                "turn_id": turn.turn_id,
                "dialogue_acts": turn.dialogue_acts or [],
                "user_message": _truncate(turn.user_message or ""),
            }
            for turn in fallback_turns
        ]

    return {
        "session_id": session.session_id,
        "key_turns": key_turns[:MAX_KEY_TURNS_PER_SESSION],
    }


def _collect_abnormal_snippets(
    draft: DraftProfile,
    sessions: List[Session],
) -> List[dict]:
    abnormal_ids = set(_extract_abnormal_session_ids(draft))
    if len(abnormal_ids) < MIN_EVIDENCE_SESSIONS:
        return []

    snippets = []
    for session in sessions:
        if session.session_id in abnormal_ids:
            snippets.append(_key_turn_snippet(session))
    return snippets


def _batch_items(items: List[dict], batch_size: int) -> List[List[dict]]:
    return [items[start:start + batch_size] for start in range(0, len(items), batch_size)]


def _normalize_session_ids(raw_ids, valid_session_ids: set) -> List[str]:
    if not isinstance(raw_ids, list):
        return []
    seen = set()
    normalized = []
    for raw_id in raw_ids:
        session_id = str(raw_id).strip()
        if session_id in valid_session_ids and session_id not in seen:
            normalized.append(session_id)
            seen.add(session_id)
    return normalized


def _infer_batch_candidates(
    parent_profile: str,
    parent_profile_name: str,
    snippets: List[dict],
    llm: LLMClient,
) -> List[dict]:
    if len(snippets) < MIN_EVIDENCE_SESSIONS:
        return []

    valid_session_ids = {item["session_id"] for item in snippets}
    user_prompt = (
        f"父 Profile ID：{parent_profile}\n"
        f"父 Profile 名称：{parent_profile_name}\n\n"
        "以下是异常偏离会话的关键轮次截取：\n"
        f"{json.dumps(snippets, ensure_ascii=False, indent=2)}"
    )
    model = llm.get_pipeline_model("dimension_mapper")
    try:
        raw = llm.chat_json(
            SUB_PROFILE_INFERENCE_PROMPT,
            user_prompt,
            model=model,
            temperature=0.1,
        )
    except Exception as error:
        logger.warning(f"子 Profile 归因失败: profile={parent_profile}, error={error}")
        return []

    raw_candidates = raw.get("sub_profile_candidates", [])
    if not isinstance(raw_candidates, list):
        return []

    candidates = []
    for item in raw_candidates:
        if not isinstance(item, dict) or not item.get("should_create", False):
            continue
        evidence_sessions = _normalize_session_ids(
            item.get("evidence_sessions", []),
            valid_session_ids,
        )
        if len(evidence_sessions) < MIN_EVIDENCE_SESSIONS:
            continue
        sub_profile_name = str(item.get("sub_profile_name", "")).strip()
        trigger_condition = str(item.get("trigger_condition", "")).strip()
        applicable_scenario = str(item.get("applicable_scenario", "")).strip()
        if not sub_profile_name or not trigger_condition:
            continue
        candidates.append({
            "sub_profile_name": sub_profile_name,
            "trigger_condition": trigger_condition,
            "applicable_scenario": applicable_scenario or trigger_condition,
            "evidence_sessions": evidence_sessions,
        })
    return candidates


def _candidate_key(candidate: dict) -> str:
    name = re.sub(r"[\s_，。、“”‘’；：？！,.!?;:\-—~～（）()【】\[\]{}<>《》]", "", candidate["sub_profile_name"])
    condition = re.sub(r"[\s_，。、“”‘’；：？！,.!?;:\-—~～（）()【】\[\]{}<>《》]", "", candidate["trigger_condition"])
    return name or condition[:20]


def _merge_candidates(candidates: List[dict]) -> List[dict]:
    merged = {}
    for candidate in candidates:
        key = _candidate_key(candidate)
        if key not in merged:
            merged[key] = dict(candidate)
            continue
        existing = merged[key]
        evidence = list(dict.fromkeys(existing["evidence_sessions"] + candidate["evidence_sessions"]))
        existing["evidence_sessions"] = evidence
        if len(candidate["sub_profile_name"]) < len(existing["sub_profile_name"]):
            existing["sub_profile_name"] = candidate["sub_profile_name"]
    return [
        candidate for candidate in merged.values()
        if len(candidate["evidence_sessions"]) >= MIN_EVIDENCE_SESSIONS
    ]


def _evidence_for_candidate(candidate: dict, sessions_by_id: Dict[str, Session]) -> List[EvidenceTurn]:
    evidence = []
    for session_id in candidate["evidence_sessions"]:
        session = sessions_by_id.get(session_id)
        if not session or not session.turns:
            continue
        turn = session.turns[-1]
        segment = (turn.segments or [])[-1] if turn.segments else None
        segment_text = str(segment.get("text", "") or "") if isinstance(segment, dict) else ""
        segment_id = (
            str(segment.get("segment_id") or "")
            if isinstance(segment, dict) else ""
        )
        if not segment_id and segment is not None:
            segment_id = f"{session.session_id}:{turn.turn_id}:{len(turn.segments) - 1}"
        evidence.append(EvidenceTurn(
            session_id=session.session_id,
            turn_id=turn.turn_id,
            segment_id=segment_id,
            dialogue_act="+".join(turn.dialogue_acts or []),
            user_message=segment_text or turn.user_message or "",
        ))
    return evidence


def _save_sub_profile_candidates(user_id: str, candidates: List[dict], llm: LLMClient) -> str:
    storage = llm.get_storage_config()
    data_dir = storage.get("data_dir", "./data_cache")
    os.makedirs(data_dir, exist_ok=True)
    file_path = os.path.join(data_dir, f"sub_profile_candidates_{user_id}.json")

    existing = []
    if os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as handle:
                existing = json.load(handle).get("sub_profile_candidates", [])
        except (OSError, json.JSONDecodeError) as error:
            logger.warning(f"读取既有子 Profile 候选失败，将仅保存本次结果: {error}")

    fingerprints = {
        "\u241f".join([
            item.get("parent_profile", ""),
            item.get("sub_profile_name", ""),
            item.get("trigger_condition", ""),
        ])
        for item in existing
    }
    for candidate in candidates:
        fingerprint = "\u241f".join([
            candidate.get("parent_profile", ""),
            candidate.get("sub_profile_name", ""),
            candidate.get("trigger_condition", ""),
        ])
        if fingerprint not in fingerprints:
            existing.append(candidate)
            fingerprints.add(fingerprint)

    payload = {
        "user_id": user_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sub_profile_candidates": existing,
    }
    with open(file_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return file_path


def incubate_sub_profile_candidates(
    user_id: str,
    draft_profiles: List[DraftProfile],
    profile_sessions: Dict[str, List[Session]],
    llm: LLMClient = None,
) -> List[DraftProfile]:
    """基于异常会话关键轮次，为稳定新场景生成子 Profile 创建候选。"""
    if llm is None:
        llm = LLMClient.get_instance()

    try:
        batch_size = max(1, int(llm.get_pipeline_setting("sub_profile_batch_size", DEFAULT_BATCH_SIZE)))
    except (TypeError, ValueError):
        batch_size = DEFAULT_BATCH_SIZE

    exported_candidates = []
    total_added = 0

    for draft in draft_profiles:
        sessions = profile_sessions.get(draft.profile, [])
        snippets = _collect_abnormal_snippets(draft, sessions)
        if len(snippets) < MIN_EVIDENCE_SESSIONS:
            continue

        raw_candidates = []
        for batch in _batch_items(snippets, batch_size):
            raw_candidates.extend(_infer_batch_candidates(
                draft.profile,
                draft.profile_name,
                batch,
                llm,
            ))

        candidates = _merge_candidates(raw_candidates)
        if not candidates:
            continue

        sessions_by_id = {session.session_id: session for session in sessions}
        for candidate in candidates:
            evidence = _evidence_for_candidate(candidate, sessions_by_id)
            if len(evidence) < MIN_EVIDENCE_SESSIONS:
                continue
            rule_text = (
                f"适用场景：{candidate['applicable_scenario']}\n"
                f"证据会话：{'、'.join(candidate['evidence_sessions'])}"
            )
            draft.candidate_rules.append(CandidateRule(
                profile_id=draft.profile_name,
                target_dimension="",
                candidate_rule=rule_text,
                evidence=evidence,
                need_user_confirmation=True,
                parent_profile_id=draft.profile,
                sub_profile_name=candidate["sub_profile_name"],
                sub_profile_condition=candidate["trigger_condition"],
            ))
            exported_candidates.append({
                "parent_profile": draft.profile,
                "parent_profile_name": draft.profile_name,
                "sub_profile_name": candidate["sub_profile_name"],
                "trigger_condition": candidate["trigger_condition"],
                "applicable_scenario": candidate["applicable_scenario"],
                "evidence_sessions": candidate["evidence_sessions"],
            })
            total_added += 1

    if exported_candidates:
        file_path = _save_sub_profile_candidates(user_id, exported_candidates, llm)
        logger.info(
            f"子 Profile 候选已生成: user={user_id}, 新增={total_added}, file={file_path}"
        )

    return draft_profiles
