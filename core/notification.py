import json
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional

from .llm_client import LLMClient
from models.profile import DraftProfile, NotificationData, NotificationOption

logger = logging.getLogger("Notification")


def _rule_fingerprint(entry: dict) -> str:
    """用于增量合并的稳定规则标识；不以展示序号作为业务主键。"""
    parts = (
        entry.get("profile", ""),
        entry.get("profile_name", ""),
        entry.get("target_dimension", ""),
        entry.get("candidate_rule", ""),
        entry.get("parent_profile_id", ""),
        entry.get("sub_profile_name", ""),
        entry.get("sub_profile_condition", ""),
        entry.get("memory_field", ""),
    )
    return "␟".join(str(part) for part in parts)


def _evidence_text(rule) -> str:
    evidence_parts = []
    for evidence in rule.evidence[:2]:
        message = evidence.user_message or ""
        snippet = message[:30] + "..." if len(message) > 30 else message
        evidence_parts.append(f"{evidence.session_id}/{evidence.turn_id}「{snippet}」")
    return "、".join(evidence_parts) if evidence_parts else "近期多次出现"


def _confidence_label(entry: dict) -> str:
    """返回置信度标签"""
    level = entry.get("confidence_level", "medium")
    if level == "high":
        return "[HIGH]"
    elif level == "low":
        return "[LOW]"
    return "[MED]"


def _build_new_entries(draft_profiles: List[DraftProfile]) -> List[dict]:
    """由候选规则生成待确认项；展示和写回均使用同一份 entry。"""
    entries = []
    for draft in draft_profiles:
        # 获取置信度分组（由 pipeline 设置的临时属性）
        confidence_groups = getattr(draft, '_confidence_groups', {})
        high_ids = set(confidence_groups.get("high", []))
        low_ids = set(confidence_groups.get("low", []))

        for rule_index, rule in enumerate(draft.candidate_rules):
            if not rule.candidate_rule:
                continue
            # 跳过低置信度候选
            if any(fid in low_ids for fid in [rule.candidate_rule]):
                continue

            # 判断置信度
            is_high = any(fid in high_ids for fid in [rule.candidate_rule])
            confidence = "high" if is_high else "medium"

            entry = {
                "profile": draft.profile,
                "profile_name": draft.profile_name,
                "target_dimension": rule.target_dimension,
                "candidate_rule": rule.candidate_rule,
                "proposed_updates": {rule.target_dimension: rule.candidate_rule},
                "rule_index": rule_index,
                "evidence": _evidence_text(rule),
                "confidence_level": confidence,
            }
            if rule.parent_profile_id:
                entry["parent_profile_id"] = rule.parent_profile_id
            if rule.sub_profile_name:
                entry["sub_profile_name"] = rule.sub_profile_name
            if rule.sub_profile_condition:
                entry["sub_profile_condition"] = rule.sub_profile_condition
            if rule.memory_field:
                entry["memory_field"] = rule.memory_field
            entries.append(entry)
    return entries


def _notification_from_options_map(options_map: Dict[str, dict]) -> NotificationData:
    options = []
    for raw_id in sorted(options_map, key=lambda value: int(value) if str(value).isdigit() else 10**9):
        entry = options_map[raw_id]
        confidence_tag = _confidence_label(entry)
        if entry.get("parent_profile_id"):
            description = (
                f"{confidence_tag} | "
                f"建议创建子 Profile [{entry.get('sub_profile_name') or entry.get('sub_profile_condition') or '未命名子场景'}]："
                f"{entry.get('sub_profile_condition') or entry.get('candidate_rule', '')}"
            )
        else:
            description = f"{confidence_tag} | {entry.get('candidate_rule', '')}"
        options.append(NotificationOption(
            id=int(raw_id) if str(raw_id).isdigit() else len(options) + 1,
            profile=entry.get("profile_name", entry.get("profile", "")),
            description=description,
            evidence=entry.get("evidence", "近期多次出现"),
            target_dimension=entry.get("target_dimension", ""),
            rule_index=entry.get("rule_index", 0),
        ))
    return NotificationData(
        greeting="我从近期对话中整理出以下可复用规则，请确认要写入哪些：",
        options=options,
        closing="请回复序号（可多选，如 1,3），或回复 NONE。",
    )


def generate_notification(
    user_id: str, draft_profiles: List[DraftProfile], llm: LLMClient = None
) -> Optional[NotificationData]:
    """兼容接口：使用确定性模板生成通知，不再调用 LLM 改写选项。"""
    entries = _build_new_entries(draft_profiles)
    if not entries:
        return None
    options_map = {str(index): entry for index, entry in enumerate(entries, start=1)}
    return _notification_from_options_map(options_map)


def run_notification(
    user_id: str, draft_profiles: List[DraftProfile], llm: LLMClient = None
) -> Optional[str]:
    """
    增量保存待确认规则。

    既有规则保留原展示序号，新 Profile 的候选仅追加新序号；展示文本和
    options_map 从同一数据源生成，因此用户看到的序号与实际写回严格一致。
    """
    if llm is None:
        llm = LLMClient.get_instance()

    storage = llm.get_storage_config()
    data_dir = storage.get("data_dir", "./data_cache")
    os.makedirs(data_dir, exist_ok=True)
    pending_file = os.path.join(data_dir, f"pending_{user_id}.json")

    previous_data = {}
    if os.path.exists(pending_file):
        try:
            with open(pending_file, "r", encoding="utf-8") as handle:
                previous_data = json.load(handle)
        except (OSError, json.JSONDecodeError) as error:
            logger.warning(f"读取既有待确认状态失败，将新建状态: {error}")

    options_map = dict(previous_data.get("options_map", {}))
    known_fingerprints = {
        _rule_fingerprint(entry)
        for entry in options_map.values()
        if isinstance(entry, dict)
    }
    numeric_ids = [int(key) for key in options_map if str(key).isdigit()]
    next_id = max(numeric_ids, default=0) + 1
    added_count = 0

    for entry in _build_new_entries(draft_profiles):
        fingerprint = _rule_fingerprint(entry)
        if fingerprint in known_fingerprints:
            continue
        options_map[str(next_id)] = entry
        known_fingerprints.add(fingerprint)
        next_id += 1
        added_count += 1

    if not options_map:
        logger.info(f"用户 [{user_id}] 没有待确认的新规则")
        return None

    notification = _notification_from_options_map(options_map)
    state_data = {
        "user_id": user_id,
        "status": "waiting_for_reply",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "notification_text": notification.to_text(),
        "options_map": options_map,
    }
    with open(pending_file, "w", encoding="utf-8") as handle:
        json.dump(state_data, handle, ensure_ascii=False, indent=2)

    logger.info(
        f"待确认状态已增量保存: user={user_id}, 新增={added_count}, "
        f"当前待确认={len(options_map)}, file={pending_file}"
    )
    print("\n========= 准备发送给用户的消息 =========")
    print(notification.to_text())
    print("=========================================\n")
    return pending_file
