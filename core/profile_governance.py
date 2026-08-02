import json
import logging
import os
import re
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple

from .llm_client import LLMClient
from .profile_manager import _profile_filename, load_profile
from models.profile import CandidateRule, DraftProfile

logger = logging.getLogger("ProfileGovernance")

DIMENSION_RULE_LIMIT = 15

DIMENSION_LABELS = {
    "applicable_scenario": "适用场景",
    "skill_dependencies": "技能依赖",
    "goal_criteria": "目标标准",
    "process_orchestration": "流程编排",
    "collaboration_standards": "协作规范",
    "knowledge_presets": "知识预设",
    "delivery_standards": "交付规范",
}


def _split_existing_dimension_rules(text: str) -> List[str]:
    """把 Profile 维度文本拆成规则行，用于统计已有规则数量。"""
    if not text:
        return []

    rules = []
    for line in text.splitlines():
        item = line.strip()
        item = re.sub(r"^\s*[-*•·]\s*", "", item)
        item = re.sub(r"^\s*\d+[.、]\s*", "", item)
        item = item.strip()
        if item:
            rules.append(item)
    return rules or [text.strip()]


def _evidence_text(rule: CandidateRule) -> str:
    evidence_parts = []
    for evidence in rule.evidence[:2]:
        message = evidence.user_message or ""
        snippet = message[:30] + "..." if len(message) > 30 else message
        evidence_parts.append(f"{evidence.session_id}/{evidence.turn_id}「{snippet}」")
    return "、".join(evidence_parts) if evidence_parts else "近期多次出现"


def _dimension_counts(
    user_id: str,
    profile: str,
    profile_name: str,
    llm: LLMClient,
) -> Dict[str, int]:
    existing_dims = load_profile(user_id, profile, profile_name, llm).to_dict()
    return {
        dimension: len(_split_existing_dimension_rules(value))
        for dimension, value in existing_dims.items()
    }


def _report_fingerprint(item: dict) -> str:
    return "\u241f".join([
        str(item.get("业务场景", "")),
        str(item.get("Profile文件", "")),
        str(item.get("Profile维度", "")),
        str(item.get("候选规则", "")),
    ])


def _load_existing_report(file_path: str) -> dict:
    if not os.path.exists(file_path):
        return {}
    try:
        with open(file_path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        logger.warning(f"读取既有治理报告失败，将重新生成: {error}")
        return {}


def _flatten_report_items(report_data: dict) -> List[dict]:
    items = []
    for group in report_data.get("待整理内容", []):
        for rule in group.get("暂缓写入的候选规则", []):
            items.append({
                "业务场景": group.get("业务场景", ""),
                "Profile文件": group.get("Profile文件", ""),
                "Profile维度": group.get("Profile维度", ""),
                "当前规则数量": group.get("当前规则数量", 0),
                "候选规则": rule.get("候选规则", ""),
                "证据来源": rule.get("证据来源", ""),
            })
    return items


def _build_report_data(user_id: str, items: List[dict]) -> dict:
    grouped: Dict[Tuple[str, str, str], dict] = {}
    for item in items:
        key = (item["业务场景"], item["Profile文件"], item["Profile维度"])
        group = grouped.setdefault(key, {
            "业务场景": item["业务场景"],
            "Profile文件": item["Profile文件"],
            "Profile维度": item["Profile维度"],
            "当前规则数量": item["当前规则数量"],
            "暂缓规则数量": 0,
            "暂缓写入的候选规则": [],
            "整理建议": (
                f"建议检查“{item['Profile维度']}”维度中是否存在语义相近或可以合并的规则，"
                "再决定是否手动补充上述候选规则。"
            ),
        })
        group["暂缓写入的候选规则"].append({
            "序号": len(group["暂缓写入的候选规则"]) + 1,
            "候选规则": item["候选规则"],
            "证据来源": item["证据来源"],
        })
        group["暂缓规则数量"] = len(group["暂缓写入的候选规则"])

    return {
        "用户": user_id,
        "生成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "说明": (
            f"以下候选规则没有进入普通待确认列表，因为它们所在的 Profile 维度已达到 "
            f"{DIMENSION_RULE_LIMIT} 条规则上限。建议用户手动打开对应 Profile 文件，"
            "检查是否需要合并、删除或补充这些规则。"
        ),
        "待整理内容": list(grouped.values()),
    }


def _save_governance_report(user_id: str, new_items: List[dict], llm: LLMClient) -> str:
    storage = llm.get_storage_config()
    data_dir = storage.get("data_dir", "./data_cache")
    os.makedirs(data_dir, exist_ok=True)
    file_path = os.path.join(data_dir, f"profile_governance_review_{user_id}.json")

    existing_data = _load_existing_report(file_path)
    merged_items = _flatten_report_items(existing_data)
    fingerprints = {_report_fingerprint(item) for item in merged_items}

    for item in new_items:
        fingerprint = _report_fingerprint(item)
        if fingerprint in fingerprints:
            continue
        merged_items.append(item)
        fingerprints.add(fingerprint)

    report_data = _build_report_data(user_id, merged_items)
    with open(file_path, "w", encoding="utf-8") as handle:
        json.dump(report_data, handle, ensure_ascii=False, indent=2)
    return file_path


def split_governed_candidate_rules(
    user_id: str,
    draft_profiles: List[DraftProfile],
    llm: LLMClient = None,
) -> List[DraftProfile]:
    """
    将候选规则分流为普通待确认和 Profile 维度治理报告。

    明显重复规则已在维度映射阶段过滤。这里仅处理非重复规则：
    - scene_memory 与子 Profile 候选继续走普通待确认；
    - 普通 Profile 维度最多通过普通流程补到 15 条；
    - 超过 15 条的候选写入中文治理报告，不进入 pending。
    """
    if llm is None:
        llm = LLMClient.get_instance()

    # 候选规则在用户确认前不计入 Profile 治理上限。
    # 真正写回时由 profile_manager 根据当前 Profile 的实时规则数量执行限制。
    logger.info("跳过确认前的维度数量截断，候选规则全部交给用户确认")
    return draft_profiles

    report_items: List[dict] = []

    for draft in draft_profiles:
        counts = _dimension_counts(user_id, draft.profile, draft.profile_name, llm)
        accepted_counts = defaultdict(int)
        normal_rules: List[CandidateRule] = []

        for rule in draft.candidate_rules:
            dimension = rule.target_dimension
            if (
                not dimension
                or dimension == "scene_memory"
                or rule.parent_profile_id
                or dimension not in DIMENSION_LABELS
            ):
                normal_rules.append(rule)
                continue

            existing_count = counts.get(dimension, 0)
            projected_count = existing_count + accepted_counts[dimension] + 1
            if projected_count <= DIMENSION_RULE_LIMIT:
                normal_rules.append(rule)
                accepted_counts[dimension] += 1
                continue

            profile_file = f"{_profile_filename(user_id, draft.profile, draft.profile_name)}.md"
            report_items.append({
                "业务场景": draft.profile_name,
                "Profile文件": profile_file,
                "Profile维度": DIMENSION_LABELS[dimension],
                "当前规则数量": existing_count,
                "候选规则": rule.candidate_rule,
                "证据来源": _evidence_text(rule),
            })

        draft.candidate_rules = normal_rules

    if report_items:
        report_file = _save_governance_report(user_id, report_items, llm)
        logger.info(
            f"Profile 维度治理报告已生成: user={user_id}, "
            f"暂缓={len(report_items)}, file={report_file}"
        )

    return draft_profiles
