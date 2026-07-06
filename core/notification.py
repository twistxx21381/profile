import json
import logging
import os
from typing import List, Optional

from .llm_client import LLMClient
from models.profile import DraftProfile, NotificationData, NotificationOption

logger = logging.getLogger("Notification")


def generate_notification(
    user_id: str, draft_profiles: List[DraftProfile], llm: LLMClient = None
) -> Optional[NotificationData]:
    """
    根据草稿 Profile 生成次日轻量确认提示。
    先用模板生成基础结构，再通过 LLM 润色语气使其自然拟人。
    返回 NotificationData 或 None（无值得确认的内容时）。
    """
    if llm is None:
        llm = LLMClient.get_instance()

    logger.info(f"开始为用户 [{user_id}] 生成确认提示...")

    # Step 1: 从 candidate_rules 中提取所有有效候选项
    options = []
    option_index = 1
    for dp in draft_profiles:
        for rule_idx, rule in enumerate(dp.candidate_rules):
            if not rule.candidate_rule:
                continue
            # 构建紧凑证据展示字符串（取前2条 evidence）
            evidence_parts = []
            for e in rule.evidence[:2]:
                msg_snippet = e.user_message[:30] + "..." if len(e.user_message) > 30 else e.user_message
                evidence_parts.append(f"{e.session_id}/{e.turn_id}「{msg_snippet}」")
            evidence_str = "、".join(evidence_parts) if evidence_parts else "近期多次出现"

            options.append(NotificationOption(
                id=option_index,
                profile=dp.profile_name,
                description=rule.candidate_rule,
                evidence=evidence_str,
                target_dimension=rule.target_dimension,
                rule_index=rule_idx,
            ))
            option_index += 1

    if not options:
        logger.info(f"用户 [{user_id}] 没有提取到值得确认的新习惯")
        return None

    # Step 2: 使用 LLM 优化提示语气
    habits_for_llm = [
        {
            "id": opt.id,
            "profile": opt.profile,
            "target_dimension": opt.target_dimension,
            "description": opt.description,
            "evidence": opt.evidence,
        }
        for opt in options
    ]

    system_prompt = (
        "你是一个贴心、懂业务的数字助理。你的任务是根据昨日从用户对话中提取出的【行为特征】，"
        "生成一段次日发送给用户的'习惯确认提示'。\n"
        "语气要求：自然、亲切、像人（参考句式：昨晚我复盘了你最近的用法，发现几个可以记成习惯的模式……）。\n"
        "呈现要求：每条习惯必须简短，并用括号附上极简的证据。\n\n"
        "请返回 JSON 格式数据：\n"
        "{\n"
        '  "greeting": "问候语",\n'
        '  "options": [{"id": 1, "profile": "Profile名", "description": "习惯描述", "evidence": "证据简短说明"}],\n'
        '  "closing": "结束语（提示用户回复序号或拒绝，如：要记哪个？直接回序号，或回 都不要 。)"\n'
        "}"
    )
    user_prompt = f"【提取到的用户新习惯】：\n{json.dumps(habits_for_llm, ensure_ascii=False, indent=2)}"

    model = llm.get_pipeline_model("notification")
    raw = llm.chat_json(system_prompt, user_prompt, model=model, temperature=0.4)

    if raw and "options" in raw:
        notification = NotificationData(
            greeting=raw.get("greeting", "昨晚我复盘了你最近的用法，发现几个可以记成习惯的模式，你看要不要："),
            options=[
                NotificationOption(
                    id=opt.get("id", i + 1),
                    profile=opt.get("profile", ""),
                    description=opt.get("description", ""),
                    evidence=opt.get("evidence", ""),
                )
                for i, opt in enumerate(raw.get("options", []))
            ],
            closing=raw.get("closing", "要记哪个？直接回序号，或回\"都不要\"。"),
        )
    else:
        # 兜底：纯模板生成
        notification = NotificationData(
            greeting="助理：昨晚我复盘了你最近的用法，发现几个可以记成习惯的模式，你看要不要：",
            options=options,
            closing="要记哪个？直接回序号，或回\"都不要\"。",
        )

    return notification


def run_notification(
    user_id: str, draft_profiles: List[DraftProfile], llm: LLMClient = None
) -> Optional[str]:
    """
    通知生成阶段入口：
    生成确认提示，创建 pending 状态文件等待用户回复。
    返回 pending 状态文件路径，或 None。
    """
    if llm is None:
        llm = LLMClient.get_instance()

    notification = generate_notification(user_id, draft_profiles, llm)
    if notification is None:
        return None

    # 构建序号到修改内容的映射（从 candidate_rules 驱动）
    options_map = {}
    option_idx = 1
    for dp in draft_profiles:
        for rule_idx, rule in enumerate(dp.candidate_rules):
            if not rule.candidate_rule:
                continue
            dim_key = rule.target_dimension
            entry = {
                "profile": dp.profile,
                "profile_name": dp.profile_name,
                "target_dimension": dim_key,
                "candidate_rule": rule.candidate_rule,
                "proposed_updates": {dim_key: rule.candidate_rule},
                "rule_index": rule_idx,
            }
            # 子 Profile 创建：携带父 Profile 和触发条件
            if rule.parent_profile_id:
                entry["parent_profile_id"] = rule.parent_profile_id
            if rule.sub_profile_condition:
                entry["sub_profile_condition"] = rule.sub_profile_condition
            # 场景记忆：携带 YAML 键名
            if rule.memory_field:
                entry["memory_field"] = rule.memory_field
            options_map[str(option_idx)] = entry
            option_idx += 1

    # 保存 pending 状态
    storage = llm.get_storage_config()
    data_dir = storage.get("data_dir", "./data_cache")
    os.makedirs(data_dir, exist_ok=True)

    from datetime import datetime
    state_data = {
        "user_id": user_id,
        "status": "waiting_for_reply",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "notification_text": notification.to_text(),
        "options_map": options_map,
    }

    pending_file = os.path.join(data_dir, f"pending_{user_id}.json")
    with open(pending_file, "w", encoding="utf-8") as f:
        json.dump(state_data, f, ensure_ascii=False, indent=2)

    logger.info(f"确认提示已生成，待确认状态已保存至: {pending_file}")

    # 打印预览
    print("\n========= 准备发送给用户的消息 =========")
    print(notification.to_text())
    print("=========================================\n")

    return pending_file
