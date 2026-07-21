import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

import hashlib

from .llm_client import LLMClient
from .feature_relations import RelationGraph
from models.profile import ProfileDimensions

logger = logging.getLogger("ProfileManager")

# Markdown 中文字段名 → 维度字段名 映射（与 ProfileDimensions.to_markdown 保持一致）
_MD_FIELD_MAP = {
    "适用场景": "applicable_scenario",
    "技能依赖": "skill_dependencies",
    "目标标准": "goal_criteria",
    "流程编排": "process_orchestration",
    "协作规范": "collaboration_standards",
    "知识预设": "knowledge_presets",
    "交付规范": "delivery_standards",
}


def _resolve_dir(path: str) -> str:
    return os.path.expanduser(path)


def _profile_dir(llm: LLMClient) -> str:
    base = _resolve_dir(llm.get_storage_config().get("profile_dir", "~/.claude/profiles"))
    os.makedirs(base, exist_ok=True)
    return base


def _profile_filename(user_id: str, profile: str, profile_name: str) -> str:
    safe_user_id = re.sub(r'[\\/:*?"<>|]', "_", user_id)
    safe_name = re.sub(r'[\\/:*?"<>|]', "_", profile_name)
    return f"{safe_user_id}_{profile}_{safe_name}"


def _parse_markdown(content: str) -> dict:
    """将 Profile Markdown 便签反解析为维度字典"""
    dims = {}
    # 匹配 ## 标题 后面跟着的内容（直到下一个 ## 或结尾）
    blocks = re.split(r"\n(?=## )", content)
    for block in blocks:
        m = re.match(r"## (.+?)\n\n(.+)", block, re.DOTALL)
        if m:
            label = m.group(1).strip()
            value = m.group(2).strip()
            field = _MD_FIELD_MAP.get(label)
            if field:
                dims[field] = value
    return dims


def _parse_scene_memory(md_content: str) -> dict:
    """从 Profile Markdown 中提取场景记忆 YAML 块。返回 dict，不存在则返回 {}。"""
    pattern = r'## 场景记忆\s*\n\s*```yaml\s*\n(.*?)\n```'
    m = re.search(pattern, md_content, re.DOTALL)
    if not m:
        return {}
    try:
        data = yaml.safe_load(m.group(1))
        return data if isinstance(data, dict) else {}
    except yaml.YAMLError:
        logger.warning("场景记忆 YAML 解析失败，返回空字典")
        return {}


def _update_scene_memory_yaml(md_content: str, updates: dict) -> str:
    """将 updates 合并到 Profile Markdown 末尾的场景记忆 YAML 块。不存在则创建。"""
    existing = _parse_scene_memory(md_content)
    existing.update(updates)

    yaml_str = yaml.dump(existing, allow_unicode=True, default_flow_style=False)
    new_block = f"## 场景记忆\n\n```yaml\n{yaml_str}```"

    pattern = r'## 场景记忆\s*\n\s*```yaml\s*\n.*?\n```'
    if re.search(pattern, md_content, re.DOTALL):
        return re.sub(pattern, new_block, md_content, flags=re.DOTALL)
    else:
        return md_content.rstrip() + "\n\n" + new_block + "\n"


def load_profile(user_id: str, profile: str, profile_name: str, llm: LLMClient = None) -> ProfileDimensions:
    """从 Markdown 便签加载单个 Profile，不存在则返回空维度"""
    if llm is None:
        llm = LLMClient.get_instance()
    stem = _profile_filename(user_id, profile, profile_name)
    md_path = os.path.join(_profile_dir(llm), f"{stem}.md")

    if os.path.exists(md_path):
        with open(md_path, "r", encoding="utf-8") as f:
            data = _parse_markdown(f.read())
        return ProfileDimensions(**{k: data.get(k, "") for k in ProfileDimensions().to_dict()})
    return ProfileDimensions()


def save_profile(user_id: str, profile: str, profile_name: str,
                 dimensions: ProfileDimensions, llm: LLMClient = None):
    """保存单个 Profile 的 Markdown 便签"""
    if llm is None:
        llm = LLMClient.get_instance()
    stem = _profile_filename(user_id, profile, profile_name)
    md_path = os.path.join(_profile_dir(llm), f"{stem}.md")

    md_content = dimensions.to_markdown(profile_name)
    # 常规维度写回不能覆盖此前由 PROVIDE_INFO 沉淀的场景记忆。
    if os.path.exists(md_path):
        with open(md_path, "r", encoding="utf-8") as f:
            scene_memory = _parse_scene_memory(f.read())
        if scene_memory:
            md_content = _update_scene_memory_yaml(md_content, scene_memory)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    logger.info(f"Profile 已保存至: {md_path}")


def apply_user_reply(user_id: str, user_reply: str, llm: LLMClient = None) -> str:
    """处理用户对确认提示的回复，按场景独立更新 profile"""
    if llm is None:
        llm = LLMClient.get_instance()
    storage = llm.get_storage_config()
    data_dir = storage.get("data_dir", "./data_cache")
    pending_file = os.path.join(data_dir, f"pending_{user_id}.json")

    if not os.path.exists(pending_file):
        logger.warning(f"用户 [{user_id}] 没有等待确认的习惯任务")
        return "没有等待确认的记录哦。"

    with open(pending_file, "r", encoding="utf-8") as f:
        pending_data = json.load(f)

    options_map = pending_data.get("options_map", {})

    normalized_reply = user_reply.strip()
    if normalized_reply in {"都不要", "不要"}:
        os.remove(pending_file)
        return "好的，已经取消这些习惯记录。"

    selected_indices = re.findall(r"\d+", user_reply)
    if not selected_indices:
        return "我没听懂，请直接回复序号，比如 '1' 或 '都不要'。"

    updated_profiles = set()
    created_sub_profiles = []
    updated_memories = set()

    applied_indices = set()
    for idx in selected_indices:
        if idx not in options_map:
            continue
        task = options_map[idx]
        applied_indices.add(idx)
        profile = task["profile"]
        profile_name = task["profile_name"]

        # ── 分发：按隐式信号判断动作类型 ──
        if task.get("parent_profile_id"):
            # 子 Profile 创建
            parent_id = task["parent_profile_id"]
            condition = task.get("sub_profile_condition", "")
            candidate_rule = task.get("candidate_rule", "")
            sub_name_source = task.get("sub_profile_name") or condition
            slug = re.sub(r'[\s]+', '_', sub_name_source.strip())
            slug = re.sub(r'[\\/:*?"<>|]', '', slug)
            sub_name = f"{parent_id}_{slug}" if slug else f"{parent_id}_sub"

            sub_dims = ProfileDimensions()
            sub_dims.applicable_scenario = (
                f"父 Profile: {parent_id}\n"
                f"子 Profile: {task.get('sub_profile_name', sub_name)}\n"
                f"触发条件: {condition}\n"
                f"适用说明: {candidate_rule}"
            )
            save_profile(user_id, parent_id, sub_name, sub_dims, llm)
            created_sub_profiles.append(sub_name)

        elif task.get("target_dimension") == "scene_memory":
            # 场景记忆更新
            candidate_rule = task.get("candidate_rule", "")
            mem_field = task.get("memory_field", "")
            yaml_key = mem_field if mem_field else "recent_fact"
            stem = _profile_filename(user_id, profile, profile_name)
            md_path = os.path.join(_profile_dir(llm), f"{stem}.md")
            if os.path.exists(md_path):
                with open(md_path, "r", encoding="utf-8") as f:
                    content = f.read()
            else:
                dims = ProfileDimensions()
                content = dims.to_markdown(profile_name)

            new_content = _update_scene_memory_yaml(
                content, {yaml_key: candidate_rule}
            )
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(new_content)
            updated_memories.add(profile_name)

        else:
            # 常规维度更新（关系感知）
            proposed_updates = task.get("proposed_updates", {})
            dims = load_profile(user_id, profile, profile_name, llm)

            # ── Change 4: 关系感知写入 ──
            storage = llm.get_storage_config()
            data_dir = storage.get("data_dir", "./data_cache")
            relation_graph = RelationGraph(profile_name, data_dir)
            relation_graph.load()

            for dimension, new_value in proposed_updates.items():
                existing = getattr(dims, dimension, "")
                if not existing:
                    setattr(dims, dimension, new_value)
                    # 注册新特征
                    fid = hashlib.sha256(
                        (dimension + new_value).encode("utf-8")
                    ).hexdigest()[:12]
                    relation_graph.add_feature(fid, new_value, profile_name, dimension)
                    relation_graph.transition_state(fid, "active", "用户确认写入")
                elif new_value not in existing:
                    # 检查关系后写入
                    fid = hashlib.sha256(
                        (dimension + new_value).encode("utf-8")
                    ).hexdigest()[:12]
                    relation_graph.add_feature(fid, new_value, profile_name, dimension)
                    relations, actions = relation_graph.infer_relations(new_value, fid, llm)
                    if actions:
                        relation_graph.apply_recommended_actions(actions)
                    relation_graph.transition_state(fid, "active", "用户确认写入")
                    # 追加新值（旧值保留，不做覆盖）
                    setattr(dims, dimension, f"{existing}\n{new_value}")

            relation_graph.save()
            save_profile(user_id, profile, profile_name, dims, llm)
            updated_profiles.add(profile_name)

    # ── 构建回复消息 ──
    parts = []
    if updated_profiles:
        parts.append(f"已更新 {', '.join(updated_profiles)} 的习惯规则")
    if created_sub_profiles:
        parts.append(f"已创建子场景: {', '.join(created_sub_profiles)}")
    if updated_memories:
        parts.append(f"已更新 {', '.join(updated_memories)} 的场景记忆")
    if not parts:
        return "回复的序号无效哦，请重新核对。"

    # 只移除已确认的序号，其他 Profile 或未选择规则继续保留待确认状态。
    remaining_options = {
        idx: task for idx, task in options_map.items()
        if idx not in applied_indices
    }
    if remaining_options:
        from .notification import _notification_from_options_map
        pending_data["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        pending_data["options_map"] = remaining_options
        pending_data["notification_text"] = _notification_from_options_map(remaining_options).to_text()
        with open(pending_file, "w", encoding="utf-8") as f:
            json.dump(pending_data, f, ensure_ascii=False, indent=2)
    else:
        os.remove(pending_file)
    msg = "好的，" + "；".join(parts) + "。"
    logger.info(f"用户 [{user_id}] 的 Profile 已处理: {msg}")
    return msg


def get_pending_notification(user_id: str, llm: LLMClient = None) -> Optional[str]:
    if llm is None:
        llm = LLMClient.get_instance()
    storage = llm.get_storage_config()
    data_dir = storage.get("data_dir", "./data_cache")
    pending_file = os.path.join(data_dir, f"pending_{user_id}.json")

    if not os.path.exists(pending_file):
        return None

    with open(pending_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("notification_text", "")
