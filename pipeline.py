"""
需求4 —— 核心流水线编排器

完整流程（5阶段）：
  原始对话日志（已按 profile 拆分，每会话含交互轮次 turns）
  → 阶段1: 对话行为分类（classify → 填充每个 turn 的 dialogue_acts）
  → 阶段2: 行为特征提取（按 act 类型分组，分别提取 4 类特征）
  → 阶段3: Memory 候选提取（从 PROVIDE_INFO 中提取待持久化事实）
  → 阶段4: 维度映射（将特征映射到 Profile 七大维度）
  → 阶段5: 确认提示生成（用户确认后写入 Profile）

jsonl_to_dialogues.py 已完成 profile 检测与 turn 构建。
"""

import json
import logging
import os
from pathlib import Path
from typing import List, Optional

from core.llm_client import LLMClient
from core.dialogue_act_classifier import run_classifier
from core.context_summary import prepare_session_summaries
from core.feature_extractor import run_feature_extractor
from core.memory_extractor import run_memory_extraction
from core.dimension_mapper import run_dimension_mapper
from core.profile_incubator import incubate_sub_profile_candidates
from core.notification import run_notification
from models.dialogue import Session, DialogueTurn
from jsonl_to_dialogues import run_conversion

logger = logging.getLogger("Pipeline")


def _normalize_acts(raw) -> list:
    """兼容新旧格式的 dialogue_acts 字段"""
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str) and raw:
        return [raw]
    return []


def _sessions_from_json(data: dict) -> List[Session]:
    """
    从 JSON 数据构建 Session 对象列表。

    兼容两种格式：
      - 新格式: sessions[].turns[] （含 dialogue_acts）
      - 旧格式: sessions[].messages[]（降级为 turns）
    """
    sessions_data = data.get("sessions", [])
    file_profile = data.get("profile", "")

    sessions = []
    for s in sessions_data:
        turns = []

        # 新格式：直接使用 turns
        if "turns" in s:
            for t in s["turns"]:
                turns.append(DialogueTurn(
                    turn_id=t.get("turn_id", ""),
                    user_message=t.get("user_message", ""),
                    assistant_context=t.get("assistant_context", ""),
                    dialogue_acts=_normalize_acts(t.get("dialogue_acts", [])),
                    segments=t.get("segments", []),
                    summary=t.get("summary", ""),
                    previous_turns_summary=t.get("previous_turns_summary", []),
                ))
        # 旧格式兼容：从 messages 构建 turns
        elif "messages" in s:
            last_assistant = ""
            turn_seq = 0
            for m in s.get("messages", []):
                role = m.get("role", "")
                content = m.get("content", "")
                if role == "assistant":
                    last_assistant = content
                elif role == "user":
                    turn_seq += 1
                    turns.append(DialogueTurn(
                        turn_id=f"T{turn_seq:03d}",
                        user_message=content,
                        assistant_context=last_assistant,
                        dialogue_acts=[],
                    ))

        sessions.append(Session(
            session_id=s.get("session_id", ""),
            profile_used=s.get("profile_used") or file_profile or "",
            skill_used=s.get("skill_used", []),
            turns=turns,
        ))

    return sessions


def _write_context_summaries(data: dict, sessions: List[Session], file_path: str) -> None:
    """将摘要和前两轮摘要输入写回对话中间文件。"""
    session_map = {s.session_id: s for s in sessions}
    for session_data in data.get("sessions", []):
        session = session_map.get(session_data.get("session_id", ""))
        if not session or not isinstance(session_data.get("turns"), list):
            continue
        turn_map = {t.turn_id: t for t in session.turns}
        for turn_data in session_data["turns"]:
            turn = turn_map.get(turn_data.get("turn_id", ""))
            if not turn:
                continue
            turn_data["summary"] = turn.summary
            turn_data["previous_turns_summary"] = turn.previous_turns_summary

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info(f"对话摘要已写回中间文件: {file_path}")


def _prepare_dialogue_file_summaries(
    data: dict,
    sessions: List[Session],
    dialogue_file: str,
    llm: LLMClient,
) -> None:
    """对话结构化完成后立即生成摘要并写回中间文件。"""
    model = llm.get_pipeline_model("classifier")
    for session in sessions:
        prepare_session_summaries(session, llm, model)
    _write_context_summaries(data, sessions, dialogue_file)


def _save_classified_acts(user_id: str, profile_name: str, sessions: List[Session],
                           config_path: str) -> str:
    """
    将分类后的 dialogue_acts 保存到 data_cache/，作为中间结果持久化。

    文件路径: data_cache/classified_acts_{profile_name}.json
    格式:
    {
      "user_id": "...",
      "profile": "...",
      "classified_acts": {
        "S001": {
          "skill_used": ["leave_request"],
          "turns": [{"turn_id":"T001","dialogue_acts":["INITIATE"],...}, ...]
        },
        ...
      }
    }
    """
    llm = LLMClient.get_instance(config_path)
    storage = llm.get_storage_config()
    data_dir = storage.get("data_dir", "./data_cache")
    os.makedirs(data_dir, exist_ok=True)

    acts_dict = {}
    for s in sessions:
        turn_list = []
        for t in s.turns:
            turn_list.append({
                "turn_id": t.turn_id,
                "dialogue_acts": t.dialogue_acts,
                "segments": t.segments,
                "summary": t.summary,
                "user_message": t.user_message,
                "assistant_context": t.assistant_context,
                "previous_turns_summary": t.previous_turns_summary,
            })
        acts_dict[s.session_id] = {
            "skill_used": s.skill_used,
            "turns": turn_list,
        }

    payload = {
        "user_id": user_id,
        "profile": profile_name,
        "classified_acts": acts_dict,
    }
    file_name = f"classified_acts_{profile_name}.json"
    file_path = os.path.join(data_dir, file_name)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    logger.info(f"分类结果已保存至: {file_name}")
    return file_path


def run_pipeline(
    user_id: str,
    profile_name: str,
    sessions: List[Session],
    config_path: str = None,
) -> Optional[str]:
    """
    对单个 profile 执行完整流水线（5 阶段）。

    参数:
        user_id: 用户标识
        profile_name: 场景标识（如 "meeting_notes"）
        sessions: 该场景下的所有会话记录（需含 turns）
        config_path: 配置文件路径

    返回:
        pending_file 路径（如果生成了待确认通知），或 None
    """
    if config_path is None:
        config_path = str(Path(__file__).parent / "config" / "settings.yaml")

    llm = LLMClient.get_instance(config_path)
    logger.info(f"========== Pipeline 启动: user={user_id}, profile={profile_name} ==========")

    profile_groups = {profile_name: sessions}
    logger.info(f"共 {len(sessions)} 个会话，Profile: {profile_name}")

    # 阶段0：先准备前两轮摘要，分类器只读取已生成的摘要。
    logger.info("[阶段0/5] 检查前两轮对话摘要...")
    summary_model = llm.get_pipeline_model("classifier")
    for session in sessions:
        prepare_session_summaries(session, llm, summary_model)
    logger.info("[阶段0/5] 对话摘要检查完成")

    # ── 阶段1: 对话行为分类 ──
    logger.info("[阶段1/5] 对话行为分类...")
    profile_groups = run_classifier(user_id, profile_groups, llm)
    # 统计分类结果（多标签：每条标签各自计数）
    total_turns = sum(len(s.turns) for s in sessions)
    act_dist = {}
    for s in sessions:
        for t in s.turns:
            for act in (t.dialogue_acts or ["UNKNOWN"]):
                act_dist[act] = act_dist.get(act, 0) + 1
    logger.info(f"[阶段1/5] 完成: {total_turns} 个轮次, 分布: {act_dist}")

    # ── 阶段2: 特征提取 ──
    logger.info("[阶段2/5] 特征提取（按 act 分组）...")
    draft_profiles = run_feature_extractor(user_id, profile_groups, llm)

    # ── 阶段3: Memory 候选提取 ──
    logger.info("[阶段3/5] Memory 候选提取（从 PROVIDE_INFO 轮次）...")
    memory_candidates = run_memory_extraction(user_id, profile_groups, llm)
    total_memory = sum(len(v) for v in memory_candidates.values())
    logger.info(f"[阶段3/5] 完成，共 {total_memory} 个候选")

    # PROVIDE_INFO 是独立的长期事实来源；即使行为特征为空，也应进入
    # 维度映射并生成 scene_memory 候选。
    active_profiles = [
        dp for dp in draft_profiles
        if (
            not dp.raw_features.is_empty()
            or memory_candidates.get(dp.profile, [])
            or any(session.skill_used for session in profile_groups.get(dp.profile, []))
        )
    ]
    if not active_profiles:
        logger.info(f"用户 [{user_id}] Profile [{profile_name}] 未提取到有效特征或 Memory，流水线终止")
        return None
    logger.info(f"[阶段2-3/5] 完成，{len(active_profiles)} 个 Profile 有有效特征或 Memory")

    # ── 阶段4: 维度映射 ──
    logger.info("[阶段4/5] 维度映射...")
    draft_profiles = run_dimension_mapper(user_id, active_profiles, profile_groups, memory_candidates, llm)
    logger.info("[阶段4/5] 完成")

    # ── 阶段4.5: 子 Profile 孵化 ──
    logger.info("[阶段4.5/5] 子 Profile 孵化...")
    draft_profiles = incubate_sub_profile_candidates(user_id, draft_profiles, profile_groups, llm)
    logger.info("[阶段4.5/5] 完成")

    # ── 阶段5: 确认提示生成 ──
    logger.info("[阶段5/5] 确认提示生成...")
    pending_file = run_notification(user_id, draft_profiles, llm)
    if pending_file:
        logger.info(f"[阶段5/5] 完成，待确认文件: {pending_file}")
    else:
        logger.info("[阶段5/5] 无需生成确认提示")

    logger.info(f"========== Pipeline 结束: user={user_id}, profile={profile_name} ==========")
    return pending_file


def run_pipeline_from_files(
    profile_name_or_id: str = None,
    dialogue_dir: str = None,
    config_path: str = None,
) -> dict:
    """
    从对话日志目录读取文件并执行流水线。

    支持两种模式：
      1. 指定 profile_name → 只处理 {profile_name}_dialogues.json
      2. 不指定 → 扫描目录下所有 *_dialogues.json

    返回: {profile_name: pending_file_or_None, ...}
    """
    if config_path is None:
        config_path = str(Path(__file__).parent / "config" / "settings.yaml")

    llm = LLMClient.get_instance(config_path)
    storage = llm.get_storage_config()

    if dialogue_dir is None:
        dialogue_dir = storage.get("dialogue_dir", "./dialogues")

    # ── 步骤0: JSONL → dialogues 转换 ──
    jsonl_input_dir = storage.get("jsonl_input_dir", str(Path(__file__).parent.parent / "原始对话"))
    logger.info(f"[步骤0] JSONL → dialogues 转换: {jsonl_input_dir} → {dialogue_dir}")
    run_conversion(
        input_dir=jsonl_input_dir,
        output_dir=dialogue_dir,
        user_id="default",
    )

    if not os.path.exists(dialogue_dir):
        logger.error(f"对话日志目录不存在: {dialogue_dir}")
        return {}

    # 收集要处理的文件
    if profile_name_or_id:
        target_file = os.path.join(dialogue_dir, f"{profile_name_or_id}_dialogues.json")
        if not os.path.exists(target_file):
            logger.error(f"对话日志文件不存在: {target_file}")
            return {}
        dialogue_files = [target_file]
    else:
        dialogue_files = sorted(
            os.path.join(dialogue_dir, f)
            for f in os.listdir(dialogue_dir)
            if f.endswith("_dialogues.json")
        )

    return _run_pipeline_for_dialogue_files(dialogue_files, config_path)


def run_pipeline_from_dialogue_files(
    profile_name_or_id: str = None,
    dialogue_dir: str = None,
    config_path: str = None,
) -> dict:
    """
    直接从 *_dialogues.json 读取并执行流水线，不进行 JSONL → dialogues 转换。

    用于测试 data_test/generated_dialogues 或其他已经构造好的中间数据。
    """
    if config_path is None:
        config_path = str(Path(__file__).parent / "config" / "settings.yaml")

    if dialogue_dir is None:
        dialogue_dir = str(Path(__file__).parent.parent / "data_test" / "generated_dialogues")

    if not os.path.exists(dialogue_dir):
        logger.error(f"对话日志目录不存在: {dialogue_dir}")
        return {}

    if profile_name_or_id:
        target_file = os.path.join(dialogue_dir, f"{profile_name_or_id}_dialogues.json")
        if not os.path.exists(target_file):
            logger.error(f"对话日志文件不存在: {target_file}")
            return {}
        dialogue_files = [target_file]
    else:
        dialogue_files = sorted(
            os.path.join(dialogue_dir, f)
            for f in os.listdir(dialogue_dir)
            if f.endswith("_dialogues.json")
        )

    return _run_pipeline_for_dialogue_files(dialogue_files, config_path)


def _run_pipeline_for_dialogue_files(dialogue_files: List[str], config_path: str) -> dict:
    """对已收集的 dialogues JSON 文件逐个执行 pipeline。"""
    if not dialogue_files:
        logger.warning("未找到任何 _dialogues.json 文件")
        return {}

    results = {}
    for dialogue_file in dialogue_files:
        try:
            with open(dialogue_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            file_user_id = data.get("user_id", "default")
            file_profile = data.get("profile", "")
            sessions = _sessions_from_json(data)

            if not sessions:
                logger.warning(f"文件 [{os.path.basename(dialogue_file)}] 无会话数据，跳过")
                continue

            logger.info(f"处理文件: {os.path.basename(dialogue_file)} "
                        f"(user={file_user_id}, profile={file_profile}, "
                        f"sessions={len(sessions)})")

            # 先完成“对话结构化 → 摘要生成 → 中间文件保存”，再进入分类。
            summary_llm = LLMClient.get_instance(config_path)
            _prepare_dialogue_file_summaries(
                data, sessions, dialogue_file, summary_llm
            )

            pending = run_pipeline(file_user_id, file_profile, sessions, config_path)
            # 分类结果保存到 data_cache/，不修改源文件
            _save_classified_acts(file_user_id, file_profile, sessions, config_path)
            results[file_profile or os.path.basename(dialogue_file)] = pending

        except Exception as e:
            logger.error(f"处理文件 [{dialogue_file}] 失败: {e}", exc_info=True)
            results[os.path.basename(dialogue_file)] = None

    return results
