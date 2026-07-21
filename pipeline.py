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
from core.unified_extractor import extract_atomic_candidates, register_candidates_to_tracker, save_candidates
from core.memory_extractor import run_memory_extraction
from core.evidence_verifier import verify_candidates, save_verification_results
from core.feature_relations import RelationGraph
from core.confidence_scorer import create_scorer_from_config
from core.dimension_mapper import run_dimension_mapper
from core.profile_incubator import incubate_sub_profile_candidates
from core.notification import run_notification
from models.dialogue import Session, DialogueTurn
from models.profile import AtomicCandidate, CandidateVerificationSummary, ConfidenceScore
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

    # ── 阶段1: 对话行为分类 ──
    logger.info("[阶段1/7] 对话行为分类...")
    profile_groups = run_classifier(user_id, profile_groups, llm)
    total_turns = sum(len(s.turns) for s in sessions)
    act_dist = {}
    for s in sessions:
        for t in s.turns:
            for act in (t.dialogue_acts or ["UNKNOWN"]):
                act_dist[act] = act_dist.get(act, 0) + 1
    logger.info(f"[阶段1/7] 完成: {total_turns} 个轮次, 分布: {act_dist}")

    # ── 阶段2: 统一提取（合并原特征提取 + 候选生成，一步输出原子候选）──
    logger.info("[阶段2/7] 统一提取...")
    storage = llm.get_storage_config()
    data_dir = storage.get("data_dir", "./data_cache")
    profiles_cfg = {s["id"]: s["name"] for s in llm.get_profiles()}

    draft_profiles = []
    for pname, p_sessions in profile_groups.items():
        display_name = profiles_cfg.get(pname, pname)

        # 2a: 从已分类 turns 直接生成原子候选
        atomic_candidates = extract_atomic_candidates(display_name, p_sessions, llm)
        save_candidates(atomic_candidates, display_name, data_dir)

        # 2b: 注册到 FeatureRegistry
        registry = register_candidates_to_tracker(
            atomic_candidates, display_name, data_dir, llm
        )

        # 2c: 创建 DraftProfile（raw_features 用空对象占位，统一提取后的候选存为临时属性）
        from models.profile import ExtractedFeatures, DraftProfile
        dp = DraftProfile(
            profile=pname,
            profile_name=display_name,
            raw_features=ExtractedFeatures(),
        )
        dp._atomic_candidates = atomic_candidates
        dp._feature_registry = registry
        draft_profiles.append(dp)

    total_atomic = sum(len(getattr(dp, '_atomic_candidates', [])) for dp in draft_profiles)
    logger.info(f"[阶段2/7] 完成，共 {total_atomic} 条原子候选")

    # ── 阶段3: Memory 候选提取 ──
    logger.info("[阶段3/7] Memory 候选提取（从 PROVIDE_INFO 轮次）...")
    memory_candidates = run_memory_extraction(user_id, profile_groups, llm)
    total_memory = sum(len(v) for v in memory_candidates.values())
    logger.info(f"[阶段3/7] 完成，共 {total_memory} 个候选")

    # ── 阶段4: 证据验证 ──
    logger.info("[阶段4/7] 证据验证...")
    for dp in draft_profiles:
        p_sessions = profile_groups.get(dp.profile, [])
        candidates = getattr(dp, '_atomic_candidates', [])
        dp._verification_summaries = verify_candidates(candidates, p_sessions, llm)
        save_verification_results(dp._verification_summaries, dp.profile_name, data_dir)

        passed = [s.candidate for s in dp._verification_summaries if s.passes_filter]
        dp._passed_atomic = passed
        logger.info(
            f"Profile [{dp.profile_name}]: "
            f"{len(passed)}/{len(candidates)} 候选通过验证"
        )
    logger.info("[阶段4/7] 完成")

    # ── 置信度评分 ──
    logger.info("[置信度] 计算特征置信度...")
    scorer = create_scorer_from_config(config_path)
    confidence_scores: Dict[str, ConfidenceScore] = {}
    for dp in draft_profiles:
        registry = getattr(dp, '_feature_registry', None)
        if registry is None:
            continue
        for tf in registry.features.values():
            verification = None
            for vs in getattr(dp, '_verification_summaries', []):
                if tf.description in vs.candidate.text or vs.candidate.text in tf.description:
                    verification = vs
                    break
            score = scorer.score(tf, verification)
            confidence_scores[tf.feature_id] = score
            tf.confidence_signals = score.signals
        registry.save()

        groups = scorer.classify_candidates(confidence_scores)
        dp._confidence_groups = groups
        logger.info(
            f"Profile [{dp.profile_name}] 置信度: "
            f"high={len(groups['high'])}, medium={len(groups['medium'])}, "
            f"low={len(groups['low'])}"
        )
    logger.info("[置信度] 完成")

    # ── 阶段5: 维度映射 ──
    logger.info("[阶段5/7] 维度映射...")
    draft_profiles = run_dimension_mapper(user_id, draft_profiles, profile_groups, memory_candidates, llm)
    logger.info("[阶段5/7] 完成")

    # ── 阶段5.5: 特征关系判定 ──
    logger.info("[阶段5.5/7] 特征关系判定...")
    for dp in draft_profiles:
        relation_graph = RelationGraph(dp.profile_name, data_dir)
        relation_graph.load()
        for rule in dp.candidate_rules:
            import hashlib as _hl
            fid = _hl.sha256(
                (dp.profile_name + rule.candidate_rule).encode("utf-8")
            ).hexdigest()[:12]
            relation_graph.add_feature(fid, rule.candidate_rule, dp.profile_name, rule.target_dimension)
            relations, actions = relation_graph.infer_relations(rule.candidate_rule, fid, llm)
            if actions:
                relation_graph.apply_recommended_actions(actions)
        relation_graph.save()
        logger.info(f"特征关系图统计: {relation_graph.stats()}")
    logger.info("[阶段5.5/7] 完成")

    # ── 阶段5.6: 子 Profile 孵化 ──
    logger.info("[阶段5.6/7] 子 Profile 孵化...")
    draft_profiles = incubate_sub_profile_candidates(user_id, draft_profiles, profile_groups, llm)
    logger.info("[阶段5.6/7] 完成")

    # ── 阶段6: 确认提示生成 ──
    logger.info("[阶段6/7] 确认提示生成...")
    pending_file = run_notification(user_id, draft_profiles, llm)
    if pending_file:
        logger.info(f"[阶段6/7] 完成，待确认文件: {pending_file}")
    else:
        logger.info("[阶段6/7] 无需生成确认提示")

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

            pending = run_pipeline(file_user_id, file_profile, sessions, config_path)
            # 分类结果保存到 data_cache/，不修改源文件
            _save_classified_acts(file_user_id, file_profile, sessions, config_path)
            results[file_profile or os.path.basename(dialogue_file)] = pending

        except Exception as e:
            logger.error(f"处理文件 [{dialogue_file}] 失败: {e}", exc_info=True)
            results[os.path.basename(dialogue_file)] = None

    return results
