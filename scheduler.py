"""
需求4 —— 每日批处理调度器

扫描对话日志目录，对每个 profile 文件执行完整的 Profile 挖掘流水线。
可通过系统定时任务（cron / Windows Task Scheduler）或手动触发。
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import List

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("Scheduler")


def scan_dialogue_files(dialogue_dir: str) -> List[str]:
    """扫描对话日志目录，返回所有 *_dialogues.json 文件路径。"""
    if not os.path.exists(dialogue_dir):
        logger.warning(f"对话日志目录不存在: {dialogue_dir}")
        return []

    return sorted(
        os.path.join(dialogue_dir, f)
        for f in os.listdir(dialogue_dir)
        if f.endswith("_dialogues.json")
    )


def run_daily_batch(
    dialogue_dir: str = None,
    config_path: str = None,
) -> dict:
    """
    执行每日批处理：
    1. 扫描对话日志目录，发现所有 profile 文件
    2. 对每个文件执行流水线
    3. 返回处理结果汇总

    返回: {"total": int, "processed": int, "notifications_generated": int, "errors": List[str]}
    """
    if config_path is None:
        config_path = str(Path(__file__).parent / "config" / "settings.yaml")

    from core.llm_client import LLMClient
    llm = LLMClient.get_instance(config_path)
    storage = llm.get_storage_config()

    if dialogue_dir is None:
        dialogue_dir = storage.get("dialogue_dir", "./dialogues")

    logger.info(f"========== 每日批处理启动 ==========")
    logger.info(f"对话日志目录: {dialogue_dir}")

    dialogue_files = scan_dialogue_files(dialogue_dir)
    logger.info(f"发现 {len(dialogue_files)} 个对话日志文件: "
                f"{[os.path.basename(f) for f in dialogue_files]}")

    result = {
        "total": len(dialogue_files),
        "processed": 0,
        "notifications_generated": 0,
        "errors": [],
    }

    from pipeline import run_pipeline, _sessions_from_json

    for dialogue_file in dialogue_files:
        try:
            with open(dialogue_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            file_user_id = data.get("user_id", "default")
            file_profile = data.get("profile", "")
            sessions = _sessions_from_json(data)

            if not sessions:
                logger.info(f"文件 [{os.path.basename(dialogue_file)}] 无会话数据，跳过")
                continue

            logger.info(
                f"处理: {os.path.basename(dialogue_file)} "
                f"(profile={file_profile}, sessions={len(sessions)})"
            )

            pending_file = run_pipeline(file_user_id, file_profile, sessions, config_path)
            result["processed"] += 1
            if pending_file:
                result["notifications_generated"] += 1

        except Exception as e:
            msg = f"文件 [{os.path.basename(dialogue_file)}] 处理失败: {e}"
            logger.error(msg, exc_info=True)
            result["errors"].append(msg)

    logger.info(f"========== 每日批处理完成: {result} ==========")

    # 保存批处理结果
    data_dir = storage.get("data_dir", "./data_cache")
    os.makedirs(data_dir, exist_ok=True)
    result_file = os.path.join(data_dir, f"batch_result_{datetime.now().strftime('%Y%m%d')}.json")
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return result
