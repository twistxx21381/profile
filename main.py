"""
需求4 —— 业务场景配置层(SoP) 框架入口

支持四种运行模式:
  1. profile <name>  对指定 profile 执行流水线（如 profile meeting_notes）
  2. all             扫描 dialogues/ 目录，对所有 profile 执行流水线
  3. batch           每日批处理（等同于 all）
  4. reply <id>      用户回复确认提示，选择要记入 Profile 的特征
  5. testdata [profile] [dir]  直接读取构造好的 *_dialogues.json，不执行 JSONL 转换

对话记录文件命名规范: {profile_name}_dialogues.json
  例如: dialogues/meeting_notes_dialogues.json

使用示例:
  python main.py profile meeting_notes
  python main.py all
  python main.py batch
  python main.py reply default
  python main.py testdata
  python main.py testdata meeting_notes
  python main.py testdata meeting_notes ../data_test/generated_dialogues
"""

import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

# 将当前目录加入路径，确保模块可导入
sys.path.insert(0, str(Path(__file__).parent))


def cmd_profile(profile_name: str, config_path: str = None):
    """对指定 profile 执行流水线"""
    from pipeline import run_pipeline_from_files

    print(f"\n对 profile [{profile_name}] 执行流水线...\n")
    results = run_pipeline_from_files(
        profile_name_or_id=profile_name,
        config_path=config_path,
    )

    print("\n" + "=" * 60)
    for profile, pending in results.items():
        if pending:
            print(f"  [{profile}] 待确认文件: {pending}")
        else:
            print(f"  [{profile}] 未生成待确认通知")
    print("=" * 60 + "\n")


def cmd_all(config_path: str = None):
    """扫描目录，对所有 profile 执行流水线"""
    from pipeline import run_pipeline_from_files

    print("\n扫描 dialogues/ 目录，对所有 profile 执行流水线...\n")
    results = run_pipeline_from_files(config_path=config_path)

    print("\n" + "=" * 60)
    if results:
        for profile, pending in sorted(results.items()):
            status = "待确认" if pending else "无需确认"
            print(f"  [{profile}] → {status}")
    else:
        print("  未找到任何对话文件")
    print("=" * 60 + "\n")


def cmd_testdata(profile_name: str = None, dialogue_dir: str = None, config_path: str = None):
    """直接读取构造好的 dialogues JSON 执行流水线，不进行 JSONL 转换"""
    from pipeline import run_pipeline_from_dialogue_files

    target = profile_name or "全部 profile"
    source = dialogue_dir or "../data_test/generated_dialogues"
    print(f"\n读取测试数据 [{source}]，对 [{target}] 执行流水线（跳过 JSONL 转换）...\n")
    results = run_pipeline_from_dialogue_files(
        profile_name_or_id=profile_name,
        dialogue_dir=dialogue_dir,
        config_path=config_path,
    )

    print("\n" + "=" * 60)
    if results:
        for profile, pending in sorted(results.items()):
            status = "待确认" if pending else "无需确认"
            print(f"  [{profile}] → {status}")
    else:
        print("  未找到任何测试对话文件")
    print("=" * 60 + "\n")


def cmd_batch(config_path: str = None):
    """每日批处理（扫描所有 profile 文件）"""
    from scheduler import run_daily_batch

    print("\n执行每日批处理...\n")
    result = run_daily_batch(config_path=config_path)
    print(f"\n批处理结果: {json.dumps(result, ensure_ascii=False, indent=2)}")


def cmd_reply(user_id: str, config_path: str = None):
    """用户回复确认提示，选择要记入 Profile 的特征"""
    from core.llm_client import LLMClient
    from core.profile_manager import get_pending_notification, apply_user_reply

    llm = LLMClient.get_instance(config_path)

    # 先展示待确认通知
    notification_text = get_pending_notification(user_id, llm)
    if notification_text is None:
        print(f"用户 [{user_id}] 当前没有待确认的习惯记录。")
        return

    print("\n" + "=" * 60)
    print(notification_text)
    print("=" * 60 + "\n")

    # 交互式输入
    user_reply = input("请输入你的选择（数字序号 或 '都不要'）: ").strip()
    if not user_reply:
        print("未输入任何内容，已取消。")
        return

    response = apply_user_reply(user_id, user_reply, llm)
    print(f"\n助理: {response}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    config_path = str(Path(__file__).parent / "config" / "settings.yaml")
    command = sys.argv[1].lower()

    if command in ("profile", "user") and len(sys.argv) >= 3:
        cmd_profile(sys.argv[2], config_path)
    elif command in ("all", "batch"):
        # "all" 模式调用 pipeline 直接扫描；"batch" 走 scheduler（含结果持久化）
        if command == "batch":
            cmd_batch(config_path)
        else:
            cmd_all(config_path)
    elif command == "testdata":
        profile_name = sys.argv[2] if len(sys.argv) >= 3 else None
        dialogue_dir = sys.argv[3] if len(sys.argv) >= 4 else None
        cmd_testdata(profile_name, dialogue_dir, config_path)
    elif command == "reply" and len(sys.argv) >= 3:
        cmd_reply(sys.argv[2], config_path)
    else:
        print(f"未知命令: {command}")
        print(__doc__)


if __name__ == "__main__":
    main()
