#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 ~/.claude/projects/ 下的 JSONL 会话记录转换为流水线可用的对话格式。

源格式：逐行 JSONL 事件流（包含 user/assistant/attachment/snapshot 等事件）
目标格式：按 session 分组的交互轮次（turn）结构，每条 user 消息与上一条 assistant
          回复配成一轮。

用法:
    python jsonl_to_dialogues.py <input_dir_or_file> [options]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple


SCRIPT_DIR = Path(__file__).parent.resolve()
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "dialogues"


def is_real_user_message(event: dict) -> bool:
    """判断是否为真正的用户输入消息（排除 tool_result、meta、skill 注入等）。"""
    if event.get("type") != "user":
        return False
    if event.get("isMeta"):
        return False
    if "promptId" not in event:
        return False
    msg = event.get("message", {})
    if msg.get("role") != "user":
        return False
    content = msg.get("content", [])
    if isinstance(content, str):
        return bool(content.strip())
    if not isinstance(content, list):
        return False
    has_text = any(
        isinstance(block, dict) and block.get("type") == "text"
        for block in content
    )
    if not has_text:
        return False
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            if block.get("text", "").startswith("Base directory for this skill:"):
                return False
    return True


def is_assistant_text_message(event: dict) -> bool:
    """判断是否为有文本输出的 assistant 消息。"""
    if event.get("type") != "assistant":
        return False
    msg = event.get("message", {})
    if msg.get("role") != "assistant":
        return False
    content = msg.get("content", [])
    if not isinstance(content, list):
        return False
    return any(
        isinstance(block, dict) and block.get("type") == "text"
        for block in content
    )


def extract_text_content(event: dict) -> str:
    """从消息事件中提取所有 text 类型的内容，拼接为一个字符串。"""
    msg = event.get("message", {})
    content = msg.get("content", [])
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    texts = []
    for block in content:
        if isinstance(block, str):
            texts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            t = block.get("text", "")
            if t:
                texts.append(t)
    return "\n".join(texts)


def detect_profile(events: List[dict]) -> Optional[str]:
    """从事件中检测第一个被 Read 的 Profile 文件名称。"""
    for event in events:
        if event.get("type") != "assistant":
            continue
        for block in event.get("message", {}).get("content", []):
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use" and block.get("name") == "Read":
                fp = block.get("input", {}).get("file_path", "")
                if "profiles" in fp and fp.endswith("_profile.md"):
                    stem = Path(fp).stem
                    if stem.endswith("_profile"):
                        return stem[:-len("_profile")]
                    return stem
    return None


def detect_skills(events: List[dict]) -> List[str]:
    """从事件中检测所有使用到的 Skill（去重，保持首次出现顺序）。"""
    found = []

    def add(skill_name: str):
        if skill_name and skill_name not in found:
            found.append(skill_name)

    # 来源 1: Skill 工具调用
    for event in events:
        if event.get("type") != "assistant":
            continue
        for block in event.get("message", {}).get("content", []):
            if isinstance(block, str):
                continue
            if block.get("type") == "tool_use" and block.get("name") == "Skill":
                add(block.get("input", {}).get("skill", ""))

    # 来源 2: skill-definitions 目录下 _skill.md 文件的 Read 调用
    for event in events:
        if event.get("type") != "assistant":
            continue
        for block in event.get("message", {}).get("content", []):
            if isinstance(block, str):
                continue
            if block.get("type") == "tool_use" and block.get("name") == "Read":
                fp = block.get("input", {}).get("file_path", "")
                if "skill-definitions" in fp and fp.endswith("_skill.md"):
                    stem = Path(fp).stem
                    if stem.endswith("_skill"):
                        add(stem[:-len("_skill")])
                    else:
                        add(stem)

    return found


def find_profile_boundaries(events: List[dict]) -> List[Tuple[str, int]]:
    """
    扫描事件列表，找到 Profile 切换边界。

    1. 找到所有 Profile 文件的 Read 调用
    2. 合并去重：同位置 + 同名去重；preamble 批量 Read 按间距 ≤10 分组合并
    3. 从每个 Read 调用向前找最近的 user 消息作为分段起点
       （跳过 ≤4 字的追问回复如"没有""好的"）

    返回 [(profile_name, split_start_index), ...]。
    """
    # Step 1: 找到所有 profile Read 事件
    profile_signals = []
    for i, event in enumerate(events):
        if event.get("type") != "assistant":
            continue
        for block in event.get("message", {}).get("content", []):
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use" and block.get("name") == "Read":
                fp = block.get("input", {}).get("file_path", "")
                if "profiles" in fp and fp.endswith("_profile.md"):
                    stem = Path(fp).stem
                    if stem.endswith("_profile"):
                        pname = stem[:-len("_profile")]
                    else:
                        pname = stem
                    profile_signals.append((i, pname))
                    break

    if not profile_signals:
        return []

    # Step 2: 连续同名去重
    merged = []
    for idx, pname in profile_signals:
        if merged and merged[-1][1] == pname:
            continue
        merged.append((idx, pname))

    # Step 2b: 相近位置（≤10 事件）的批量 Read 去重
    deduped = []
    j = 0
    while j < len(merged):
        k = j + 1
        while k < len(merged) and (merged[k][0] - merged[k-1][0]) <= 10:
            k += 1
        group = merged[j:k]
        if len(group) > 2 and group[0][0] < 30 and k < len(merged):
            # preamble 批量 Read：保留与下一个信号同名的
            next_name = merged[k][1]
            for idx, pname in group:
                if pname == next_name:
                    deduped.append((idx, pname))
                    break
        else:
            deduped.append(group[-1])
        j = k

    # Step 3: 从每个 Read 向前找最近的 user message
    # 跳过 ≤4 字的追问回复（"没有""好的"等）
    _SKIP_REPLIES = {"没有", "好", "好的", "是的", "可以", "是", "不要", "不", "不用", "需要", "对"}
    boundaries = []
    for read_idx, pname in deduped:
        split_idx = read_idx
        for i in range(read_idx - 1, -1, -1):
            if is_real_user_message(events[i]):
                text = extract_text_content(events[i]).strip()
                split_idx = i
                if len(text) <= 4 and text in _SKIP_REPLIES:
                    continue
                break
        boundaries.append((pname, split_idx))

    return boundaries


def build_turns(events: List[dict]) -> List[dict]:
    """
    从原始事件列表构建交互轮次。每条 user 消息与上一条 assistant 消息配成一轮。
    首轮 assistant_context 为空字符串。
    """
    raw_messages = []
    for event in events:
        role = None
        if is_real_user_message(event):
            role = "user"
        elif is_assistant_text_message(event):
            role = "assistant"
        else:
            continue
        content = extract_text_content(event)
        if not content.strip():
            continue
        raw_messages.append({"role": role, "content": content})

    turns = []
    last_assistant = ""
    turn_seq = 0
    for msg in raw_messages:
        if msg["role"] == "assistant":
            last_assistant = msg["content"]
        elif msg["role"] == "user":
            turn_seq += 1
            turns.append({
                "turn_id": f"T{turn_seq:03d}",
                "dialogue_acts": [],
                "user_message": msg["content"],
                "assistant_context": last_assistant,
                "previous_turns_summary": [],
            })
    return turns


def parse_jsonl(file_path: str) -> List[dict]:
    """解析一个 JSONL 文件，返回事件列表。"""
    events = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"  警告: {file_path} 中存在无法解析的行，已跳过", file=sys.stderr)
    return events


def process_session(session_id: str, events: List[dict]) -> Optional[dict]:
    """处理一个 segment 的事件，返回 session 结构。无有效消息时返回 None。"""
    turns = build_turns(events)
    if not turns:
        return None
    return OrderedDict([
        ("session_id", session_id),
        ("profile_used", detect_profile(events) or "unknown"),
        ("skill_used", detect_skills(events)),
        ("turns", turns),
    ])


def run_conversion(
    input_dir: str = None,
    output_dir: str = None,
    user_id: str = "default",
    session_prefix: str = "S",
    min_turns: int = 2,
) -> str:
    """
    将 JSONL 原始对话转换为 dialogues/*.json。

    参数:
        input_dir: JSONL 文件所在目录（默认: ../原始对话/）
        output_dir: 输出目录（默认: code/dialogues/）
        user_id: 用户标识
        session_prefix: session_id 前缀
        min_turns: 最少轮次的 session 才会被保留

    返回:
        output_dir 的路径
    """
    input_path = Path(input_dir) if input_dir else (SCRIPT_DIR.parent / "原始对话").resolve()
    if not input_dir:
        print(f"未指定输入，使用默认目录: {input_path}")

    if not input_path.exists():
        print(f"错误: 输入路径 {input_path} 不存在", file=sys.stderr)
        return ""

    if input_path.is_file():
        jsonl_files = [input_path]
    elif input_path.is_dir():
        jsonl_files = sorted(input_path.glob("*.jsonl"))
        if not jsonl_files:
            print(f"错误: 目录 {input_path} 中没有找到 .jsonl 文件", file=sys.stderr)
            return ""
    else:
        print(f"错误: 输入路径 {input_path} 不存在", file=sys.stderr)
        return ""

    jsonl_files = [f for f in jsonl_files
                   if not any(p in str(f.parent) for p in ["subagents", "workflows"])]

    print(f"找到 {len(jsonl_files)} 个 JSONL 文件")
    print(f"用户标识: {user_id}")

    sessions = []
    session_counter = 0
    skipped = 0

    for jsonl_file in jsonl_files:
        events = parse_jsonl(str(jsonl_file))
        if not events:
            skipped += 1
            continue

        boundaries = find_profile_boundaries(events)

        if boundaries:
            print(f"\n处理: {jsonl_file.name} (检测到 {len(boundaries)} 个 Profile 切换)")
            print(f"  总事件数: {len(events)}")

            for idx, (pname, start) in enumerate(boundaries):
                end = boundaries[idx + 1][1] if idx + 1 < len(boundaries) else len(events)
                session_counter += 1
                session_id = f"{session_prefix}{session_counter:03d}"
                session = process_session(session_id, events[start:end])
                if session:
                    session["profile_used"] = pname
                    turn_count = len(session["turns"])
                    print(f"  [{session_id}] {pname}: 事件 {start}-{end}, {turn_count} 轮")
                    sessions.append(session)
                else:
                    print(f"  [{session_id}] {pname}: 跳过（无有效消息）")
                    skipped += 1
                    session_counter -= 1
        else:
            session_counter += 1
            session_id = f"{session_prefix}{session_counter:03d}"
            print(f"\n处理: {jsonl_file.name} → {session_id}")
            print(f"  事件数: {len(events)}")
            session = process_session(session_id, events)
            if session:
                turn_count = len(session["turns"])
                print(f"  检测到 Profile: {session.get('profile_used', 'unknown')}")
                print(f"  有效轮次: {turn_count}")
                sessions.append(session)
            else:
                print(f"  跳过（无有效消息）")
                skipped += 1
                session_counter -= 1

    sessions = [s for s in sessions if len(s["turns"]) >= min_turns]
    if not sessions:
        print("\n没有有效的会话，无需输出。")
        return ""

    profile_groups: Dict[str, List[dict]] = {}
    for s in sessions:
        profile_groups.setdefault(s.get("profile_used", "unknown"), []).append(s)

    out_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    total_files = 0
    total_sessions = 0
    for profile_name, profile_sessions in sorted(profile_groups.items()):
        cleaned = []
        for s in profile_sessions:
            s_clean = OrderedDict(s)
            s_clean.pop("profile_used", None)
            cleaned.append(s_clean)
        output = OrderedDict([
            ("user_id", user_id),
            ("profile", profile_name),
            ("sessions", cleaned),
        ])
        output_path = out_dir / f"{profile_name}_dialogues.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        total_files += 1
        total_sessions += len(profile_sessions)
        print(f"  → {output_path.name}  ({len(profile_sessions)} 个会话)")

    print(f"\n{'='*50}")
    print(f"转换完成!")
    print(f"  输入文件: {len(jsonl_files)} 个")
    print(f"  有效会话: {total_sessions} 个")
    for profile_name in sorted(profile_groups):
        print(f"    - {profile_name}_dialogues.json")

    return str(out_dir)


def main():
    parser = argparse.ArgumentParser(
        description="将 Claude JSONL 会话记录转换为 turn 格式的对话文件"
    )
    parser.add_argument("input", nargs="?", default=None,
                        help="JSONL 文件路径或目录（默认: ../原始对话/）")
    parser.add_argument("--user-id", "-u", default=None,
                        help="用户标识（默认: default）")
    parser.add_argument("--output", "-o", default=None,
                        help="输出目录（默认: code/dialogues/）")
    parser.add_argument("--session-prefix", "-p", default="S",
                        help="session_id 前缀（默认: S）")
    parser.add_argument("--min-turns", type=int, default=2,
                        help="最少轮次的 session 才会被保留（默认: 2）")
    args = parser.parse_args()

    run_conversion(
        input_dir=args.input,
        output_dir=args.output,
        user_id=args.user_id or "default",
        session_prefix=args.session_prefix,
        min_turns=args.min_turns,
    )


if __name__ == "__main__":
    main()
