#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 agent-profile 导出的原始会话记录转换为流水线可用的对话格式。

源格式：agent-profile chat_messages / 会话历史导出的 JSONL 或 JSON
目标格式：按 session 分组的交互轮次（turn）结构，每条 user 消息与上一条 assistant
          回复配成一轮。

用法:
    python jsonl_to_dialogues.py <input_dir_or_file> [options]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple


SCRIPT_DIR = Path(__file__).parent.resolve()
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "dialogues"


def _message(event: dict) -> dict:
    msg = event.get("message")
    return msg if isinstance(msg, dict) else event


def _role(event: dict) -> str:
    msg = _message(event)
    role = msg.get("role") or event.get("role") or event.get("type") or ""
    return str(role)


def _metadata(event: dict) -> dict:
    for key in ("extra_metadata", "metadata"):
        value = event.get(key)
        if isinstance(value, dict):
            return value
    msg = event.get("message")
    if isinstance(msg, dict):
        for key in ("extra_metadata", "metadata"):
            value = msg.get(key)
            if isinstance(value, dict):
                return value
    return {}


def _raw_content(event: dict) -> Any:
    msg = _message(event)
    return msg.get("content", event.get("content", ""))


def _iter_blocks(event: dict) -> list[Any]:
    content = _raw_content(event)
    if isinstance(content, list):
        return content
    return [content]


def _extract_content_text(event: dict) -> str:
    content = _raw_content(event)
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""

    texts = []
    for block in content:
        if isinstance(block, str):
            texts.append(block)
        elif isinstance(block, dict):
            if block.get("type") in {"text", "thinking"}:
                text = block.get("text") or block.get("content") or ""
                if text:
                    texts.append(str(text))
    return "\n".join(texts)


def _llm_context_content(event: dict) -> str:
    """Mirror agent-profile get_message_content_for_llm for exported records."""
    metadata = _metadata(event)
    context = metadata.get("llm_context_content")
    if isinstance(context, str) and context.strip():
        return context

    summary = metadata.get("summary")
    if isinstance(summary, str) and summary.strip():
        original_length = metadata.get("original_length")
        try:
            original_len = int(original_length or len(_extract_content_text(event)))
        except (TypeError, ValueError):
            original_len = len(_extract_content_text(event))
        return (
            "[系统提示：用户发送了一条超长输入。为避免超过模型上下文窗口，"
            "系统已将原文分块压缩为以下摘要。请把该摘要视为用户原始输入的内容，"
            "不要要求用户重复粘贴原文。]\n\n"
            f"原文长度：{original_len} 字符\n\n"
            f"{summary}"
        )

    return _extract_content_text(event)


def _loads_json_dict(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            data = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return data if isinstance(data, dict) else {}
    return {}


def _tool_call_data(event: dict) -> dict:
    data = _loads_json_dict(_raw_content(event))
    if data:
        return data
    msg = _message(event)
    return {
        "name": event.get("toolName") or event.get("tool_name") or msg.get("toolName") or msg.get("tool_name"),
        "args": event.get("toolArgs") or event.get("tool_args") or msg.get("toolArgs") or msg.get("tool_args"),
        "status": event.get("toolStatus") or event.get("tool_status") or msg.get("toolStatus") or msg.get("tool_status"),
        "result": event.get("toolResult") or event.get("tool_result") or msg.get("toolResult") or msg.get("tool_result"),
        "direct_display": event.get("directDisplay") or event.get("direct_display") or msg.get("directDisplay") or msg.get("direct_display"),
    }


def _compact_json(value: Any, max_chars: int = 1200) -> str:
    if value in (None, ""):
        return ""
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= max_chars else text[:max_chars] + "...[truncated]"


def _tool_call_context(event: dict) -> str:
    data = _tool_call_data(event)
    name = str(data.get("name") or "").strip()
    if not name:
        return _extract_content_text(event)

    parts = [f"工具调用: {name}"]
    args = _compact_json(data.get("args"))
    if args:
        parts.append(f"参数: {args}")
    status = data.get("status")
    if status:
        parts.append(f"状态: {status}")
    result = _compact_json(data.get("result"), max_chars=1500)
    if result:
        parts.append(f"结果: {result}")
    display = data.get("direct_display")
    if isinstance(display, dict) and display.get("content"):
        parts.append(f"展示内容: {_compact_json(display.get('content'), max_chars=1500)}")
    return "\n".join(parts)


def _profile_signal(event: dict) -> Optional[str]:
    for key in ("profile_name", "profile"):
        value = event.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    metadata = _metadata(event)
    notice = metadata.get("profile_notice")
    if isinstance(notice, dict):
        name = notice.get("profile_name") or notice.get("name") or notice.get("profile")
        if isinstance(name, str) and name.strip():
            return name.strip()

    direct_notice = event.get("profile_notice")
    if isinstance(direct_notice, dict):
        name = direct_notice.get("profile_name") or direct_notice.get("name") or direct_notice.get("profile")
        if isinstance(name, str) and name.strip():
            return name.strip()
    return None


def is_real_user_message(event: dict) -> bool:
    """判断是否为 agent-profile 中真正的用户输入消息。"""
    if event.get("isMeta"):
        return False
    if _role(event) != "user":
        return False

    text = _llm_context_content(event).strip()
    if not text:
        return False
    for block in _iter_blocks(event):
        if isinstance(block, dict) and block.get("type") == "text":
            if block.get("text", "").startswith("Base directory for this skill:"):
                return False
    return True


def is_assistant_text_message(event: dict) -> bool:
    """判断是否为有文本输出的 assistant 消息。"""
    if _role(event) != "assistant":
        return False
    return bool(_llm_context_content(event).strip())


def is_tool_call_message(event: dict) -> bool:
    """判断是否为 agent-profile 持久化的 tool_call 消息。"""
    return _role(event) == "tool_call" and bool(_tool_call_context(event).strip())


def extract_text_content(event: dict) -> str:
    """从消息事件中提取所有 text 类型的内容，拼接为一个字符串。"""
    return _llm_context_content(event)


def detect_profile(events: List[dict]) -> Optional[str]:
    """从 agent-profile 事件中检测第一个 profile 名称。"""
    for event in events:
        profile = _profile_signal(event)
        if profile:
            return profile
    return None


def detect_skills(events: List[dict]) -> List[str]:
    """从事件中检测所有使用到的 Skill（去重，保持首次出现顺序）。"""
    found = []

    def add(skill_name: str):
        if skill_name and skill_name not in found:
            found.append(skill_name)

    # 来源 1: agent-profile Profile Gate 审计/通知里记录的 skill_keys
    for event in events:
        metadata = _metadata(event)
        candidates = []
        notice = metadata.get("profile_notice")
        if isinstance(notice, dict):
            candidates.append(notice.get("skill_keys"))
            candidates.append(notice.get("selected_skill_keys"))
        candidates.append(event.get("skill_keys"))
        candidates.append(event.get("selected_skill_keys"))
        for value in candidates:
            if isinstance(value, list):
                for skill in value:
                    add(str(skill))
            elif isinstance(value, str):
                add(value)

    # 来源 2: agent-profile tool_call 中可能携带的 skill 字段
    for event in events:
        if not is_tool_call_message(event):
            continue
        data = _tool_call_data(event)
        for value in (data.get("skill"), data.get("skill_key"), data.get("skill_name")):
            if isinstance(value, str):
                add(value)
        args = data.get("args")
        if isinstance(args, dict):
            for key in ("skill", "skill_key", "skill_name"):
                value = args.get(key)
                if isinstance(value, str):
                    add(value)

    return found


def detect_system_session_id(events: List[dict]) -> Optional[str]:
    """Read the stable session identifier supplied by the upstream system."""
    keys = (
        "session_id", "sessionId", "conversation_id", "conversationId",
        "conversation_uuid", "conversationUuid", "chat_id", "chatId",
    )
    for event in events:
        containers = [event, _metadata(event)]
        message = event.get("message")
        if isinstance(message, dict):
            containers.extend([message, _metadata(message)])
        for container in containers:
            for key in keys:
                value = container.get(key) if isinstance(container, dict) else None
                if isinstance(value, (str, int)) and str(value).strip():
                    return str(value).strip()
    return None


def stable_source_session_id(
    conversation_file: Path,
    events: List[dict],
    segment_index: int = 0,
) -> str:
    """Return a stable ID, preferring the upstream system's session ID."""
    system_id = detect_system_session_id(events)
    if system_id:
        base = system_id
    else:
        digest = hashlib.sha256(
            f"{conversation_file.resolve()}|{len(events)}".encode("utf-8")
        ).hexdigest()[:16]
        base = f"{conversation_file.stem}-{digest}"
    return base if segment_index == 0 else f"{base}:profile-{segment_index + 1}"


def find_profile_boundaries(events: List[dict]) -> List[Tuple[str, int]]:
    """
    扫描事件列表，找到 Profile 切换边界。

    1. 找到所有 agent-profile 的 profile_notice / profile_name 信号
    2. 合并去重：同位置 + 同名去重；批量 profile_notice 按间距 ≤10 分组合并
    3. 从每个 profile 信号向前找最近的 user 消息作为分段起点
       （跳过 ≤4 字的追问回复如"没有""好的"）

    返回 [(profile_name, split_start_index), ...]。
    """
    # Step 1: 找到所有 profile 信号
    profile_signals = []
    for i, event in enumerate(events):
        pname = _profile_signal(event)
        if pname:
            profile_signals.append((i, pname))

    if not profile_signals:
        return []

    # Step 2: 连续同名去重
    merged = []
    for idx, pname in profile_signals:
        if merged and merged[-1][1] == pname:
            continue
        merged.append((idx, pname))

    # Step 2b: 相近位置（≤10 事件）的批量 profile_notice 去重
    deduped = []
    j = 0
    while j < len(merged):
        k = j + 1
        while k < len(merged) and (merged[k][0] - merged[k-1][0]) <= 10:
            k += 1
        group = merged[j:k]
        if len(group) > 2 and group[0][0] < 30 and k < len(merged):
            # 批量 profile_notice：保留与下一个信号同名的
            next_name = merged[k][1]
            for idx, pname in group:
                if pname == next_name:
                    deduped.append((idx, pname))
                    break
        else:
            deduped.append(group[-1])
        j = k

    # Step 3: 从每个 profile 信号向前找最近的 user message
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
    从原始事件列表构建交互轮次。每条 user 消息与上一段 assistant/tool 上下文配成一轮。
    输出字段保持不变；assistant_context 内部按 agent-profile 历史处理保留 tool_call 摘要。
    """
    raw_messages = []
    for event in events:
        role = None
        if is_real_user_message(event):
            role = "user"
        elif is_assistant_text_message(event):
            role = "assistant"
        elif is_tool_call_message(event):
            role = "tool_call"
        else:
            continue
        content = _tool_call_context(event) if role == "tool_call" else extract_text_content(event)
        if not content.strip():
            continue
        raw_messages.append({"role": role, "content": content})

    turns = []
    assistant_context_parts = []
    turn_seq = 0
    for msg in raw_messages:
        if msg["role"] in {"assistant", "tool_call"}:
            assistant_context_parts.append(msg["content"])
            continue

        if msg["role"] == "user":
            turn_seq += 1
            turns.append({
                "turn_id": f"T{turn_seq:03d}",
                "dialogue_acts": [],
                "user_message": msg["content"],
                "assistant_context": "\n\n".join(assistant_context_parts).strip(),
                "previous_turns_summary": [],
            })
            assistant_context_parts = []
    return turns


def _events_from_json_value(value: Any) -> List[dict]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        for key in ("messages", "events", "chat_messages", "data"):
            nested = value.get(key)
            if isinstance(nested, list):
                return [item for item in nested if isinstance(item, dict)]
        return [value]
    return []


def parse_conversation_file(file_path: str) -> List[dict]:
    """解析 agent-profile 导出的 JSONL/JSON 文件，返回消息事件列表。"""
    path = Path(file_path)
    if path.suffix.lower() == ".json":
        try:
            with open(path, "r", encoding="utf-8") as f:
                return _events_from_json_value(json.load(f))
        except json.JSONDecodeError:
            print(f"  警告: {file_path} 不是合法 JSON，已跳过", file=sys.stderr)
            return []

    events = []
    with open(path, "r", encoding="utf-8") as f:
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
    将 agent-profile 原始对话转换为 dialogues/*.json。

    参数:
        input_dir: agent-profile JSONL/JSON 文件所在目录（默认: ../原始对话/）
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
        conversation_files = [input_path]
    elif input_path.is_dir():
        conversation_files = sorted([
            *input_path.glob("*.jsonl"),
            *input_path.glob("*.json"),
        ])
        if not conversation_files:
            print(f"错误: 目录 {input_path} 中没有找到 .jsonl/.json 文件", file=sys.stderr)
            return ""
    else:
        print(f"错误: 输入路径 {input_path} 不存在", file=sys.stderr)
        return ""

    conversation_files = [f for f in conversation_files
                          if not any(p in str(f.parent) for p in ["subagents", "workflows"])]

    print(f"找到 {len(conversation_files)} 个 agent-profile 对话文件")
    print(f"用户标识: {user_id}")

    sessions = []
    skipped = 0

    for conversation_file in conversation_files:
        events = parse_conversation_file(str(conversation_file))
        if not events:
            skipped += 1
            continue

        boundaries = find_profile_boundaries(events)

        if boundaries:
            print(f"\n处理: {conversation_file.name} (检测到 {len(boundaries)} 个 Profile 切换)")
            print(f"  总事件数: {len(events)}")

            for idx, (pname, start) in enumerate(boundaries):
                end = boundaries[idx + 1][1] if idx + 1 < len(boundaries) else len(events)
                session_id = stable_source_session_id(conversation_file, events, idx)
                session = process_session(session_id, events[start:end])
                if session:
                    session["profile_used"] = pname
                    turn_count = len(session["turns"])
                    print(f"  [{session_id}] {pname}: 事件 {start}-{end}, {turn_count} 轮")
                    sessions.append(session)
                else:
                    print(f"  [{session_id}] {pname}: 跳过（无有效消息）")
                    skipped += 1
        else:
            session_id = stable_source_session_id(conversation_file, events)
            print(f"\n处理: {conversation_file.name} → {session_id}")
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
    print(f"  输入文件: {len(conversation_files)} 个")
    print(f"  有效会话: {total_sessions} 个")
    for profile_name in sorted(profile_groups):
        print(f"    - {profile_name}_dialogues.json")

    return str(out_dir)


def main():
    parser = argparse.ArgumentParser(
        description="将 agent-profile 原始会话记录转换为 turn 格式的对话文件"
    )
    parser.add_argument("input", nargs="?", default=None,
                        help="agent-profile JSONL/JSON 文件路径或目录（默认: ../原始对话/）")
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
