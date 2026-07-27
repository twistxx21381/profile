from dataclasses import dataclass, field
from typing import List, Set


@dataclass
class DialogueTurn:
    """单个交互轮次：用户输入 + 上一条助手回复 + 行为分类（多标签）"""

    turn_id: str
    user_message: str
    assistant_context: str = ""  # 上一条 assistant 回复，首轮为空
    dialogue_acts: List[str] = field(default_factory=list)
    """行为分类标签列表，允许多标签：
       INITIATE | TASK_INPUT | PROVIDE_INFO | REFINE | CORRECT | CONTROL
       如 ["INITIATE", "REFINE"] 表示发起新请求同时带了细化要求。
       CONTROL 是排他型流程控制标签，通常不与其他标签组合。
    """
    segments: List[dict] = field(default_factory=list)
    """结构化分类片段：每项为 {text: 原文片段, acts: 六类标签列表}。"""
    previous_turns_summary: List[dict] = field(default_factory=list)
    summary: str = ""
    """当前轮次在助手回复已知时生成的通用摘要。"""
    """兼容旧数据的前文摘要字段；当前分类流程不再额外调用 LLM 填充。
    """


def _tag_str(acts: List[str]) -> str:
    """将多标签列表渲染为展示字符串，如 ["INITIATE","REFINE"] → "INITIATE+REFINE" """
    if not acts:
        return "UNKNOWN"
    return "+".join(acts)


@dataclass
class Session:
    """一次完整的对话会话"""

    session_id: str
    profile_used: str = ""
    skill_used: List[str] = field(default_factory=list)
    turns: List[DialogueTurn] = field(default_factory=list)

    def to_full_text(self) -> str:
        """生成完整对话文本（兼容旧接口）"""
        lines = []
        for t in self.turns:
            if t.assistant_context:
                lines.append(f"assistant: {t.assistant_context}")
            lines.append(f"user: {t.user_message}")
        return "\n".join(lines)

    def to_act_text(self, acts_filter: Set[str] = None) -> str:
        """
        按行为分类筛选后生成文本，用于分组的特征提取。
        acts_filter: {"INITIATE", "REFINE"} 等形式。
        只要轮次的标签列表中包含任一指定 act 即选中。
        None = 返回所有轮次。
        """
        filtered = self.turns
        if acts_filter is not None:
            filtered = [
                t for t in self.turns
                if any(act in acts_filter for act in t.dialogue_acts)
            ]
        lines = []
        for t in filtered:
            tag = _tag_str(t.dialogue_acts)
            if t.assistant_context:
                lines.append(f"[{tag}] assistant: {t.assistant_context}")
            lines.append(f"[{tag}] user: {t.user_message}")
        return "\n".join(lines)

    def stat_summary(self) -> dict:
        """
        返回会话级统计数据，用于异常偏离识别。
        多标签轮次：每条标签各自计数一次。
        """
        total = len(self.turns)
        act_counts = {}
        for t in self.turns:
            labels = t.dialogue_acts or ["UNKNOWN"]
            for act in labels:
                act_counts[act] = act_counts.get(act, 0) + 1
        return {
            "session_id": self.session_id,
            "total_turns": total,
            "act_counts": act_counts,
        }
