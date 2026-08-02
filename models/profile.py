from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Optional


@dataclass
class FeatureItem:
    """单条行为特征"""
    description: str
    evidence: str
    segment_id: str = ""
    session_id: str = ""
    turn_id: str = ""
    source_sessions: List[str] = field(default_factory=list)


@dataclass
class AbnormalDeviation:
    """异常偏离（带条件的例外习惯）"""
    condition: str
    description: str
    evidence: str


@dataclass
class ExtractedFeatures:
    """从对话中提取的四类行为特征"""
    repeat_patterns: List[FeatureItem] = field(default_factory=list)
    corrections: List[FeatureItem] = field(default_factory=list)
    stable_selections: List[FeatureItem] = field(default_factory=list)
    abnormal_deviations: List[AbnormalDeviation] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not any([
            self.repeat_patterns,
            self.corrections,
            self.stable_selections,
            self.abnormal_deviations,
        ])

    def all_items(self):
        """遍历所有特征项，返回 (feature_type, item) 元组"""
        for item in self.repeat_patterns:
            yield "repeat_patterns", item
        for item in self.corrections:
            yield "corrections", item
        for item in self.stable_selections:
            yield "stable_selections", item
        for item in self.abnormal_deviations:
            yield "abnormal_deviations", item


@dataclass
class ProfileDimensions:
    """Profile 的七大维度（与 ~/.claude/CLAUDE.md 定义一致）"""
    applicable_scenario: str = ""
    skill_dependencies: str = ""
    goal_criteria: str = ""
    process_orchestration: str = ""
    collaboration_standards: str = ""
    knowledge_presets: str = ""
    delivery_standards: str = ""

    def to_markdown(self, profile_name: str) -> str:
        """将维度输出为 Markdown 格式的 Profile 便签"""
        lines = [f"# {profile_name} Profile\n"]
        field_names = {
            "applicable_scenario": "适用场景",
            "skill_dependencies": "技能依赖",
            "goal_criteria": "目标标准",
            "process_orchestration": "流程编排",
            "collaboration_standards": "协作规范",
            "knowledge_presets": "知识预设",
            "delivery_standards": "交付规范",
        }
        for key, label in field_names.items():
            value = getattr(self, key, "")
            if value:
                lines.append(f"## {label}\n\n{value}\n")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "applicable_scenario": self.applicable_scenario,
            "skill_dependencies": self.skill_dependencies,
            "goal_criteria": self.goal_criteria,
            "process_orchestration": self.process_orchestration,
            "collaboration_standards": self.collaboration_standards,
            "knowledge_presets": self.knowledge_presets,
            "delivery_standards": self.delivery_standards,
        }


@dataclass
class EvidenceTurn:
    """结构化证据轮次引用 — 从实际 Session 数据解析，非 LLM 生成"""
    session_id: str
    turn_id: str
    dialogue_act: str       # "INITIATE" / "REFINE" / "INITIATE+REFINE"
    user_message: str
    segment_id: str = ""

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "segment_id": self.segment_id,
            "dialogue_act": self.dialogue_act,
            "user_message": self.user_message,
        }


@dataclass
class CandidateRule:
    """单条候选规则 — 维度映射器的新输出原子"""
    profile_id: str
    target_dimension: str    # EIGHT_DIMENSIONS key (含 scene_memory)
    candidate_rule: str      # 自然语言规则描述
    evidence: List["EvidenceTurn"] = field(default_factory=list)
    need_user_confirmation: bool = True
    parent_profile_id: str = ""         # 非空→子Profile创建（异常偏离来源）
    sub_profile_name: str = ""          # 建议创建的子 Profile 名称
    sub_profile_condition: str = ""     # 触发子Profile的条件描述
    memory_field: str = ""              # 场景记忆 YAML 键名（scene_memory 维度专用）
    skill_key: str = ""                  # 技能依赖候选对应的 Skill key
    write_status: str = "new"            # new | conflict；重复规则不会进入候选
    conflict_with: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {
            "profile_id": self.profile_id,
            "target_dimension": self.target_dimension,
            "candidate_rule": self.candidate_rule,
            "evidence": [e.to_dict() for e in self.evidence],
            "need_user_confirmation": self.need_user_confirmation,
        }
        if self.parent_profile_id:
            d["parent_profile_id"] = self.parent_profile_id
        if self.sub_profile_name:
            d["sub_profile_name"] = self.sub_profile_name
        if self.sub_profile_condition:
            d["sub_profile_condition"] = self.sub_profile_condition
        if self.memory_field:
            d["memory_field"] = self.memory_field
        if self.skill_key:
            d["skill_key"] = self.skill_key
        if self.write_status != "new":
            d["write_status"] = self.write_status
        if self.conflict_with:
            d["conflict_with"] = self.conflict_with
        return d


@dataclass
class DraftProfile:
    """一个业务场景的 Profile 草稿，包含原始特征和映射后的维度"""
    profile: str
    profile_name: str
    raw_features: ExtractedFeatures
    mapped_dimensions: Optional[ProfileDimensions] = None   # deprecated — 保留兼容
    feature_dim_map: Dict[str, str] = field(default_factory=dict)
    """每条特征 description → 所属 dimension_key 的映射（deprecated）"""
    candidate_rules: List["CandidateRule"] = field(default_factory=list)
    """NEW: 维度映射器产出的候选规则列表，替代 mapped_dimensions 作为阶段4主输出"""


@dataclass
class NotificationOption:
    """确认提示中的单个可选项"""
    id: int
    profile: str
    description: str
    evidence: str
    target_dimension: str = ""       # NEW: 该规则归属的维度 key
    rule_index: int = 0              # NEW: 在 candidate_rules 中的索引


@dataclass
class NotificationData:
    """发送给用户的轻量确认提示"""
    greeting: str
    options: List[NotificationOption]
    closing: str

    def to_text(self) -> str:
        lines = [self.greeting]
        for opt in self.options:
            lines.append(f"{opt.id}. {opt.profile}时 {opt.description} ({opt.evidence})")
        lines.append(self.closing)
        return "\n".join(lines)


@dataclass
class TrackedFeature:
    """跨 Session 持久化的特征注册项。"""
    feature_id: str
    description: str
    source_type: str = ""
    source_sessions: List[str] = field(default_factory=list)
    occurrence_count: int = 0
    first_seen: str = ""
    last_seen: str = ""
    mapped_dimension: str = ""
    cross_session_confirmed: bool = False

    def to_dict(self) -> dict:
        return {
            "feature_id": self.feature_id,
            "description": self.description,
            "source_type": self.source_type,
            "source_sessions": self.source_sessions,
            "occurrence_count": self.occurrence_count,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "mapped_dimension": self.mapped_dimension,
            "cross_session_confirmed": self.cross_session_confirmed,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TrackedFeature":
        return cls(
            feature_id=data.get("feature_id", ""),
            description=data.get("description", ""),
            source_type=data.get("source_type", ""),
            source_sessions=data.get("source_sessions", []),
            occurrence_count=data.get("occurrence_count", 0),
            first_seen=data.get("first_seen", ""),
            last_seen=data.get("last_seen", ""),
            mapped_dimension=data.get("mapped_dimension", ""),
            cross_session_confirmed=data.get("cross_session_confirmed", False),
        )
