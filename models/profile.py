from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Optional


@dataclass
class FeatureItem:
    """单条行为特征"""
    description: str
    evidence: str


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

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "turn_id": self.turn_id,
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


# ═══════════════════════════════════════════════════════════════
# Change 1: 跨 Session 特征追踪
# ═══════════════════════════════════════════════════════════════

@dataclass
class TrackedFeature:
    """跨 session 追踪的特征条目"""
    feature_id: str                          # 语义哈希或 UUID
    description: str                         # 特征描述文本
    source_type: str = ""                    # repeat_pattern | correction | stable_selection | memory
    source_sessions: List[str] = field(default_factory=list)  # 出现的 session ID 列表
    occurrence_count: int = 0                # 累计出现次数
    first_seen: str = ""                     # ISO 时间戳
    last_seen: str = ""                      # ISO 时间戳
    mapped_dimension: str = ""               # 映射到的 Profile 维度
    confidence_signals: dict = field(default_factory=dict)  # 多信号置信度分量
    cross_session_confirmed: bool = False    # 是否已被 ≥2 个 session 确认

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
            "confidence_signals": self.confidence_signals,
            "cross_session_confirmed": self.cross_session_confirmed,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TrackedFeature":
        return cls(
            feature_id=d.get("feature_id", ""),
            description=d.get("description", ""),
            source_type=d.get("source_type", ""),
            source_sessions=d.get("source_sessions", []),
            occurrence_count=d.get("occurrence_count", 0),
            first_seen=d.get("first_seen", ""),
            last_seen=d.get("last_seen", ""),
            mapped_dimension=d.get("mapped_dimension", ""),
            confidence_signals=d.get("confidence_signals", {}),
            cross_session_confirmed=d.get("cross_session_confirmed", False),
        )


# ═══════════════════════════════════════════════════════════════
# Change 3-A: 原子候选
# ═══════════════════════════════════════════════════════════════

@dataclass
class AtomicCandidate:
    """候选生成器产出的原子偏好候选"""
    candidate_id: str
    text: str                               # 原子规则文本
    source_type: str = ""                   # repeat_pattern | correction | stable_selection | memory
    source_sessions: List[str] = field(default_factory=list)
    source_feature_ids: List[str] = field(default_factory=list)  # 来源 TrackedFeature ID

    def to_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id,
            "text": self.text,
            "source_type": self.source_type,
            "source_sessions": self.source_sessions,
            "source_feature_ids": self.source_feature_ids,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AtomicCandidate":
        return cls(
            candidate_id=d.get("candidate_id", ""),
            text=d.get("text", ""),
            source_type=d.get("source_type", ""),
            source_sessions=d.get("source_sessions", []),
            source_feature_ids=d.get("source_feature_ids", []),
        )


# ═══════════════════════════════════════════════════════════════
# Change 3-B: 证据验证结果
# ═══════════════════════════════════════════════════════════════

@dataclass
class VerificationResult:
    """单条 (candidate, turn) 的证据验证结果"""
    candidate_id: str
    session_id: str
    turn_id: str
    relation: str = "irrelevant"            # support | contradict | irrelevant
    strength: float = 0.0                   # 0.0 - 1.0
    rationale: str = ""                     # LLM 给出的判定理由

    def to_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "relation": self.relation,
            "strength": self.strength,
            "rationale": self.rationale,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "VerificationResult":
        return cls(
            candidate_id=d.get("candidate_id", ""),
            session_id=d.get("session_id", ""),
            turn_id=d.get("turn_id", ""),
            relation=d.get("relation", "irrelevant"),
            strength=float(d.get("strength", 0.0)),
            rationale=d.get("rationale", ""),
        )


@dataclass
class CandidateVerificationSummary:
    """单个候选规则在所有轮次上的验证汇总"""
    candidate: AtomicCandidate
    verification_results: List[VerificationResult] = field(default_factory=list)
    supporting_sessions: List[str] = field(default_factory=list)
    contradicting_sessions: List[str] = field(default_factory=list)
    supporting_count: int = 0
    contradicting_count: int = 0
    max_contradict_strength: float = 0.0
    total_support_strength: float = 0.0
    total_contradict_strength: float = 0.0
    passes_filter: bool = False             # 是否通过 ≥2 session 支持 + 无反证


# ═══════════════════════════════════════════════════════════════
# Change 4: 特征关系
# ═══════════════════════════════════════════════════════════════

@dataclass
class FeatureRelation:
    """两个特征之间的关系"""
    source_id: str                          # 源特征 ID
    target_id: str                          # 目标特征 ID
    relation_type: str = ""                 # supports | contradicts | specializes | generalizes | supersedes | revokes
    evidence: str = ""                      # 关系判定依据
    created_at: str = ""                    # ISO 时间戳

    def to_dict(self) -> dict:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "relation_type": self.relation_type,
            "evidence": self.evidence,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureRelation":
        return cls(
            source_id=d.get("source_id", ""),
            target_id=d.get("target_id", ""),
            relation_type=d.get("relation_type", ""),
            evidence=d.get("evidence", ""),
            created_at=d.get("created_at", ""),
        )


@dataclass
class FeatureState:
    """特征的完整状态"""
    feature_id: str
    state: str = "candidate"                # candidate | active | conditional | conflicted | superseded | revoked | expired
    state_history: List[dict] = field(default_factory=list)
    relations: List[FeatureRelation] = field(default_factory=list)
    rule_text: str = ""                     # 当前规则文本
    condition: str = ""                     # 条件说明（conditional 状态时）
    profile_id: str = ""
    dimension: str = ""

    def to_dict(self) -> dict:
        return {
            "feature_id": self.feature_id,
            "state": self.state,
            "state_history": self.state_history,
            "relations": [r.to_dict() for r in self.relations],
            "rule_text": self.rule_text,
            "condition": self.condition,
            "profile_id": self.profile_id,
            "dimension": self.dimension,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureState":
        return cls(
            feature_id=d.get("feature_id", ""),
            state=d.get("state", "candidate"),
            state_history=d.get("state_history", []),
            relations=[FeatureRelation.from_dict(r) for r in d.get("relations", [])],
            rule_text=d.get("rule_text", ""),
            condition=d.get("condition", ""),
            profile_id=d.get("profile_id", ""),
            dimension=d.get("dimension", ""),
        )


# ═══════════════════════════════════════════════════════════════
# Change 5: 置信度
# ═══════════════════════════════════════════════════════════════

@dataclass
class ConfidenceScore:
    """多信号组合的置信度评分"""
    feature_id: str
    total_score: float = 0.0                # 加权总分
    level: str = "low"                      # high | medium | low
    signals: dict = field(default_factory=dict)
    weights: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "feature_id": self.feature_id,
            "total_score": round(self.total_score, 4),
            "level": self.level,
            "signals": {k: round(v, 4) for k, v in self.signals.items()},
            "weights": {k: round(v, 4) for k, v in self.weights.items()},
        }
