"""
Change 5 — 可校准的特征置信度

多信号组合计算置信度，不使用 LLM 直接输出的单一置信度值。

公式:
  C(f) = w1*S_session + w2*S_evidence + w3*S_agreement
       + w4*S_explicit + w5*S_recency - w6*S_conflict
       - w7*S_routing_uncertainty + w8*S_user_confirmed

分级:
  高 (≥high_threshold): 直接提交用户确认
  中 (≥medium_threshold): 附带冲突说明后确认
  低 (<medium_threshold): 继续观察，不生成规则
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from datetime import datetime
from typing import Dict, List, Optional

from models.profile import (
    TrackedFeature,
    CandidateVerificationSummary,
    ConfidenceScore,
)

logger = logging.getLogger("ConfidenceScorer")

# ── 默认权重 ────────────────────────────────────────────────────

DEFAULT_WEIGHTS = {
    "session": 0.25,
    "evidence": 0.20,
    "agreement": 0.15,
    "explicit": 0.10,
    "recency": 0.05,
    "conflict": -0.15,
    "routing_uncertainty": -0.10,
    "user_confirmed": 0.30,
}

DEFAULT_THRESHOLDS = {
    "high": 0.70,
    "medium": 0.40,
}

# 时间衰减因子 λ（天）
RECENCY_DECAY_LAMBDA = 0.05


def _days_since(iso_timestamp: str) -> float:
    """计算从给定 ISO 时间戳到现在的天数"""
    if not iso_timestamp:
        return 365.0  # 无时间戳，假定很久以前
    try:
        ts = datetime.fromisoformat(iso_timestamp)
        delta = datetime.now() - ts
        return max(0.0, delta.total_seconds() / 86400.0)
    except (ValueError, TypeError):
        return 365.0


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


class ConfidenceScorer:
    """
    多信号置信度评分器。

    从 config/settings.yaml 读取权重和阈值配置。
    """

    def __init__(self, config: dict = None):
        self.weights = dict(DEFAULT_WEIGHTS)
        self.thresholds = dict(DEFAULT_THRESHOLDS)

        if config:
            cc = config.get("confidence", {})
            if "weights" in cc:
                self.weights.update(cc["weights"])
            if "thresholds" in cc:
                self.thresholds.update(cc["thresholds"])

    # ── 各信号计算 ──────────────────────────────────────────────

    def _signal_session(self, tracked: TrackedFeature) -> float:
        """
        S_session: 跨会话支持数量
        目标: 3 个独立 session 满分
        """
        count = len(tracked.source_sessions) if tracked else 0
        return _clamp(count / 3.0)

    def _signal_evidence(self, verification: CandidateVerificationSummary) -> float:
        """
        S_evidence: 独立支持证据数量
        目标: 5 条 support 证据满分
        """
        if verification is None:
            return 0.0
        return _clamp(verification.supporting_count / 5.0)

    def _signal_agreement(self, tracked: TrackedFeature) -> float:
        """
        S_agreement: 候选生成一致性（跨 session 匹配度）
        基于特征在多少个不同 session 中被独立发现（occurrence_count / total_sessions 的归一化）
        """
        if not tracked or tracked.occurrence_count <= 0:
            return 0.0
        # occurrence_count > 1 时得分递增
        return _clamp((tracked.occurrence_count - 1) / 3.0)

    def _signal_explicit(self, tracked: TrackedFeature) -> float:
        """
        S_explicit: 表达明确度
        使用 confidence_signals 中预存的 explicitness 值，或默认 0.5
        """
        if not tracked:
            return 0.5
        return float(tracked.confidence_signals.get("explicit", 0.5))

    def _signal_recency(self, tracked: TrackedFeature) -> float:
        """
        S_recency: 时间新鲜度
        指数衰减: exp(-λ * days_since_last_seen)
        """
        if not tracked or not tracked.last_seen:
            return 0.0
        days = _days_since(tracked.last_seen)
        return math.exp(-RECENCY_DECAY_LAMBDA * days)

    def _signal_conflict(self, verification: CandidateVerificationSummary) -> float:
        """
        S_conflict: 反证信号（负向）
        max_contradict_strength 和 total_contradict_strength 的综合
        """
        if verification is None:
            return 0.0
        # max_contradict 是单条最强反证，total 是总体反证
        return _clamp(
            max(verification.max_contradict_strength,
                verification.total_contradict_strength / 2.0)
        )

    def _signal_routing_uncertainty(self, tracked: TrackedFeature) -> float:
        """
        S_routing_uncertainty: 分类器不确定性（负向）
        使用 confidence_signals 中预存的 uncertainty 值，或默认 0.1
        """
        if not tracked:
            return 0.1
        return float(tracked.confidence_signals.get("uncertainty", 0.1))

    def _signal_user_confirmed(self, tracked: TrackedFeature) -> float:
        """
        S_user_confirmed: 用户是否确认过
        0 或 1（历史确认比例也可）
        """
        if not tracked:
            return 0.0
        return 1.0 if tracked.confidence_signals.get("user_confirmed", False) else 0.0

    # ── 综合评分 ────────────────────────────────────────────────

    def score(
        self,
        tracked: TrackedFeature,
        verification: CandidateVerificationSummary = None,
    ) -> ConfidenceScore:
        """
        计算特征的综合置信度。

        参数:
            tracked: 特征追踪器中的特征条目
            verification: 证据验证摘要（可为 None）

        返回: ConfidenceScore
        """
        feature_id = tracked.feature_id if tracked else "unknown"

        signals = {
            "session": self._signal_session(tracked),
            "evidence": self._signal_evidence(verification),
            "agreement": self._signal_agreement(tracked),
            "explicit": self._signal_explicit(tracked),
            "recency": self._signal_recency(tracked),
            "conflict": self._signal_conflict(verification),
            "routing_uncertainty": self._signal_routing_uncertainty(tracked),
            "user_confirmed": self._signal_user_confirmed(tracked),
        }

        total = sum(
            self.weights.get(name, 0.0) * value
            for name, value in signals.items()
        )
        total = _clamp(total)

        if total >= self.thresholds.get("high", 0.70):
            level = "high"
        elif total >= self.thresholds.get("medium", 0.40):
            level = "medium"
        else:
            level = "low"

        return ConfidenceScore(
            feature_id=feature_id,
            total_score=total,
            level=level,
            signals=signals,
            weights=self.weights,
        )

    def score_batch(
        self,
        tracked_features: List[TrackedFeature],
        verification_map: Dict[str, CandidateVerificationSummary] = None,
    ) -> Dict[str, ConfidenceScore]:
        """
        批量评分。

        verification_map: candidate_text → CandidateVerificationSummary
        """
        if verification_map is None:
            verification_map = {}

        scores = {}
        for tf in tracked_features:
            # 尝试匹配验证结果（通过规则文本模糊匹配）
            verification = None
            for verif_text, verif_summary in verification_map.items():
                if tf.description in verif_text or verif_text in tf.description:
                    verification = verif_summary
                    break

            scores[tf.feature_id] = self.score(tf, verification)

        return scores

    def classify_candidates(
        self,
        scores: Dict[str, ConfidenceScore],
    ) -> Dict[str, List[str]]:
        """
        将特征按置信度分为三组。

        返回: {"high": [...], "medium": [...], "low": [...]}
        """
        groups = {"high": [], "medium": [], "low": []}
        for feature_id, score in scores.items():
            groups[score.level].append(feature_id)

        logger.info(
            f"置信度分级: high={len(groups['high'])}, "
            f"medium={len(groups['medium'])}, low={len(groups['low'])}"
        )
        return groups


# ── 便捷函数（从 settings.yaml 读取配置）─────────────────────────

def create_scorer_from_config(config_path: str = None) -> ConfidenceScorer:
    """从配置文件创建 ConfidenceScorer"""
    import yaml
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "config", "settings.yaml",
        )

    config = {}
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning(f"读取配置文件失败: {e}")

    return ConfidenceScorer(config)
