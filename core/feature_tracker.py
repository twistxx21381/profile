"""
Change 1 — 跨 Session 特征追踪器

维护一个跨 session 的特征注册表 FeatureRegistry。
每次流水线运行时，新提取的特征与注册表中已有特征做语义匹配。
同一特征在 ≥2 个不同 session 出现时，标记为 cross_session_confirmed。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from datetime import datetime
from typing import Dict, List, Optional

from .llm_client import LLMClient
from .prompt_common import COMMON_PROMPT_CONSTRAINTS
from models.profile import TrackedFeature, FeatureItem

logger = logging.getLogger("FeatureTracker")

MIN_CROSS_SESSION = 3  # 至少跨 3 个 session 才确认
MAX_MATCH_BATCH = 30   # 语义匹配批处理大小

# ── 语义匹配 prompt ────────────────────────────────────────────

SEMANTIC_MATCH_PROMPT = COMMON_PROMPT_CONSTRAINTS + """
你是一个特征语义匹配器。给定一条新特征描述和若干已有特征描述，
判断新特征是否与某条已有特征语义相同或父子包含。

【匹配规则】
1. 语义相同：两条描述表达的是同一个要求，只是措辞不同。
2. 父子包含：新特征是已有特征的明确子要求，或已有特征是新特征的明确子要求。
3. 不匹配：两条描述的目标不同、作用对象不同或要求方向不同。
4. 只依据输入描述判断，不要因为共享一个关键词就判定匹配。

【输出要求】
只返回 JSON，不要 Markdown。
{
  "match_index": 0,
  "match_type": "identical | child | parent | none",
  "rationale": "简短的匹配理由"
}

如果没有匹配，match_index 设为 -1，match_type 设为 "none"。
"""


def _feature_hash(description: str) -> str:
    """为特征描述生成稳定的短哈希 ID"""
    text = re.sub(r"[\s　]+", "", description.lower())
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


class FeatureRegistry:
    """
    跨 session 特征注册表。

    持久化到 data_cache/feature_registry_{profile}.json
    """

    def __init__(
        self,
        profile: str,
        data_dir: str = "./data_cache",
        user_id: str = "default",
    ):
        self.user_id = str(user_id or "default")
        self.profile = profile
        self.data_dir = data_dir
        self.features: Dict[str, TrackedFeature] = {}  # feature_id → TrackedFeature
        os.makedirs(data_dir, exist_ok=True)

    # ── 持久化 ──────────────────────────────────────────────────

    def _file_path(self) -> str:
        def safe_component(value: str) -> str:
            value = str(value or "").strip()
            value = re.sub(r"[^\w.-]+", "_", value, flags=re.UNICODE)
            value = value.replace("..", "_").strip("._")
            return value or "unknown"

        safe_user_id = safe_component(self.user_id)
        safe_profile = safe_component(self.profile)
        return os.path.join(
            self.data_dir,
            f"feature_registry_{safe_user_id}_{safe_profile}.json",
        )

    def save(self):
        payload = {
            "user_id": self.user_id,
            "profile": self.profile,
            "updated_at": _now_iso(),
            "features": [f.to_dict() for f in self.features.values()],
        }
        with open(self._file_path(), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        logger.info(f"特征注册表已保存: {len(self.features)} 条 → {self._file_path()}")

    def load(self) -> bool:
        path = self._file_path()
        if not os.path.exists(path):
            logger.info(f"特征注册表不存在，将新建: {path}")
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for fd in data.get("features", []):
                tf = TrackedFeature.from_dict(fd)
                self.features[tf.feature_id] = tf
            logger.info(f"特征注册表已加载: {len(self.features)} 条 → {path}")
            return True
        except (OSError, json.JSONDecodeError) as e:
            logger.warning(f"特征注册表读取失败: {e}")
            return False

    # ── 语义匹配 ────────────────────────────────────────────────

    def _match_batch(self, new_desc: str, candidates: List[TrackedFeature],
                     llm: LLMClient) -> tuple:
        """用 LLM 判断新特征与一批候选的语义匹配关系。返回 (matched_feature, match_type) 或 (None, 'none')。"""
        if not candidates:
            return None, "none"

        candidate_texts = []
        for i, tf in enumerate(candidates):
            candidate_texts.append(f"[{i}] {tf.description}")

        user_prompt = (
            f"新特征: {new_desc}\n\n"
            "已有特征列表:\n" + "\n".join(candidate_texts)
        )

        model = llm.get_pipeline_model("classifier")
        try:
            raw = llm.chat_json(SEMANTIC_MATCH_PROMPT, user_prompt, model=model, temperature=0.1)
        except Exception as e:
            logger.warning(f"语义匹配 LLM 调用失败: {e}")
            return None, "none"

        match_idx = raw.get("match_index", -1)
        match_type = raw.get("match_type", "none")

        if isinstance(match_idx, int) and 0 <= match_idx < len(candidates) and match_type != "none":
            return candidates[match_idx], match_type

        return None, "none"

    def match_existing(self, description: str, llm: LLMClient) -> Optional[TrackedFeature]:
        """
        用 LLM 语义匹配已有特征。
        当注册表很大时分批匹配，找到第一个匹配即返回。
        """
        if not self.features:
            return None

        all_features = list(self.features.values())
        # 分批匹配
        for start in range(0, len(all_features), MAX_MATCH_BATCH):
            batch = all_features[start:start + MAX_MATCH_BATCH]
            matched, _ = self._match_batch(description, batch, llm)
            if matched:
                return matched

        return None

    # ── 特征注册 ────────────────────────────────────────────────

    def register_feature(
        self,
        description: str,
        session_id: str,
        source_type: str,
        llm: LLMClient,
    ) -> TrackedFeature:
        """
        注册一条新提取的特征（或匹配已有特征并更新计数）。

        返回: 注册或更新后的 TrackedFeature
        """
        existing = self.match_existing(description, llm)

        if existing:
            # 已有特征：更新计数和 session 列表
            if session_id not in existing.source_sessions:
                existing.source_sessions.append(session_id)
                # 同一 Session 内的重复证据不能增加跨 Session 计数。
                existing.occurrence_count += 1
            existing.last_seen = _now_iso()
            existing.cross_session_confirmed = (
                len(existing.source_sessions) >= MIN_CROSS_SESSION
            )
            logger.info(
                f"特征已匹配: [{existing.feature_id}] \"{description[:40]}...\" "
                f"→ occurrence={existing.occurrence_count}, sessions={existing.source_sessions}"
            )
            self.save()
            return existing

        # 新特征
        feature_id = _feature_hash(description)
        # 确保 ID 不重复
        while feature_id in self.features:
            feature_id = _feature_hash(description + str(len(self.features)))

        tf = TrackedFeature(
            feature_id=feature_id,
            description=description,
            source_type=source_type,
            source_sessions=[session_id],
            occurrence_count=1,
            first_seen=_now_iso(),
            last_seen=_now_iso(),
            cross_session_confirmed=False,
        )
        self.features[feature_id] = tf
        logger.info(f"新特征注册: [{feature_id}] \"{description[:40]}...\"")
        self.save()
        return tf

    def register_batch(
        self,
        items: List[FeatureItem],
        session_id: str,
        source_type: str,
        llm: LLMClient,
    ) -> List[TrackedFeature]:
        """批量注册特征（如 repeat_patterns / corrections / stable_selections）"""
        results = []
        for item in items:
            if not item.description:
                continue
            tf = self.register_feature(item.description, session_id, source_type, llm)
            results.append(tf)
        return results

    # ── 查询 ────────────────────────────────────────────────────

    def get_cross_session_features(self, min_sessions: int = None) -> List[TrackedFeature]:
        """获取跨 session 确认的特征"""
        threshold = min_sessions if min_sessions is not None else MIN_CROSS_SESSION
        return [
            tf for tf in self.features.values()
            if len(tf.source_sessions) >= threshold
        ]

    def get_unconfirmed_features(self) -> List[TrackedFeature]:
        """获取尚未跨 session 确认的特征"""
        return [
            tf for tf in self.features.values()
            if len(tf.source_sessions) < MIN_CROSS_SESSION
        ]

    def get_by_dimension(self, dimension: str) -> List[TrackedFeature]:
        """按维度查询特征"""
        return [tf for tf in self.features.values() if tf.mapped_dimension == dimension]

    def set_dimension(self, feature_id: str, dimension: str):
        """设置特征的映射维度"""
        if feature_id in self.features:
            self.features[feature_id].mapped_dimension = dimension
            self.save()

    def stats(self) -> dict:
        """注册表统计"""
        confirmed = self.get_cross_session_features()
        unconfirmed = self.get_unconfirmed_features()
        return {
            "total": len(self.features),
            "cross_session_confirmed": len(confirmed),
            "unconfirmed": len(unconfirmed),
            "total_occurrences": sum(tf.occurrence_count for tf in self.features.values()),
            "unique_sessions": len(set(
                sid for tf in self.features.values() for sid in tf.source_sessions
            )),
        }
