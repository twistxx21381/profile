"""
Change 4 — 特征关系系统

新特征不直接覆盖旧特征，而是建立语义关系：
  supports | contradicts | specializes | generalizes | supersedes | revokes

状态生命周期:
  candidate → active → conditional | conflicted → superseded → revoked | expired
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from .llm_client import LLMClient
from models.profile import (
    FeatureRelation,
    FeatureState,
    TrackedFeature,
)

logger = logging.getLogger("FeatureRelations")

VALID_RELATIONS = {
    "supports", "contradicts", "specializes",
    "generalizes", "supersedes", "revokes",
}
VALID_STATES = {
    "candidate", "active", "conditional",
    "conflicted", "superseded", "revoked", "expired",
}

# ── 关系判定 prompt ────────────────────────────────────────────

RELATION_INFERENCE_PROMPT = """
你是一个规则关系判定器。给定一条新规则和若干已有活跃规则，
判断它们之间的语义关系。

【关系定义】
1. supports: 新规则为已有规则提供了补充证据或场景支持。
   例如：已有"报告需详细"，新"报告应包含数据来源" → supports

2. contradicts: 新规则与已有规则存在直接冲突，两者无法同时成立。
   例如：已有"报告需详细"，新"报告只写一页摘要" → contradicts

3. specializes: 新规则是已有规则在特定条件下的细化。
   例如：已有"报告需详细"，新"内部周报只需一页" → specializes
   这意味着旧规则在内部周报场景下被特殊化。

4. generalizes: 新规则是已有规则的泛化/推广。
   例如：已有"周报需包含进度"，新"所有类型报告都需包含进度" → generalizes

5. supersedes: 新规则取代已有规则（旧规则不再适用）。
   例如：已有"使用 Gartner 作为信源"，新"统一使用 IDC，不再用 Gartner" → supersedes

6. revokes: 新规则撤销已有规则（撤销后不产生替代规则）。
   例如：已有"每个行动项写3条风险"，新"不用再写风险了" → revokes

7. none: 新规则与已有规则没有上述关系，两者可以独立共存。

【输出要求】
只返回 JSON，不要 Markdown。

格式:
{
  "relations": [
    {
      "existing_rule": "报告需要详细说明",
      "relation": "specializes",
      "rationale": "新规则在内部周报场景下细化了旧规则的适用范围"
    }
  ],
  "recommended_actions": [
    {
      "existing_rule": "报告需要详细说明",
      "new_state": "conditional",
      "new_condition": "适用于外部正式报告"
    }
  ]
}

如果没有关系，返回：
{"relations": [], "recommended_actions": []}
"""


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _feature_id(text: str) -> str:
    """为规则文本生成短 ID"""
    import hashlib
    cleaned = re.sub(r"[\s　]+", "", text.lower())
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:12]


class RelationGraph:
    """
    特征关系图。管理特征之间的语义关系和状态生命周期。

    持久化到 data_cache/feature_relations_{profile}.json
    """

    def __init__(self, profile: str, data_dir: str = "./data_cache"):
        self.profile = profile
        self.data_dir = data_dir
        self.states: Dict[str, FeatureState] = {}  # feature_id → FeatureState
        os.makedirs(data_dir, exist_ok=True)

    # ── 持久化 ──────────────────────────────────────────────────

    def _file_path(self) -> str:
        safe = re.sub(r'[\\/:*?"<>|]', "_", self.profile)
        return os.path.join(self.data_dir, f"feature_relations_{safe}.json")

    def save(self):
        payload = {
            "profile": self.profile,
            "updated_at": _now_iso(),
            "states": [s.to_dict() for s in self.states.values()],
        }
        with open(self._file_path(), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        logger.info(f"特征关系图已保存: {len(self.states)} 条状态 → {self._file_path()}")

    def load(self) -> bool:
        path = self._file_path()
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for sd in data.get("states", []):
                fs = FeatureState.from_dict(sd)
                self.states[fs.feature_id] = fs
            logger.info(f"特征关系图已加载: {len(self.states)} 条状态 → {path}")
            return True
        except (OSError, json.JSONDecodeError) as e:
            logger.warning(f"特征关系图读取失败: {e}")
            return False

    # ── 状态管理 ────────────────────────────────────────────────

    def get_state(self, feature_id: str) -> Optional[FeatureState]:
        return self.states.get(feature_id)

    def add_feature(
        self,
        feature_id: str,
        rule_text: str,
        profile_id: str = "",
        dimension: str = "",
    ) -> FeatureState:
        """添加新特征（初始状态: candidate）"""
        if feature_id in self.states:
            return self.states[feature_id]

        fs = FeatureState(
            feature_id=feature_id,
            state="candidate",
            state_history=[{
                "from": None,
                "to": "candidate",
                "at": _now_iso(),
                "reason": "新特征首次注册",
            }],
            rule_text=rule_text,
            profile_id=profile_id,
            dimension=dimension,
        )
        self.states[feature_id] = fs
        self.save()
        return fs

    def transition_state(
        self,
        feature_id: str,
        new_state: str,
        reason: str = "",
        condition: str = "",
    ) -> Optional[FeatureState]:
        """
        状态转移。记录历史。

        允许的转移:
          candidate → active | conflicted
          active → conditional | superseded | revoked | expired
          conditional → active | superseded | revoked | expired
          conflicted → active | conditional | expired
          superseded → revoked
        """
        if feature_id not in self.states:
            logger.warning(f"特征 [{feature_id}] 不在关系图中")
            return None

        if new_state not in VALID_STATES:
            logger.warning(f"无效状态: {new_state}")
            return None

        fs = self.states[feature_id]
        old_state = fs.state

        history_entry = {
            "from": old_state,
            "to": new_state,
            "at": _now_iso(),
            "reason": reason,
        }
        fs.state_history.append(history_entry)
        fs.state = new_state
        if condition:
            fs.condition = condition

        logger.info(f"特征 [{feature_id}] 状态转移: {old_state} → {new_state}")
        self.save()
        return fs

    # ── 关系判定 ────────────────────────────────────────────────

    def infer_relations(
        self,
        new_rule_text: str,
        new_feature_id: str,
        llm: LLMClient,
    ) -> Tuple[List[FeatureRelation], List[dict]]:
        """
        用 LLM 判定新规则与已有活跃规则的关系。

        参数:
            new_rule_text: 新规则文本
            new_feature_id: 新特征 ID
            llm: LLM 客户端

        返回:
            (relations, recommended_actions)
            - relations: 新规则与已有规则的关系列表
            - recommended_actions: 对已有规则的建议操作
        """
        # 获取活跃规则
        active_states = [
            fs for fs in self.states.values()
            if fs.state in ("active", "conditional", "conflicted")
        ]

        if not active_states:
            return [], []

        # 构造输入
        existing_lines = []
        for i, fs in enumerate(active_states):
            cond = f" [条件: {fs.condition}]" if fs.condition else ""
            existing_lines.append(f"[{i}] {fs.rule_text}{cond}")

        user_prompt = (
            f"新规则: {new_rule_text}\n\n"
            "已有活跃规则:\n" + "\n".join(existing_lines)
        )

        model = llm.get_pipeline_model("dimension_mapper")
        try:
            raw = llm.chat_json(
                RELATION_INFERENCE_PROMPT,
                user_prompt,
                model=model,
                temperature=0.1,
            )
        except Exception as e:
            logger.warning(f"关系判定失败: {e}")
            return [], []

        # 解析关系
        relations = []
        raw_relations = raw.get("relations", [])
        if isinstance(raw_relations, list):
            for rr in raw_relations:
                if not isinstance(rr, dict):
                    continue
                relation_type = str(rr.get("relation", ""))
                if relation_type not in VALID_RELATIONS:
                    continue
                existing_rule = str(rr.get("existing_rule", ""))
                if not existing_rule:
                    continue

                # 找到对应的已有特征
                matched = next(
                    (fs for fs in active_states if fs.rule_text == existing_rule),
                    None,
                )
                if matched:
                    relations.append(FeatureRelation(
                        source_id=new_feature_id,
                        target_id=matched.feature_id,
                        relation_type=relation_type,
                        evidence=str(rr.get("rationale", "")),
                        created_at=_now_iso(),
                    ))
                    # 将该关系记录到新特征的状态中
                    if new_feature_id in self.states:
                        self.states[new_feature_id].relations.append(relations[-1])

        # 解析建议操作
        recommended_actions = []
        raw_actions = raw.get("recommended_actions", [])
        if isinstance(raw_actions, list):
            for ra in raw_actions:
                if not isinstance(ra, dict):
                    continue
                existing_rule = str(ra.get("existing_rule", ""))
                new_state = str(ra.get("new_state", "active"))
                new_condition = str(ra.get("new_condition", ""))

                if new_state not in VALID_STATES:
                    continue

                matched = next(
                    (fs for fs in active_states if fs.rule_text == existing_rule),
                    None,
                )
                if matched:
                    recommended_actions.append({
                        "feature_id": matched.feature_id,
                        "new_state": new_state,
                        "new_condition": new_condition,
                        "rationale": str(ra.get("rationale", "")),
                    })

        logger.info(
            f"关系判定完成: {len(relations)} 条关系, "
            f"{len(recommended_actions)} 条建议操作"
        )

        if relations or recommended_actions:
            self.save()

        return relations, recommended_actions

    def apply_recommended_actions(self, actions: List[dict]):
        """执行 LLM 建议的状态转移"""
        for action in actions:
            fid = action.get("feature_id", "")
            new_state = action.get("new_state", "")
            condition = action.get("new_condition", "")
            reason = action.get("rationale", "")

            if fid and new_state:
                self.transition_state(fid, new_state, reason, condition)

    # ── 查询 ────────────────────────────────────────────────────

    def get_active_rules(self) -> List[FeatureState]:
        """获取当前活跃的规则"""
        return [fs for fs in self.states.values() if fs.state == "active"]

    def get_rules_by_state(self, state: str) -> List[FeatureState]:
        return [fs for fs in self.states.values() if fs.state == state]

    def get_relations_of(self, feature_id: str) -> List[FeatureRelation]:
        """获取某个特征的所有关系"""
        fs = self.states.get(feature_id)
        if not fs:
            return []
        return fs.relations

    def stats(self) -> dict:
        counts = {s: 0 for s in VALID_STATES}
        for fs in self.states.values():
            counts[fs.state] = counts.get(fs.state, 0) + 1
        total_relations = sum(len(fs.relations) for fs in self.states.values())
        return {
            "total_features": len(self.states),
            "by_state": counts,
            "total_relations": total_relations,
        }
