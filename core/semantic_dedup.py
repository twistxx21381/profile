"""
Change 2 — 语义去重器

用 LLM-based 语义判断替代脆弱的字符级 Jaccard 去重。
支持跨类别去重和同批去重两种模式。
"""

from __future__ import annotations

import logging
from typing import Dict, List

from .llm_client import LLMClient
from .prompt_common import COMMON_PROMPT_CONSTRAINTS

logger = logging.getLogger("SemanticDedup")

DEDUP_BATCH_SIZE = 20

# ── 语义去重 prompt ────────────────────────────────────────────

SEMANTIC_DEDUP_PROMPT = COMMON_PROMPT_CONSTRAINTS + """
你是一个语义去重器。给定一组候选规则或特征描述，找出语义重复或父子包含的条目，
标记哪些应当合并或删除。

【判定规则】
1. 语义相同：表达同一个要求，措辞不同 → 保留更精确的一条
2. 父子包含：A 包含 B → 只保留 A（父规则）
3. 不同规则：目标不同、方向不同 → 都保留
4. 不要因为都包含同一个关键词就判定重复

其中：
- duplicate_groups: 每组语义重复的条目，primary 是保留项，duplicates 是应删除的项
- keep_all: 与其他所有条目都不重复的条目索引

只能判断语义重复关系，不要改写候选内容，不要决定是否写入 Profile。

如果没有重复，返回空数组：
{"duplicate_groups": [], "keep_all": [0, 1, 2, ...]}
"""


def semantic_deduplicate(
    items: List[str],
    llm: LLMClient,
    preserve_order: bool = True,
) -> List[int]:
    """
    用 LLM 判断语义重复，返回去重后应保留的原始索引列表。

    参数:
        items: 待去重的文本列表
        llm: LLM 客户端
        preserve_order: 是否保持原始顺序

    返回: 保留项的索引列表
    """
    if not items:
        return []
    if len(items) <= 1:
        return list(range(len(items)))

    # 小批量直接处理
    if len(items) <= DEDUP_BATCH_SIZE:
        return _dedup_chunk(items, llm)

    # 大批量先做局部去重，再做跨批次比较。旧实现把各批次结果做交集，
    # 第二批开始会把第一批索引全部清掉，最终结果可能为空。
    block_size = max(1, DEDUP_BATCH_SIZE // 2)
    blocks = []
    kept_indices = set()
    for start in range(0, len(items), block_size):
        block_indices = list(range(start, min(start + block_size, len(items))))
        block_kept = _dedup_chunk(
            [items[index] for index in block_indices], llm
        )
        kept_block = {
            block_indices[index]
            for index in block_kept
            if isinstance(index, int) and 0 <= index < len(block_indices)
        }
        blocks.append(kept_block)
        kept_indices.update(kept_block)

    for left_index, left_block in enumerate(blocks):
        for right_block in blocks[left_index + 1:]:
            left = sorted(left_block & kept_indices)
            right = sorted(right_block & kept_indices)
            if not left or not right:
                continue
            pair_indices = left + right
            pair_kept = set(_dedup_chunk(
                [items[index] for index in pair_indices], llm
            ))
            removed_from_right = {
                pair_indices[index]
                for index in range(len(left), len(pair_indices))
                if index not in pair_kept
            }
            kept_indices.difference_update(removed_from_right)

    result = list(kept_indices)
    if preserve_order:
        result.sort()
    logger.info("semantic dedup completed: %s -> %s", len(items), len(result))
    return result

def _dedup_chunk(items: List[str], llm: LLMClient) -> List[int]:
    """对单批条目做语义去重。"""
    if len(items) <= 1:
        return list(range(len(items)))

    indexed = "\n".join(f"[{i}] {text}" for i, text in enumerate(items))
    user_prompt = f"请对以下 {len(items)} 条规则进行语义去重：\n\n{indexed}"

    model = llm.get_pipeline_model("classifier")
    try:
        raw = llm.chat_json(SEMANTIC_DEDUP_PROMPT, user_prompt, model=model, temperature=0.1)
    except Exception as e:
        logger.warning(f"语义去重 LLM 调用失败: {e}，退回保留全部")
        return list(range(len(items)))

    # 解析结果
    keep_all = set(raw.get("keep_all", []))
    duplicate_groups = raw.get("duplicate_groups", [])

    if not isinstance(keep_all, set):
        keep_all = set(keep_all)
    if not isinstance(duplicate_groups, list):
        duplicate_groups = []

    # 收集应删除的索引
    removed = set()
    for group in duplicate_groups:
        if not isinstance(group, dict):
            continue
        duplicates = group.get("duplicates", [])
        for d in duplicates:
            if isinstance(d, int) and 0 <= d < len(items):
                removed.add(d)

    # 保留项 = keep_all 中的 + primary items（不在 removed 中的）
    result = []
    for i in range(len(items)):
        if i in keep_all:
            result.append(i)
        else:
            # 检查是否在任何 group 的 primary 中
            is_primary = any(
                isinstance(g, dict) and g.get("primary") == i
                for g in duplicate_groups
            )
            if is_primary:
                result.append(i)
            elif i not in removed:
                result.append(i)

    if not result:
        return list(range(len(items)))

    return sorted(result)


def semantic_deduplicate_with_keys(
    items: List[dict],
    text_key: str = "description",
    llm: LLMClient = None,
) -> List[int]:
    """
    对带 key 的 dict 列表做语义去重。
    返回保留项的索引列表。
    """
    texts = [item.get(text_key, "") for item in items]
    return semantic_deduplicate(texts, llm)


def semantic_match_existing(
    new_text: str,
    existing_texts: List[str],
    llm: LLMClient,
) -> bool:
    """
    判断 new_text 是否与 existing_texts 中的任意一条语义重复。
    返回 True 表示存在重复。

    用于 _filter_existing_profile_duplicates 等场景。
    """
    if not existing_texts:
        return False

    # 取最可能匹配的候选（简单预过滤：共享字符比例高的前 5 条）
    candidates = _preselect_candidates(new_text, existing_texts, top_k=5)

    if not candidates:
        return False

    indexed = "\n".join(f"[{i}] {text}" for i, text in enumerate(candidates))
    user_prompt = (
        f"新规则: {new_text}\n\n"
        f"已有规则（候选）:\n{indexed}\n\n"
        "请判断新规则是否与上述任一已有规则语义重复。"
    )

    MATCH_PROMPT = COMMON_PROMPT_CONSTRAINTS + (
        "判断新规则是否与已有规则语义重复。\n"
        "返回 JSON: {\"duplicate\": true/false, \"matched_index\": 0, \"reason\": \"...\"}\n"
        "如果不重复，duplicate 为 false，matched_index 为 -1。"
    )

    model = llm.get_pipeline_model("classifier")
    try:
        raw = llm.chat_json(MATCH_PROMPT, user_prompt, model=model, temperature=0.1)
        return raw.get("duplicate", False)
    except Exception as e:
        logger.warning(f"语义匹配检查失败: {e}")
        return False


def _preselect_candidates(
    new_text: str,
    existing: List[str],
    top_k: int = 5,
) -> List[str]:
    """用字符集重叠比例预过滤候选，减少 LLM 调用开销。"""
    new_set = set(new_text)
    if not new_set:
        return existing[:top_k]

    scored = []
    for i, text in enumerate(existing):
        text_set = set(text)
        union = len(new_set | text_set)
        if union == 0:
            scored.append((0.0, text))
        else:
            overlap = len(new_set & text_set) / union
            scored.append((overlap, text))

    scored.sort(key=lambda x: -x[0])
    return [text for _, text in scored[:top_k]]
