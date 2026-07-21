"""
需求4 —— 对话行为分类器

将 jsonl_to_dialogues.py 输出的交互轮次（turn）逐条分类为六种对话行为：

  行为类型         字段值        含义
  ───────────────  ───────────  ─────────────────────────────
  发起新请求        INITIATE     用户发起新的独立请求或话题
  任务材料          TASK_INPUT   用户提供当前任务所需的业务材料、原始内容
  补充信息          PROVIDE_INFO 用户提供个人长期信息、稳定偏好
  细化要求          REFINE       用户对已有输出提出修改、补充
  纠正/否定         CORRECT      用户纠正、拒绝或批评助手输出
  流程控制          CONTROL      用户仅确认、继续、停止或取消

支持多标签：一个轮次可以有多个行为标签。
"""

from __future__ import annotations

import logging
import re
from typing import Dict, List

from .llm_client import LLMClient
from models.dialogue import Session, DialogueTurn

logger = logging.getLogger("DialogueActClassifier")

VALID_ACTS = {"INITIATE", "TASK_INPUT", "PROVIDE_INFO", "REFINE", "CORRECT", "CONTROL"}
CONTROL_ONLY_RE = re.compile(
    r"^\s*(好|好的|可以|行|嗯+|继续|不用了|先这样|就这样|算了|停|停止|下一步|发吧|按这个来|确认|收到|明白|ok|OK)"
    r"[\s。.!！~～]*$"
)

# ── 分类 prompt ──────────────────────────────────────────────
CLASSIFICATION_SYSTEM_PROMPT = """
你是一个对话行为分类器。请根据每条 user_message 及其上下文信息，
将用户消息分类为以下标签之一或多个：

INITIATE、TASK_INPUT、PROVIDE_INFO、REFINE、CORRECT、CONTROL。

支持多标签。多标签必须按以下固定顺序输出：
INITIATE + TASK_INPUT + PROVIDE_INFO + REFINE + CORRECT。
CONTROL 只能在没有任何实质行为时单独输出，不要与其他标签组合。

【输入字段】

- user_message：当前用户消息。
- previous_user_message：上一轮用户消息，首轮为空。
- previous_assistant_message：上一轮助手回复。

首轮时 previous_user_message 和 previous_assistant_message 均为空。

【总原则】

1. 分类的是“用户本轮正在做什么”，不是句子中出现了什么实体或信息。
2. 一条消息可包含多个相互独立的行为，因此可以多标签。
3. 不要仅因消息中出现日期、项目名、人员、第一人称、偏好词或否定词，就机械添加标签。
4. 当前用户消息是主要依据；上下文只用于判断：
   - 是否延续当前任务；
   - 是否修正上一轮模型回答；
   - 信息是当前任务输入，还是用户个人档案信息。
5. 不要根据上下文臆造用户未表达的要求。
6. 若上下文无法确认用户正在修正上一轮模型回答，不要标 CORRECT。
7. 如果用户话语包含确认/继续等控制词，但同时提出了实质任务、材料、要求或纠正，
   只标实质行为，不额外标 CONTROL。

【标签定义】

1. INITIATE（发起新请求）
用户发起一个新的独立任务、新话题，或明显切换到另一个任务。

- previous_user_message 和 previous_assistant_message 均为空时（首轮），必须包含 INITIATE。
- 即使前一任务尚未完成，只要用户明确提出独立新任务或明显切换话题，也标 INITIATE。
- 例如：从整理会议纪要切换为写周报，从写请假申请切换为回复邮件。
- 首轮同时提供当前任务材料时，加 TASK_INPUT。
- 首轮同时提出格式、重点、风格或流程要求时，加 REFINE。
- 首轮同时提供用户个人身份信息时，加 PROVIDE_INFO。

2. TASK_INPUT（当前任务输入）
用户提供、补充、修正或替换当前任务执行所需的具体业务材料、字段或事实。

- 这些信息只服务于当前任务，通常不进入 Memory 或 Profile Memory。
- 包括：会议内容、邮件原文、周报素材、项目名、客户要求、参会人、当前日期、
  当前审批人、请假类型、请假时间、交付时间、当前数据、业务事实等。
- 首轮消息中提供任务材料，也标 TASK_INPUT。
- 后续轮次中补充或更改当前任务字段，也标 TASK_INPUT。
- 即使用户说“你写错了”“你理解错了”，只要修正的是当前任务的具体字段，
  仍然只标 TASK_INPUT，不标 CORRECT。
- 第一人称描述当前任务，也仍属于 TASK_INPUT。
  例如：“我明天请一天病假”“我这次请假到周五”均为 TASK_INPUT。

3. PROVIDE_INFO（用户个人信息）
用户明确提供与自身长期相关、可作为个人档案或 Memory 字段保存的信息。

- 包括：姓名、部门、岗位、直属领导、固定审批人、默认署名等。
- 用户明确说明自己长期负责的项目、固定组织归属等，也可标 PROVIDE_INFO。
- 用户个人身份信息即使嵌在任务请求中，也必须标 PROVIDE_INFO。
- “请记住”不是 PROVIDE_INFO 的充分条件，内容本身必须是用户个人长期信息。
- 输出格式、内容重点、语言风格、执行流程、篇幅限制等不属于 PROVIDE_INFO，
  应按 REFINE 或 CORRECT 判断。
- 不要因为用户说“我平时”“我一般”“我喜欢”就自动标 PROVIDE_INFO。

4. REFINE（额外细化）
用户在不否定上一轮模型回答的前提下，新增一项独立的输出要求、内容要求或执行约束。

- 包括新增格式、字段、重点、篇幅、结构、流程、输出方式、信源限制等。
- 例如：“再加一列优先级”“另外补充下周计划”“行动项按风险等级排序”。
- REFINE 可以出现在首轮，也可以出现在后续轮次。
- 首轮中用户主动说明格式、重点、风格或流程时，也加 REFINE。
- 如果用户只是替换、删除或改正上一轮已有内容，不标 REFINE，优先标 CORRECT。
- 只有在修正已有问题之外，又提出额外独立的新要求时，才同时标 REFINE+CORRECT。

5. CORRECT（修正模型回答）
用户明确修正上一轮模型回答中已经出现的内容、结构、格式、风格、流程、信源或执行策略。

- CORRECT 的对象必须能从 previous_assistant_message 中确认。
- 例如：上一版过于正式、遗漏既定字段、使用错误信源、未遵守已说明的格式。
- “改成什么”通常只是 CORRECT 的修正目标，不因此额外标 REFINE。
- 当前任务字段的修改不属于 CORRECT，即使用户使用“你写错了”“你理解错了”等措辞。
- 若用户在修正模型回答之外，又增加新的独立要求，才标 REFINE+CORRECT。

6. CONTROL（流程控制）
用户仅对当前交互进行确认、继续、停止、取消、接受或轻量指令，不提供新的任务材料、
长期信息、输出要求，也不纠正模型回答。

- CONTROL 是排他标签，只能单独输出。
- 包括：“好”“可以”“继续”“不用了”“先这样”“就这样”“停”“发吧”“下一步”等。
- 如果同一句中存在实质行为，则不标 CONTROL。
  例如：“可以，整体语气再轻松一点”只标 REFINE；
  “好，再加一列责任人”只标 REFINE；
  “可以，会议内容如下……”只标 TASK_INPUT；
  “好，帮我写下一封邮件”只标 INITIATE。

【判定顺序】

Step 1：previous_user_message 和 previous_assistant_message 是否均为空（首轮），
        或是否发起了明显独立于前文任务的新任务？
- 是：加 INITIATE。

Step 2：是否提供、补充、修正当前任务的材料、字段或业务事实？
- 是：加 TASK_INPUT。
- 日期、项目名、审批人、请假类型、会议内容、邮件内容等均属于 TASK_INPUT。

Step 3：是否明确提供用户本人可长期保存的身份或档案信息？
- 是：加 PROVIDE_INFO。
- 个人偏好、输出风格、流程要求不属于 PROVIDE_INFO。

Step 4：是否修正了 previous_assistant_message 中确实存在的内容、格式、风格、流程、信源或策略？
- 是：加 CORRECT。
- 若修正的是当前任务字段，不加 CORRECT。

Step 5：是否新增一项独立的输出要求、内容要求或执行约束？
- 是：加 REFINE。
- 若该要求只是 CORRECT 的替换目标，不加 REFINE。

Step 6：如果以上均不满足，是否只是确认、继续、停止、取消、接受等流程控制？
- 是：标 CONTROL。
- CONTROL 只能在没有 INITIATE、TASK_INPUT、PROVIDE_INFO、REFINE、CORRECT 时使用。

【输出要求】

只返回 JSON，不要解释，不要 Markdown，不要输出其他内容。

格式：
{"classifications": ["INITIATE+TASK_INPUT+REFINE", "TASK_INPUT", "CORRECT", "CONTROL"]}

数量必须与输入消息数量一致。

有效标签只能是：
INITIATE、TASK_INPUT、PROVIDE_INFO、REFINE、CORRECT、CONTROL。

多标签必须严格按照固定顺序输出：
INITIATE、TASK_INPUT、PROVIDE_INFO、REFINE、CORRECT。
CONTROL 只能单独输出。
"""

def _parse_acts(raw_label: str) -> List[str]:
    """解析 LLM 返回的标签字符串，如 'INITIATE+REFINE' → ['INITIATE', 'REFINE']"""
    if not raw_label:
        return []
    parts = [p.strip() for p in raw_label.split("+")]
    acts = [p for p in parts if p in VALID_ACTS]
    if "CONTROL" in acts and len(acts) > 1:
        acts = [act for act in acts if act != "CONTROL"]
    return acts


def _fallback_acts(t: DialogueTurn) -> List[str]:
    """LLM 未返回有效分类时的保守兜底。"""
    if CONTROL_ONLY_RE.match(t.user_message or ""):
        return ["CONTROL"]
    return ["INITIATE"] if not t.assistant_context else ["REFINE"]


def _build_turn_input(t: DialogueTurn) -> str:
    """构造单个 turn 的分类输入文本"""
    parts = [f"turn_id: {t.turn_id}"]

    previous_user_message = getattr(t, "previous_user_message", "")
    if previous_user_message:
        parts.append(f"  previous_user_message: {previous_user_message[:800]}")

    # 上一轮助手回复
    if t.assistant_context:
        parts.append(f"  previous_assistant_message: {t.assistant_context[:800]}")

    # 当前用户消息
    parts.append(f"  user_message: {t.user_message}")

    return "\n".join(parts)


def _classify_single_turn(session_id: str, t: DialogueTurn, llm: LLMClient, model: str) -> List[str]:
    """Classify one turn with its local context."""
    user_prompt = (
        f"Session: {session_id}\n"
        "共有 1 条用户消息，请只分类这一条消息：\n\n"
        + _build_turn_input(t)
    )

    try:
        raw = llm.chat_json(
            CLASSIFICATION_SYSTEM_PROMPT,
            user_prompt,
            model=model,
            temperature=0.1,
        )
        raw_labels = raw.get("classifications", [])
        if raw_labels:
            acts = _parse_acts(raw_labels[0])
            if acts:
                return acts
    except Exception as e:
        logger.warning(
            f"LLM 分类失败 (session={session_id}, turn={t.turn_id}): {e}，按单轮兜底"
        )

    return _fallback_acts(t)


def classify_session_turns(session: Session, llm: LLMClient) -> Session:
    """
    对单个会话的所有轮次逐条进行行为分类（多标签）。

    分类输入直接携带当前用户消息和上一轮助手回复，不再额外调用 LLM
    为每个非首轮生成历史摘要。
    """
    if not session.turns:
        return session

    model = llm.get_pipeline_model("classifier")
    for index, turn in enumerate(session.turns):
        previous_turn = session.turns[index - 1] if index > 0 else None
        turn.previous_user_message = previous_turn.user_message if previous_turn else ""
        turn.previous_turns_summary = []
        turn.dialogue_acts = _classify_single_turn(session.session_id, turn, llm, model)

    return session


def run_classifier(
    user_id: str,
    profile_groups: Dict[str, List[Session]],
    llm: LLMClient = None,
) -> Dict[str, List[Session]]:
    """
    行为分类阶段入口：对所有 Profile 的所有会话进行行为分类。

    返回: {profile: [Session_with_acts, ...], ...}
    """
    if llm is None:
        llm = LLMClient.get_instance()

    logger.info(f"========== 开始对话行为分类: user={user_id} ==========")

    total_sessions = 0
    total_turns = 0
    act_counts = {
        "INITIATE": 0,
        "TASK_INPUT": 0,
        "PROVIDE_INFO": 0,
        "REFINE": 0,
        "CORRECT": 0,
        "CONTROL": 0,
    }

    for profile, sessions in profile_groups.items():
        for session in sessions:
            classify_session_turns(session, llm)
            total_sessions += 1
            total_turns += len(session.turns)
            for t in session.turns:
                for act in t.dialogue_acts:
                    if act in act_counts:
                        act_counts[act] += 1

    logger.info(
        f"分类完成: {total_sessions} 个会话, {total_turns} 个轮次, "
        f"分布: {act_counts}"
    )

    return profile_groups
