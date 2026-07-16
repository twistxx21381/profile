# xfusion

面向业务场景的用户偏好学习与规则沉淀流水线。

本项目从多轮对话记录中识别用户行为，抽取任务要求、修改偏好、纠错信息和长期记忆候选，再映射到用户画像维度，生成可供用户确认的候选规则。确认后的规则可写入用户 Profile，用于后续任务中的个性化响应。

## 核心流程

```text
对话输入 -> 行为分类 -> 特征提取 -> 维度映射 -> 规则生成 -> 用户确认 -> 画像更新
```

各模块职责如下：

| 模块 | 输入 | 输出 |
| --- | --- | --- |
| 对话输入 | 原始多轮对话记录，包括用户消息、助手回复和历史上下文 | 按 session / turn 整理后的标准化对话数据 |
| 行为分类 | 每轮用户消息、助手上下文和历史对话信息 | 每轮对话对应的 dialogue_acts 行为标签 |
| 特征提取 | 已标注行为标签的对话轮次及其具体内容 | 用户偏好、任务要求、纠错信息和长期记忆候选 |
| 维度映射 | 抽取出的偏好特征和记忆候选 | 归类到 Profile 维度下的结构化特征 |
| 规则生成 | Profile 维度特征及来源对话片段 | 候选规则和可追溯证据链 |
| 用户确认 | 候选规则及其证据说明 | 用户确认后的个性化规则，用于更新用户画像 |

## 目录结构

```text
.
├── main.py                      # 命令行入口
├── pipeline.py                  # 核心流水线编排
├── scheduler.py                 # 批处理入口
├── jsonl_to_dialogues.py        # 原始 JSONL 对话转换
├── config/
│   └── settings.yaml            # 模型、场景与存储配置
├── core/
│   ├── dialogue_act_classifier.py
│   ├── feature_extractor.py
│   ├── memory_extractor.py
│   ├── dimension_mapper.py
│   ├── notification.py
│   ├── profile_manager.py
│   └── llm_client.py
├── models/
│   ├── dialogue.py
│   └── profile.py
├── dialogues/                   # 示例或待处理对话数据
└── data_cache/                  # 中间结果、候选规则与待确认内容
```

## 环境准备

建议使用 Python 3.10 及以上版本。

安装依赖：

```bash
pip install openai pyyaml
```

配置模型 API Key：

```bash
# Windows PowerShell
$env:DEEPSEEK_API_KEY="your_api_key"

# 持久化到当前 Windows 用户（执行后请重新打开终端）
setx DEEPSEEK_API_KEY "your_api_key"

# macOS / Linux
export DEEPSEEK_API_KEY="your_api_key"
```

模型服务、默认模型、数据目录等配置位于 `config/settings.yaml`。

## 使用方式

对指定场景运行完整流水线：

```bash
python main.py profile meeting_notes
```

扫描 `dialogues/` 目录，对所有场景运行流水线：

```bash
python main.py all
```

执行批处理：

```bash
python main.py batch
```

直接读取测试对话数据：

```bash
python main.py testdata meeting_notes
```

处理用户对候选规则的确认回复：

```bash
python main.py reply default
```

## 数据格式

对话文件建议命名为：

```text
{profile_name}_dialogues.json
```

例如：

```text
meeting_notes_dialogues.json
leave_request_dialogues.json
email_reply_dialogues.json
weekly_report_dialogues.json
```

每个文件通常包含：

- `user_id`：用户标识
- `profile`：业务场景标识
- `sessions`：多轮会话列表
- `turns`：每个会话中的用户轮次、助手上下文和行为标签

## 输出结果

流水线运行后，主要结果会写入 `data_cache/`：

- `classified_acts_*.json`：对话行为分类结果
- `extracted_features_*.json`：特征抽取结果
- `candidate_rules_*.json`：候选规则及证据链
- `pending_*.json`：等待用户确认的规则内容

## 注意事项

- 不要将真实 API Key 写入 `config/settings.yaml`，请使用 `DEEPSEEK_API_KEY` 环境变量。
- `data_cache/` 中可能包含实验中间结果，公开仓库前请确认其中没有敏感业务数据。
- 如果对话数据来自真实用户，请先完成脱敏处理。
