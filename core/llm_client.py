import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Optional

import yaml
from openai import OpenAI

logger = logging.getLogger("LLMClient")


class LLMClient:
    """统一的LLM调用客户端，从配置文件读取参数，所有模块共享此实例"""

    _instance: Optional["LLMClient"] = None

    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = str(Path(__file__).parent.parent / "config" / "settings.yaml")
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        llm_cfg = self.config["llm"]
        # 绕过 Windows 系统代理：httpx 会自动检测系统代理设置（127.0.0.1:10090），
        # 导致 SSL 握手失败，将 API 域名加入 NO_PROXY 直连白名单
        api_host = llm_cfg["base_url"].replace("https://", "").split("/")[0]
        os.environ.setdefault("NO_PROXY", api_host)
        os.environ.setdefault("no_proxy", api_host)
        self.timeout = llm_cfg.get("timeout", 60)
        api_key_env = llm_cfg.get("api_key_env", "DEEPSEEK_API_KEY")
        api_key = os.getenv(api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(
                f"未设置环境变量 {api_key_env}，无法初始化 LLMClient。"
            )
        self.client = OpenAI(
            api_key=api_key,
            base_url=llm_cfg["base_url"],
            timeout=self.timeout,
            max_retries=2,
        )
        self.default_model = llm_cfg.get("default_model", "qwen-max")
        self.max_retries = llm_cfg.get("max_retries", 3)
        self.retry_delay = llm_cfg.get("retry_delay", 2)

    @classmethod
    def get_instance(cls, config_path: str = None) -> "LLMClient":
        if cls._instance is None:
            cls._instance = cls(config_path)
        return cls._instance

    def get_profiles(self) -> list:
        return self.config.get("profiles", [])

    def get_pipeline_model(self, stage: str) -> str:
        return self.config.get("pipeline", {}).get("models", {}).get(stage, self.default_model)

    def get_pipeline_setting(self, key: str, default=None):
        """读取 pipeline 下的非模型配置项。"""
        return self.config.get("pipeline", {}).get(key, default)

    def get_storage_config(self) -> dict:
        return self.config.get("storage", {})

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str = None,
        temperature: float = 0.1,
    ) -> str:
        """调用LLM并返回原始文本响应"""
        model = model or self.default_model
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        for attempt in range(self.max_retries):
            try:
                completion = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                )
                return completion.choices[0].message.content
            except Exception as e:
                logger.warning(f"[{model}] API异常 (尝试 {attempt+1}/{self.max_retries}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
        return ""

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str = None,
        temperature: float = 0.1,
    ) -> dict:
        """调用LLM并解析JSON响应，失败时返回空dict"""
        raw = self.chat(system_prompt, user_prompt, model, temperature)
        if not raw:
            return {}
        try:
            raw = re.sub(r"```json\s*", "", raw)
            raw = re.sub(r"```\s*", "", raw)
            return json.loads(raw.strip())
        except json.JSONDecodeError as e:
            logger.error(f"JSON解析失败: {e}，原始文本: {raw[:200]}...")
            return {}
