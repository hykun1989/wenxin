"""LLM 接口抽象 - Gemini 实现。
使用 google.generativeai (genai) 客户端。
"""
from typing import Dict, Optional
import os, time
try:
    from google import genai
except Exception:
    genai = None

class GeminiInterface:
    def __init__(self, config: Dict):
        self.config = config
        model_cfg = config.get('model', {})
        self.api_key = model_cfg.get('api_key', os.environ.get('GEMINI_API_KEY', ''))
        self.model_name = model_cfg.get('base_model', 'gemini-2.5-flash')
        if genai is None:
            raise ImportError('google.generativeai not installed. pip install google-generativeai')
        self.client = genai.Client(api_key=self.api_key)

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7) -> str:
        try:
            start = time.time()
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                # temperature=0.6,
                # max_output_tokens=1024,
                # generation_config={
                #     "temperature": float(temperature),
                #     "max_output_tokens": int(max_tokens)
                # },
            )
            elapsed = time.time() - start
            print(f"[Gemini] response_time={elapsed:.2f}s")
            return response.text
        except Exception as e:
            print(f"[Gemini] error: {e}")
            raise

class LLMInterface:
    def __init__(self, config: Dict):
        provider = config.get('model', {}).get('api_provider', 'gemini').lower()
        if provider != 'gemini':
            raise NotImplementedError('Only gemini provider implemented in this repo version.')
        self.impl = GeminiInterface(config)

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7) -> str:
        return self.impl.generate(prompt, max_tokens=max_tokens, temperature=temperature)

def build_prompt(context: str, behavior_node: str, safety_instructions: Optional[str] = None) -> str:
    base = (
        f"你是一名专业的心理咨询师。当前行为阶段：{behavior_node}\n"
        f"对话历史：\n{context}\n\n"
        "请以温和、支持、非评判且不做医学诊断的方式回应用户。回复应体现共情并尝试引导用户积极应对情绪。"
    )
    if safety_instructions:
        base += f"\n安全约束：{safety_instructions}"
    base += "\n回复风格：简洁、真诚、避免专业术语，长度控制在20-120个字。"
    return base
