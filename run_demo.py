#!/usr/bin/env python3
"""Demo: run a sample conversation through the full pipeline.
Requires GEMINI_API_KEY env var for real Gemini calls. Otherwise, runs with mocked LLM outputs.
"""
import os
from src.pipeline import Pipeline
from src.llm_interface import LLMInterface
import yaml, json

# Load config
cfg_path = 'config.yaml'
with open(cfg_path, 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

# If GEMINI_API_KEY not set, monkeypatch LLMInterface.generate to return canned responses
if not os.environ.get('GEMINI_API_KEY'):
    print('GEMINI_API_KEY not set — using mock LLM outputs for demo')
    class MockLLM:
        def __init__(self, cfg):
            pass
        def generate(self, prompt, max_tokens=256, temperature=0.7):
            # simple heuristics to return JSON for emotion/intent prompts or text for reply
            if '情绪分析' in prompt or '情绪' in prompt and '{' in prompt:
                return '{"emotion":"sadness","intensity":0.8,"keywords":["失眠","压力"]}'
            if '意图识别' in prompt or '意图' in prompt:
                return '{"topic":"sleep","phase":"initial","goals":["表达困扰"]}'
            # otherwise return a supportive reply
            return '听起来你最近承受了不少压力，影响到了睡眠。我们可以先做一个放松练习，试试深呼吸好吗？'
    # monkeypatch Pipeline's llm
    p = Pipeline(cfg_path)
    p.llm = MockLLM(cfg)
else:
    p = Pipeline(cfg_path)

# run demo
user_texts = [
    '最近总是睡不着，工作压力很大，感觉特别难受。',
    '我已经好几周这样了，真的不知道怎么办。'
]
context = []
for t in user_texts:
    out = p.run_once(t, context=context)
    print('USER:', t)
    print('EMOTION:', out.get('emotion'))
    print('INTENT:', out.get('intent'))
    print('NODE:', out.get('node'))
    print('BOT:', out.get('reply'))
    print('---')
    # append to context
    context.append('User: ' + t)
    context.append('Bot: ' + out.get('reply'))
