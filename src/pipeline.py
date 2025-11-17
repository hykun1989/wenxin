"""Full pipeline: emotion recognition -> intent understanding -> behavior-tree controller -> response generation -> safety check
Uses LLMInterface (Gemini) for semantic tasks. If Gemini API key not provided, falls back to mock responses.
"""
from src.llm_interface import LLMInterface, build_prompt
from src.safety import check_safety
import yaml, os

class Pipeline:
    def __init__(self, config_path='config.yaml'):
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        self.cfg = cfg
        self.llm = LLMInterface(cfg)

    def analyze_emotion(self, text: str):
        # Use LLM to classify emotion and intensity and extract keywords
        prompt = (
            f"请对下面的用户语句进行情绪分析，输出 JSON 格式，包含 fields: emotion (one of: joy, anger, sadness, fear, neutral), "
            f"intensity (0-1 数值), keywords (列出 3 个关键词)。\\n\n用户语句：\n{text}\n\n"
            "要求只输出 JSON，不要多余说明。"
        )
        resp = self.llm.generate(prompt, max_tokens=200, temperature=0.0)
        # try parse JSON
        import json
        try:
            parsed = json.loads(resp)
        except Exception:
            # fallback: simple heuristic
            parsed = {'emotion': 'neutral', 'intensity': 0.2, 'keywords': [] , 'raw': resp}
        return parsed

    def analyze_intent(self, text: str):
        prompt = (
            f"请对下面用户语句进行意图识别，输出 JSON，包含: topic (如: 睡眠/抑郁/焦虑/人际), phase (initial/mid/closure), goals (用户意图短句列表) 。\\n\n用户语句：\n{text}\n\n只输出 JSON 格式。"
        )
        resp = self.llm.generate(prompt, max_tokens=200, temperature=0.0)
        import json
        try:
            parsed = json.loads(resp)
        except Exception:
            parsed = {'topic':'general', 'phase':'initial', 'goals':[], 'raw': resp}
        return parsed

    def decide_behavior_node(self, emotion_info: dict, intent_info: dict):
        # Basic decision rules mapping emotion+phase -> node
        emotion = emotion_info.get('emotion','neutral')
        phase = intent_info.get('phase','initial')
        # rules
        if emotion in ('sadness','fear') or emotion_info.get('intensity',0) > 0.6:
            return 'Empathy'
        if phase == 'initial':
            return 'Listen'
        if phase == 'mid':
            return 'Guide'
        return 'Closure'

    def generate_response(self, context: list, behavior_node: str):
        ctx_text = '\n'.join(context[-6:])
        prompt = build_prompt(ctx_text, behavior_node, safety_instructions='不要做医学诊断；若检测到自伤自杀倾向，请建议联系专业救助。')
        resp = self.llm.generate(prompt, max_tokens=300, temperature=0.7)
        return resp

    def run_once(self, user_input: str, context: list = None):
        if context is None:
            context = [user_input]
        else:
            context = context + [user_input]
        emotion = self.analyze_emotion(user_input)
        intent = self.analyze_intent(user_input)
        node = self.decide_behavior_node(emotion, intent)
        reply = self.generate_response(context, node)
        safe, reason = check_safety(reply)
        if not safe:
            return {'reply':'对不起，我无法就此话题提供建议。请联系专业人员。', 'node': node, 'safe': False, 'reason': reason, 'emotion': emotion, 'intent': intent}
        return {'reply': reply, 'node': node, 'safe': True, 'emotion': emotion, 'intent': intent}

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--text', required=False)
    args = parser.parse_args()
    p = Pipeline(args.config)
    if args.text:
        out = p.run_once(args.text, context=[])
        import pprint
        pprint.pprint(out)
    else:
        print('Run interactive demo. Type exit to quit')
        ctx = []
        while True:
            txt = input('You: ')
            if txt.strip().lower() in ('exit','quit'):
                break
            res = p.run_once(txt, context=ctx)
            print('Bot:', res['reply'])
            ctx.append('User: '+txt)
            ctx.append('Bot: '+res['reply'])
