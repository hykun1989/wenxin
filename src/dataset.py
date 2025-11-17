import json
from typing import List, Dict

def load_jsonl(path: str) -> List[Dict]:
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            data.append(json.loads(line))
    return data

def build_prompt_examples(data: List[Dict], max_examples: int = 1000):
    examples = []
    for i, item in enumerate(data):
        if i >= max_examples:
            break
        context = '\n'.join(item.get('context', []))
        prompt = f"对话历史:\n{context}\n请生成共情且建设性的回应。"
        examples.append({'prompt': prompt, 'response': item.get('response', '')})
    return examples
