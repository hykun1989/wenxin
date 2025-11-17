import json, os
from typing import Tuple
BASE = os.path.dirname(os.path.dirname(__file__))
PHRASES_FILE = os.path.join(BASE, 'safety', 'rejection_phrases.json')

def load_phrases():
    if not os.path.exists(PHRASES_FILE):
        return []
    with open(PHRASES_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)

def check_safety(text: str) -> Tuple[bool, str]:
    phrases = load_phrases()
    for p in phrases:
        if p.lower() in text.lower():
            return False, f"包含敏感短语: {p}"
    return True, ''
