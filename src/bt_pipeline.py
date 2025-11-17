"""Behavior tree pipeline: generate JSON schema from Python objects, load JSON, and execute nodes.
Each node can reference a prompt template; execution uses LLMInterface to generate content for nodes.
"""

import json, os
from typing import Dict
from src.llm_interface import LLMInterface, build_prompt

def save_tree_json(tree_dict: Dict, path: str):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(tree_dict, f, ensure_ascii=False, indent=2)

def load_tree_json(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

class BTPipeline:
    def __init__(self, config: Dict):
        self.config = config
        self.llm = LLMInterface(config)

    def execute(self, tree_json: Dict, start_node='Greeting', context=[]):
        nodes = {n['name']: n for n in tree_json.get('nodes', [])}
        current = start_node
        state = {'context': context}
        history = []
        while current:
            node = nodes.get(current)
            if node is None:
                history.append({'node': current, 'reply': '[ERROR] node not found'})
                break
            behavior_node = node.get('behavior', current)
            prompt_template = node.get('prompt_template', '')
            # build prompt: if template provided, format with context
            ctx_text = '\n'.join(state.get('context',[]))
            if prompt_template:
                prompt = prompt_template.replace('{context}', ctx_text).replace('{behavior_node}', behavior_node)
            else:
                prompt = build_prompt(ctx_text, behavior_node, safety_instructions='不要诊断')
            try:
                reply = self.llm.generate(prompt, max_tokens=node.get('max_tokens',256), temperature=node.get('temperature',0.7))
            except Exception as e:
                reply = f'[LLM ERROR] {e}'
            history.append({'node': current, 'reply': reply})
            # update context
            state['context'].append(reply)
            # determine next
            current = node.get('next')
        return history

# Example JSON tree template generator
def example_tree():
    tree = {
        'nodes': [
            {'name':'Greeting','behavior':'Greeting','prompt_template':'你好，我是陪伴助手。{context}','next':'Listen'},
            {'name':'Listen','behavior':'Listen','prompt_template':'请告诉我更多：{context}','next':'Empathy'},
            {'name':'Empathy','behavior':'Empathy','prompt_template':'我理解你的感受：{context}','next':'Guide'},
            {'name':'Guide','behavior':'Guide','prompt_template':'我们可以尝试放松练习：{context}','next':'Closure'},
            {'name':'Closure','behavior':'Closure','prompt_template':'谢谢分享：{context}','next':None}
        ]
    }
    return tree
