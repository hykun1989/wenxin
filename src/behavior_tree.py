"""简化的语义行为树实现（Python 版本）。
推荐在端侧使用 BehaviorTree.CPP 并通过 IPC/HTTP 与此控制层对接。
"""
from typing import Callable, Dict, Optional

class BehaviorNode:
    def __init__(self, name: str, action: Callable[[Dict], Dict], condition: Optional[Callable[[Dict], bool]] = None):
        self.name = name
        self.action = action
        self.condition = condition or (lambda state: True)

    def run(self, state: Dict) -> Dict:
        return self.action(state)

class BehaviorTree:
    def __init__(self, nodes: Dict[str, BehaviorNode], start_node: str = 'Greeting'):
        self.nodes = nodes
        self.current = start_node

    def step(self, state: Dict) -> Dict:
        node = self.nodes.get(self.current)
        if node is None:
            return {'reply': '[ERROR] Node not found', 'next': None}
        if not node.condition(state):
            return {'reply': '[SKIP] Condition not met', 'next': None}
        out = node.run(state)
        nxt = out.get('next')
        if nxt:
            self.current = nxt
        return out
