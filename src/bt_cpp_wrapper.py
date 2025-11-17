"""Placeholder wrapper to call an external BehaviorTree.CPP executable or HTTP server.
It provides two modes:
- subprocess: call a compiled BT binary with JSON file path as argument
- http: call a local BT engine HTTP endpoint (if available)
This is a lightweight adapter; actual integration requires building BT engine on target device.
"""

import os, subprocess, json, requests
from typing import Dict

def call_subprocess(bt_binary: str, tree_json_path: str, timeout: int = 10) -> Dict:
    if not os.path.exists(bt_binary):
        raise FileNotFoundError('BT binary not found: ' + bt_binary)
    proc = subprocess.run([bt_binary, tree_json_path], capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f'BT binary failed: {proc.stderr}')
    # expect JSON on stdout
    return json.loads(proc.stdout)

def call_http(bt_endpoint: str, tree_json: Dict, timeout: int = 10) -> Dict:
    resp = requests.post(bt_endpoint, json=tree_json, timeout=timeout)
    resp.raise_for_status()
    return resp.json()
