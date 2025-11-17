#!/usr/bin/env python3
from google import genai
import time, os
API_KEY = os.environ.get('GEMINI_API_KEY', '')
if not API_KEY:
    print('请设置环境变量 GEMINI_API_KEY')
    exit(1)
client = genai.Client(api_key=API_KEY)
print('测试 Gemini API 连接...')
start_time = time.time()
try:
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents='你好,请回复"测试成功"',
    )
    elapsed = time.time() - start_time
    print(f'成功! 耗时: {elapsed:.2f}秒')
    print('响应:', response.text)
except Exception as e:
    elapsed = time.time() - start_time
    print(f'失败! 耗时: {elapsed:.2f}秒')
    print('错误:', e)
