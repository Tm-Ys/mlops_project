import requests
import json

API_URL = "http://localhost:5001"


def chat(messages, max_new_tokens=256, temperature=0.7):
    resp = requests.post(
        f"{API_URL}/predict",
        json={
            "messages": messages,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
        },
        timeout=60,
    )
    return resp.json()


def test_health():
    resp = requests.get(f"{API_URL}/health", timeout=5)
    print(f"[health] {resp.json()}")


def test_chat():
    tests = [
        {"role": "user", "content": "你好，请介绍一下你自己"},
        {"role": "user", "content": "什么是机器学习？"},
        {"role": "user", "content": "推荐一些中国的美食"},
    ]
    for msg in tests:
        print(f"\n>>> {msg['content']}")
        result = chat([msg])
        print(f"<<< {result.get('response', 'ERROR')}")
        print(f"    usage: {result.get('usage', {})}")


if __name__ == "__main__":
    print(f"Testing API at {API_URL}")
    test_health()
    test_chat()
