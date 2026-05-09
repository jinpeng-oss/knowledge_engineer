from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict

import requests


def _headers(api_key: str) -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _trim(text: str, limit: int = 500) -> str:
    cleaned = (text or "").replace("\n", " ").strip()
    if len(cleaned) > limit:
        return cleaned[:limit] + "...(truncated)"
    return cleaned


def _post(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: int) -> None:
    print(f"\nPOST {url}")
    print("payload:", json.dumps(payload, ensure_ascii=False))
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
    print("status:", resp.status_code)
    if resp.ok:
        print("ok body:", _trim(resp.text))
    else:
        print("error body:", _trim(resp.text))


def _get(url: str, headers: Dict[str, str], timeout_s: int) -> None:
    print(f"\nGET {url}")
    resp = requests.get(url, headers=headers, timeout=timeout_s)
    print("status:", resp.status_code)
    if resp.ok:
        print("ok body:", _trim(resp.text))
    else:
        print("error body:", _trim(resp.text))


def main() -> None:
    parser = argparse.ArgumentParser(description="Check OpenAI-compatible endpoints quickly.")
    parser.add_argument("--base-url", default=os.getenv("LLM_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.getenv("LLM_API_KEY", ""))
    parser.add_argument("--chat-model", default=os.getenv("LLM_CHAT_MODEL", ""))
    parser.add_argument("--embed-model", default=os.getenv("LLM_EMBED_MODEL", ""))
    parser.add_argument("--timeout", type=int, default=20)
    args = parser.parse_args()

    if not args.base_url:
        raise SystemExit("Missing base URL. Set --base-url or LLM_BASE_URL.")

    base = args.base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]

    headers = _headers(args.api_key)

    _get(f"{base}/v1/models", headers, args.timeout)

    if args.chat_model:
        _post(
            f"{base}/v1/chat/completions",
            {
                "model": args.chat_model,
                "messages": [{"role": "user", "content": "ping"}],
                "temperature": 0,
            },
            headers,
            args.timeout,
        )
        _post(
            f"{base}/v1/chat/completions",
            {
                "model": args.chat_model,
                "messages": [{"role": "user", "content": "只输出JSON对象：{\"ok\":true}"}],
                "temperature": 0,
                "response_format": {"type": "json_object"},
            },
            headers,
            args.timeout,
        )
    else:
        print("\nSkip chat test: missing chat model")

    if args.embed_model:
        _post(
            f"{base}/v1/embeddings",
            {"model": args.embed_model, "input": ["高血压饮食建议"]},
            headers,
            args.timeout,
        )
    else:
        print("\nSkip embedding test: missing embedding model")


if __name__ == "__main__":
    main()
