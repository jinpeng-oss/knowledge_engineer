from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Type

import requests
from pydantic import BaseModel, ValidationError

from app.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class OpenAICompatibleAdapter:
    settings: Settings
    _llm_semaphore: threading.BoundedSemaphore = field(init=False, repr=False)
    _embed_semaphore: threading.BoundedSemaphore = field(init=False, repr=False)
    _chat_cooldown_until: float = field(default=0.0, init=False, repr=False)
    _chat_cooldown_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        llm_limit = max(1, int(self.settings.llm_max_concurrency))
        embed_limit = max(1, int(self.settings.llm_embed_max_concurrency))
        self._llm_semaphore = threading.BoundedSemaphore(llm_limit)
        self._embed_semaphore = threading.BoundedSemaphore(embed_limit)
        if self._base_url().endswith("/v1"):
            logger.warning(
                "LLM_BASE_URL appears to include '/v1'. Adapter will normalize duplicate '/v1' paths automatically."
            )
        if self._base_url(for_embedding=True).endswith("/v1"):
            logger.warning(
                "LLM_EMBED_BASE_URL appears to include '/v1'. Adapter will normalize duplicate '/v1' paths automatically."
            )

    def _base_url(self, *, for_embedding: bool = False) -> str:
        if for_embedding and self.settings.llm_embed_base_url:
            return self.settings.llm_embed_base_url.rstrip("/")
        return self.settings.llm_base_url.rstrip("/")

    def _headers(self, *, for_embedding: bool = False) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if for_embedding:
            if self.settings.llm_embed_api_key:
                api_key = self.settings.llm_embed_api_key
            elif self.settings.llm_embed_base_url:
                # Explicitly separated embedding endpoint without dedicated key.
                api_key = ""
            else:
                api_key = self.settings.llm_api_key
        else:
            api_key = self.settings.llm_api_key
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _build_url(self, path: str, *, for_embedding: bool = False) -> str:
        base = self._base_url(for_embedding=for_embedding)
        if base.endswith("/v1") and path.startswith("/v1/"):
            base = base[: -len("/v1")].rstrip("/")
        return f"{base}{path}"

    def _request(
        self,
        path: str,
        payload: Dict[str, Any],
        *,
        timeout_s: int | None = None,
        max_retries: int | None = None,
        for_embedding: bool = False,
    ) -> Dict[str, Any]:
        last_error: Exception | None = None
        url = self._build_url(path, for_embedding=for_embedding)
        timeout = timeout_s if timeout_s is not None else self.settings.llm_timeout
        retries = max_retries if max_retries is not None else self.settings.llm_max_retries
        for attempt in range(retries + 1):
            attempt_start = time.perf_counter()
            try:
                semaphore = self._embed_semaphore if for_embedding else self._llm_semaphore
                with semaphore:
                    with requests.Session() as session:
                        session.trust_env = False
                        response = session.post(
                            url,
                            headers=self._headers(for_embedding=for_embedding),
                            json=payload,
                            timeout=timeout,
                        )
                response.raise_for_status()
                elapsed_ms = (time.perf_counter() - attempt_start) * 1000
                if elapsed_ms >= 1500:
                    logger.info(
                        "LLM request ok path=%s status=%s attempt=%s/%s elapsed_ms=%.1f",
                        path,
                        response.status_code,
                        attempt + 1,
                        retries + 1,
                        elapsed_ms,
                    )
                return response.json()
            except requests.HTTPError as exc:
                last_error = exc
                wait_s = 0.4 * (attempt + 1)
                elapsed_ms = (time.perf_counter() - attempt_start) * 1000
                status = exc.response.status_code if exc.response is not None else "unknown"
                body_preview = self._error_body_preview(exc)
                if path == "/v1/chat/completions" and isinstance(status, int) and status >= 500:
                    self._activate_chat_cooldown(
                        reason=f"status={status}, body={body_preview}",
                    )
                logger.warning(
                    "LLM request failed (attempt %s/%s, timeout=%ss, path=%s, status=%s, elapsed_ms=%.1f): %s body=%s",
                    attempt + 1,
                    retries + 1,
                    timeout,
                    path,
                    status,
                    elapsed_ms,
                    exc,
                    body_preview,
                )
                if attempt < retries:
                    time.sleep(wait_s)
            except Exception as exc:
                curl_data = self._request_with_curl(
                    url=url,
                    payload=payload,
                    timeout_s=timeout,
                    for_embedding=for_embedding,
                )
                if curl_data is not None:
                    elapsed_ms = (time.perf_counter() - attempt_start) * 1000
                    logger.info(
                        "LLM request ok via curl fallback path=%s attempt=%s/%s elapsed_ms=%.1f",
                        path,
                        attempt + 1,
                        retries + 1,
                        elapsed_ms,
                    )
                    return curl_data
                last_error = exc
                wait_s = 0.4 * (attempt + 1)
                elapsed_ms = (time.perf_counter() - attempt_start) * 1000
                logger.warning(
                    "LLM request failed (attempt %s/%s, timeout=%ss, path=%s, elapsed_ms=%.1f): %s",
                    attempt + 1,
                    retries + 1,
                    timeout,
                    path,
                    elapsed_ms,
                    exc,
                )
                if attempt < retries:
                    time.sleep(wait_s)
        assert last_error is not None
        logger.error(
            "LLM request exhausted retries path=%s retries=%s timeout=%ss error=%s",
            path,
            retries + 1,
            timeout,
            last_error,
        )
        raise last_error

    def _request_with_curl(
        self,
        *,
        url: str,
        payload: Dict[str, Any],
        timeout_s: int,
        for_embedding: bool,
    ) -> Dict[str, Any] | None:
        headers = self._headers(for_embedding=for_embedding)
        cmd = [
            "curl",
            "-sS",
            "-X",
            "POST",
            url,
            "-H",
            "Content-Type: application/json",
            "--data-binary",
            "@-",
            "-w",
            "\n%{http_code}",
        ]
        auth_header = headers.get("Authorization")
        if auth_header:
            cmd[5:5] = ["-H", f"Authorization: {auth_header}"]
        try:
            completed = subprocess.run(
                cmd,
                input=json.dumps(payload, ensure_ascii=False),
                text=True,
                capture_output=True,
                timeout=max(int(timeout_s) + 5, 10),
                check=False,
            )
        except Exception as exc:
            logger.warning("LLM curl fallback failed before response: %s", type(exc).__name__)
            return None
        if completed.returncode != 0:
            stderr = (completed.stderr or "").strip()
            logger.warning("LLM curl fallback failed rc=%s stderr=%s", completed.returncode, stderr[:300])
            return None
        stdout = completed.stdout or ""
        if "\n" not in stdout:
            logger.warning("LLM curl fallback returned malformed output")
            return None
        body, status_text = stdout.rsplit("\n", 1)
        try:
            status = int(status_text.strip())
        except ValueError:
            logger.warning("LLM curl fallback returned non-numeric status=%s", status_text[:80])
            return None
        if status >= 400:
            logger.warning("LLM curl fallback HTTP status=%s body=%s", status, body[:500])
            return None
        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            logger.warning("LLM curl fallback JSON decode failed: %s body=%s", exc, body[:300])
            return None

    def embed(self, texts: Sequence[str], expected_dim: int | None = None) -> List[List[float]]:
        if not texts:
            return []
        fallback_dim = (
            int(expected_dim)
            if expected_dim and expected_dim > 0
            else int(self.settings.llm_embed_dim) if self.settings.llm_embed_dim > 0 else 128
        )
        if not self.settings.llm_embed_model:
            if not self.settings.llm_embed_allow_fallback:
                raise RuntimeError("LLM_EMBED_MODEL is empty and embedding fallback is disabled")
            return [self._fallback_embedding(text, dim=fallback_dim) for text in texts]

        texts_list = list(texts)
        try:
            batch_size = max(0, int(self.settings.llm_embed_batch_size))
            if batch_size and batch_size < len(texts_list):
                embeddings: List[List[float]] = []
                for offset in range(0, len(texts_list), batch_size):
                    chunk = texts_list[offset : offset + batch_size]
                    embeddings.extend(self._embed_remote(chunk, expected_dim=expected_dim))
                return embeddings
            return self._embed_remote(texts_list, expected_dim=expected_dim)
        except ValueError as exc:
            if not self.settings.llm_embed_allow_fallback:
                raise
            logger.warning("Embedding output incompatible (%s), using fallback embedding.", exc)
            return [self._fallback_embedding(text, dim=fallback_dim) for text in texts]
        except Exception:
            if not self.settings.llm_embed_allow_fallback:
                raise
            logger.exception("Embedding API failed, using fallback embedding.")
            return [self._fallback_embedding(text, dim=fallback_dim) for text in texts]

    def _embed_remote(self, texts: Sequence[str], expected_dim: int | None = None) -> List[List[float]]:
        data = self._request(
            "/v1/embeddings",
            {
                "model": self.settings.llm_embed_model,
                "input": list(texts),
            },
            timeout_s=self.settings.llm_embed_timeout,
            max_retries=self.settings.llm_embed_max_retries,
            for_embedding=True,
        )
        embeddings = [item["embedding"] for item in data.get("data", [])]
        if len(embeddings) != len(texts):
            raise ValueError("Embedding count mismatch")
        if expected_dim is not None:
            for idx, embedding in enumerate(embeddings):
                if len(embedding) != expected_dim:
                    raise ValueError(
                        f"Embedding dimension mismatch at index {idx}: "
                        f"expected {expected_dim}, got {len(embedding)}"
                    )
        return embeddings

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        response_format: Dict[str, Any] | None = None,
        *,
        timeout_s: int | None = None,
        max_retries: int | None = None,
    ) -> str:
        if not self.settings.llm_chat_model:
            raise RuntimeError("LLM_CHAT_MODEL is empty")
        cooldown_remaining = self._chat_cooldown_remaining()
        if cooldown_remaining > 0:
            raise RuntimeError(
                f"LLM chat cooldown active, skip remote chat for {cooldown_remaining:.1f}s"
            )

        payload: Dict[str, Any] = {
            "model": self.settings.llm_chat_model,
            "messages": messages,
            "temperature": temperature,
        }
        if response_format:
            payload["response_format"] = response_format

        data = self._request(
            "/v1/chat/completions",
            payload,
            timeout_s=timeout_s if timeout_s is not None else self.settings.llm_chat_timeout,
            max_retries=max_retries if max_retries is not None else self.settings.llm_chat_max_retries,
        )
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError("No choices returned by model")
        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            # Some gateways return content parts.
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        return str(content).strip()

    def chat_json(
        self,
        schema_model: Type[BaseModel],
        user_prompt: str,
        system_prompt: str,
        *,
        timeout_s: int | None = None,
        max_retries: int | None = None,
        validation_retries: int | None = None,
    ) -> BaseModel:
        schema = schema_model.model_json_schema()
        schema_text = json.dumps(schema, ensure_ascii=False)

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    "请仅输出一个JSON对象，不要输出Markdown。"
                    f"\n输出必须符合此JSON Schema：{schema_text}"
                    f"\n任务：{user_prompt}"
                ),
            },
        ]

        rounds = validation_retries if validation_retries is not None else self.settings.llm_max_retries
        last_exc: Exception | None = None
        for _ in range(rounds + 1):
            try:
                output = self._chat_json_completion(
                    messages=messages,
                    timeout_s=timeout_s,
                    max_retries=max_retries,
                )
                parsed = json.loads(output)
                return schema_model.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError) as exc:
                last_exc = exc
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "上一次输出不符合JSON schema，请修复并仅输出合法JSON对象。"
                            f"错误信息：{str(exc)}"
                        ),
                    }
                )
            except (RuntimeError, requests.RequestException):
                raise

        if last_exc is None:
            raise RuntimeError("Unknown chat_json failure")
        raise last_exc

    def _chat_json_completion(
        self,
        *,
        messages: List[Dict[str, str]],
        timeout_s: int | None,
        max_retries: int | None,
    ) -> str:
        try:
            return self.chat_completion(
                messages=messages,
                temperature=0.1,
                response_format={"type": "json_object"},
                timeout_s=timeout_s,
                max_retries=max_retries,
            )
        except requests.HTTPError as exc:
            if not self._needs_response_format_fallback(exc):
                raise
            logger.warning(
                "chat_json response_format fallback path=/v1/chat/completions reason=%s",
                self._error_body_preview(exc),
            )
            return self.chat_completion(
                messages=messages,
                temperature=0.1,
                response_format=None,
                timeout_s=timeout_s,
                max_retries=max_retries,
            )

    @staticmethod
    def _error_body_preview(exc: requests.HTTPError) -> str:
        if exc.response is None:
            return "no_response_body"
        text = (exc.response.text or "").replace("\n", " ").strip()
        if len(text) > 500:
            return text[:500] + "...(truncated)"
        return text or "empty_body"

    @classmethod
    def _needs_response_format_fallback(cls, exc: requests.HTTPError) -> bool:
        if exc.response is None:
            return False
        if exc.response.status_code != 400:
            return False
        body = cls._error_body_preview(exc).lower()
        hints = (
            "response_format",
            "json_object",
            "unsupported",
            "not support",
            "invalid parameter",
            "unknown field",
        )
        return any(h in body for h in hints)

    def _activate_chat_cooldown(self, *, reason: str) -> None:
        cooldown_s = max(0, int(self.settings.llm_chat_cooldown_s))
        if cooldown_s <= 0:
            return
        until = time.time() + cooldown_s
        with self._chat_cooldown_lock:
            if until > self._chat_cooldown_until:
                self._chat_cooldown_until = until
                logger.warning(
                    "LLM chat cooldown activated for %ss due to upstream instability: %s",
                    cooldown_s,
                    reason,
                )

    def _chat_cooldown_remaining(self) -> float:
        with self._chat_cooldown_lock:
            remaining = self._chat_cooldown_until - time.time()
        return remaining if remaining > 0 else 0.0

    @staticmethod
    def _fallback_embedding(text: str, dim: int = 128) -> List[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        values = [((digest[i % len(digest)] / 255.0) * 2 - 1) for i in range(dim)]
        norm = sum(v * v for v in values) ** 0.5
        if norm == 0:
            return values
        return [v / norm for v in values]


def to_jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    return value
