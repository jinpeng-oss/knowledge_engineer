from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv


load_dotenv()


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "http://127.0.0.1:8000"))
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    llm_embed_base_url: str = field(default_factory=lambda: os.getenv("LLM_EMBED_BASE_URL", "").strip())
    llm_embed_api_key: str = field(default_factory=lambda: os.getenv("LLM_EMBED_API_KEY", "").strip())
    llm_chat_model: str = field(default_factory=lambda: os.getenv("LLM_CHAT_MODEL", ""))
    llm_embed_model: str = field(default_factory=lambda: os.getenv("LLM_EMBED_MODEL", ""))
    llm_embed_dim: int = field(default_factory=lambda: int(os.getenv("LLM_EMBED_DIM", "4096")))
    llm_timeout: int = field(default_factory=lambda: int(os.getenv("LLM_TIMEOUT", "60")))
    llm_max_retries: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "2")))
    llm_max_concurrency: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_CONCURRENCY", "5")))
    llm_embed_timeout: int = field(default_factory=lambda: int(os.getenv("LLM_EMBED_TIMEOUT", "20")))
    llm_embed_max_retries: int = field(default_factory=lambda: int(os.getenv("LLM_EMBED_MAX_RETRIES", "0")))
    llm_embed_max_concurrency: int = field(
        default_factory=lambda: int(os.getenv("LLM_EMBED_MAX_CONCURRENCY", os.getenv("LLM_MAX_CONCURRENCY", "5")))
    )
    llm_embed_batch_size: int = field(default_factory=lambda: int(os.getenv("LLM_EMBED_BATCH_SIZE", "0")))
    llm_embed_allow_fallback: bool = field(
        default_factory=lambda: _as_bool(os.getenv("LLM_EMBED_ALLOW_FALLBACK"), True)
    )
    llm_chat_timeout: int = field(default_factory=lambda: int(os.getenv("LLM_CHAT_TIMEOUT", "60")))
    llm_chat_max_retries: int = field(default_factory=lambda: int(os.getenv("LLM_CHAT_MAX_RETRIES", "2")))
    llm_chat_cooldown_s: int = field(default_factory=lambda: int(os.getenv("LLM_CHAT_COOLDOWN_S", "45")))
    llm_graph_intent_timeout: int = field(
        default_factory=lambda: int(os.getenv("LLM_GRAPH_INTENT_TIMEOUT", "240"))
    )
    llm_day_planner_timeout: int = field(
        default_factory=lambda: int(os.getenv("LLM_DAY_PLANNER_TIMEOUT", "240"))
    )

    data_root: Path = field(
        default_factory=lambda: Path(os.getenv("DATA_ROOT", "慢病食养知识图谱构建可用数据"))
    )
    runtime_dir: Path = field(default_factory=lambda: Path(os.getenv("RUNTIME_DIR", "data/runtime")))
    memory_file: Path = field(
        default_factory=lambda: Path(os.getenv("MEMORY_FILE", "data/runtime/preference_memory.json"))
    )
    plan_store_file: Path = field(
        default_factory=lambda: Path(os.getenv("PLAN_STORE_FILE", "data/runtime/plan_store.json"))
    )

    use_llm_refinement: bool = field(
        default_factory=lambda: _as_bool(os.getenv("USE_LLM_REFINEMENT"), True)
    )
    use_react_planner: bool = field(default_factory=lambda: _as_bool(os.getenv("USE_REACT_PLANNER"), True))
    react_max_tool_calls_per_day: int = field(
        default_factory=lambda: int(os.getenv("REACT_MAX_TOOL_CALLS_PER_DAY", "9"))
    )
    react_tool_top_k: int = field(default_factory=lambda: int(os.getenv("REACT_TOOL_TOP_K", "48")))
    use_pdf_evidence: bool = field(default_factory=lambda: _as_bool(os.getenv("USE_PDF_EVIDENCE"), True))
    top_k_retrieval: int = field(default_factory=lambda: int(os.getenv("TOP_K_RETRIEVAL", "36")))
    rrf_k: int = field(default_factory=lambda: int(os.getenv("RRF_K", "60")))
    vector_cache_enabled: bool = field(default_factory=lambda: _as_bool(os.getenv("VECTOR_CACHE_ENABLED"), True))
    vector_cache_dir: Path = field(
        default_factory=lambda: Path(os.getenv("VECTOR_CACHE_DIR", "data/runtime/vector_cache"))
    )
    vector_cache_force_rebuild: bool = field(
        default_factory=lambda: _as_bool(os.getenv("VECTOR_CACHE_FORCE_REBUILD"), False)
    )
    artifact_cache_enabled: bool = field(
        default_factory=lambda: _as_bool(os.getenv("ARTIFACT_CACHE_ENABLED"), True)
    )
    artifact_cache_dir: Path = field(
        default_factory=lambda: Path(os.getenv("ARTIFACT_CACHE_DIR", "data/runtime/artifact_cache"))
    )
    artifact_cache_force_rebuild: bool = field(
        default_factory=lambda: _as_bool(os.getenv("ARTIFACT_CACHE_FORCE_REBUILD"), False)
    )

    graph_backend: str = field(default_factory=lambda: os.getenv("GRAPH_BACKEND", "memory"))
    neo4j_uri: str = field(default_factory=lambda: os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687"))
    neo4j_user: str = field(default_factory=lambda: os.getenv("NEO4J_USER", "neo4j"))
    neo4j_password: str = field(default_factory=lambda: os.getenv("NEO4J_PASSWORD", ""))
    neo4j_database: str = field(default_factory=lambda: os.getenv("NEO4J_DATABASE", "neo4j"))
    neo4j_import_on_start: bool = field(
        default_factory=lambda: _as_bool(os.getenv("NEO4J_IMPORT_ON_START"), False)
    )
    neo4j_clear_on_import: bool = field(
        default_factory=lambda: _as_bool(os.getenv("NEO4J_CLEAR_ON_IMPORT"), False)
    )
    cors_allow_origins_raw: str = field(default_factory=lambda: os.getenv("CORS_ALLOW_ORIGINS", "*"))

    @property
    def structured_data_dir(self) -> Path:
        return self.data_root / "结构化数据"

    @property
    def unstructured_data_dir(self) -> Path:
        return self.data_root / "非结构化数据"

    @property
    def cors_allow_origins(self) -> list[str]:
        raw = self.cors_allow_origins_raw.strip()
        if not raw or raw == "*":
            return ["*"]
        return [item.strip() for item in raw.split(",") if item.strip()]


def get_settings() -> Settings:
    settings = Settings()
    settings.runtime_dir.mkdir(parents=True, exist_ok=True)
    settings.memory_file.parent.mkdir(parents=True, exist_ok=True)
    settings.plan_store_file.parent.mkdir(parents=True, exist_ok=True)
    settings.vector_cache_dir.mkdir(parents=True, exist_ok=True)
    settings.artifact_cache_dir.mkdir(parents=True, exist_ok=True)
    return settings
