import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

_BASE_DIR = Path(__file__).resolve().parent.parent
_env_path = _BASE_DIR / ".env"
if _env_path.exists():
    load_dotenv(dotenv_path=_env_path, override=True)
else:
    load_dotenv(find_dotenv(), override=True)


@dataclass
class Settings:
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.1-8b-instant"
    CHROMA_DB_DIR: str = "./chroma_db"
    CHROMA_COLLECTION_NAME: str = "advanced_hybrid_rag"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    TOP_K_RETRIEVAL: int = 4
    DENSE_K: int = 12
    SPARSE_K: int = 12
    RERANK_TOP_N: int = 4
    DENSE_WEIGHT: float = 0.5
    SPARSE_WEIGHT: float = 0.5
    TEMPERATURE: float = 0.1
    RERANK_MODEL: str = "ms-marco-TinyBERT-L-2-v2"
    DEVICE: str = "cpu"
    SCORE_THRESHOLD: float = 0.0
    MMR_DIVERSITY_WEIGHT: float = 0.0
    MAX_OUTPUT_TOKENS: int = 1024
    MAX_CONTEXT_CHARS: int = 12000
    LLM_TIMEOUT_SECONDS: float = 60.0
    LLM_MAX_RETRIES: int = 2
    MAX_QUERY_LENGTH: int = 500
    MAX_SESSION_QUERIES: int = 25
    RATE_LIMIT_SECONDS: float = 2.5
    DAILY_GLOBAL_QUERY_LIMIT: int = 150
    ENABLE_QUERY_CACHE: bool = True
    CACHE_TTL_SECONDS: float = 3600.0
    ENABLE_ADAPTIVE_RETRIEVAL: bool = True
    ENABLE_OCR_FALLBACK: bool = False
    ENABLE_PARENT_CONTEXT: bool = True
    LLM_PROVIDER: str = "groq"
    LLM_BASE_URL: str = ""
    LLM_API_KEY: str = ""
    LLM_MODEL: str = ""
    API_AUTH_TOKEN: str = ""
    CORS_ALLOW_ORIGINS: str = "*"
    API_RATE_LIMIT_RPM: int = 60
    MAX_JOB_AGE_SECONDS: float = 3600.0
    LOG_FORMAT: str = "text"
    PREWARM_ON_STARTUP: bool = False
    CACHE_SEMANTIC_THRESHOLD: float = 0.90
    VECTOR_BACKEND: str = "chroma"
    RERANKER_BACKEND: str = "flashrank"

    def __post_init__(self) -> None:
        self.ENABLE_QUERY_CACHE = os.getenv("ENABLE_QUERY_CACHE", "true").lower() in ("true", "1", "yes")
        self.CACHE_TTL_SECONDS = float(os.getenv("CACHE_TTL_SECONDS", self.CACHE_TTL_SECONDS))
        self.ENABLE_ADAPTIVE_RETRIEVAL = os.getenv("ENABLE_ADAPTIVE_RETRIEVAL", "true").lower() in ("true", "1", "yes")
        self.ENABLE_OCR_FALLBACK = os.getenv("ENABLE_OCR_FALLBACK", "false").lower() in ("true", "1", "yes")
        self.ENABLE_PARENT_CONTEXT = os.getenv("ENABLE_PARENT_CONTEXT", "true").lower() in ("true", "1", "yes")
        self.LLM_PROVIDER = os.getenv("LLM_PROVIDER", self.LLM_PROVIDER).strip().lower() or "groq"
        self.LLM_BASE_URL = os.getenv("LLM_BASE_URL", self.LLM_BASE_URL).strip().rstrip("/")
        self.LLM_API_KEY = os.getenv("LLM_API_KEY", self.LLM_API_KEY).strip()
        self.LLM_MODEL = os.getenv("LLM_MODEL", self.LLM_MODEL).strip()
        self.API_AUTH_TOKEN = os.getenv("API_AUTH_TOKEN", self.API_AUTH_TOKEN).strip()
        self.CORS_ALLOW_ORIGINS = os.getenv("CORS_ALLOW_ORIGINS", self.CORS_ALLOW_ORIGINS).strip() or "*"
        self.API_RATE_LIMIT_RPM = int(os.getenv("API_RATE_LIMIT_RPM", self.API_RATE_LIMIT_RPM))
        self.MAX_JOB_AGE_SECONDS = float(os.getenv("MAX_JOB_AGE_SECONDS", self.MAX_JOB_AGE_SECONDS))
        self.LOG_FORMAT = (os.getenv("LOG_FORMAT", self.LOG_FORMAT).strip().lower()) or "text"
        self.PREWARM_ON_STARTUP = os.getenv("PREWARM_ON_STARTUP", "false").lower() in ("true", "1", "yes")
        self.CACHE_SEMANTIC_THRESHOLD = float(os.getenv("CACHE_SEMANTIC_THRESHOLD", self.CACHE_SEMANTIC_THRESHOLD))
        self.VECTOR_BACKEND = (os.getenv("VECTOR_BACKEND", self.VECTOR_BACKEND).strip().lower()) or "chroma"
        self.RERANKER_BACKEND = (os.getenv("RERANKER_BACKEND", self.RERANKER_BACKEND).strip().lower()) or "flashrank"
        self.GROQ_API_KEY = os.getenv("GROQ_API_KEY", self.GROQ_API_KEY).strip()
        if not self.GROQ_API_KEY:
            try:
                import streamlit as st

                if hasattr(st, "secrets") and "GROQ_API_KEY" in st.secrets:
                    self.GROQ_API_KEY = str(st.secrets["GROQ_API_KEY"]).strip()
                    os.environ["GROQ_API_KEY"] = self.GROQ_API_KEY
            except Exception:
                pass
        self.GROQ_MODEL = os.getenv("GROQ_MODEL", self.GROQ_MODEL).strip()
        self.CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", self.CHROMA_DB_DIR)
        self.CHROMA_COLLECTION_NAME = os.getenv(
            "CHROMA_COLLECTION_NAME",
            self.CHROMA_COLLECTION_NAME,
        )
        self.EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", self.EMBEDDING_MODEL)

        self.CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", self.CHUNK_SIZE))
        self.CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", self.CHUNK_OVERLAP))
        self.TOP_K_RETRIEVAL = int(os.getenv("TOP_K_RETRIEVAL", self.TOP_K_RETRIEVAL))
        self.DENSE_K = int(os.getenv("DENSE_K", self.DENSE_K))
        self.SPARSE_K = int(os.getenv("SPARSE_K", self.SPARSE_K))
        self.RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", self.RERANK_TOP_N))

        self.DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", self.DENSE_WEIGHT))
        self.SPARSE_WEIGHT = float(os.getenv("SPARSE_WEIGHT", self.SPARSE_WEIGHT))
        self.TEMPERATURE = float(os.getenv("TEMPERATURE", self.TEMPERATURE))
        self.RERANK_MODEL = os.getenv("RERANK_MODEL", self.RERANK_MODEL).strip()
        self.DEVICE = os.getenv("DEVICE", self.DEVICE).strip()
        self.SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", self.SCORE_THRESHOLD))
        self.MMR_DIVERSITY_WEIGHT = float(os.getenv("MMR_DIVERSITY_WEIGHT", self.MMR_DIVERSITY_WEIGHT))
        self.MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", self.MAX_OUTPUT_TOKENS))
        self.MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", self.MAX_CONTEXT_CHARS))
        self.LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", self.LLM_TIMEOUT_SECONDS))
        self.LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", self.LLM_MAX_RETRIES))
        self.MAX_QUERY_LENGTH = int(os.getenv("MAX_QUERY_LENGTH", self.MAX_QUERY_LENGTH))
        self.MAX_SESSION_QUERIES = int(os.getenv("MAX_SESSION_QUERIES", self.MAX_SESSION_QUERIES))
        self.RATE_LIMIT_SECONDS = float(os.getenv("RATE_LIMIT_SECONDS", self.RATE_LIMIT_SECONDS))
        self.DAILY_GLOBAL_QUERY_LIMIT = int(os.getenv("DAILY_GLOBAL_QUERY_LIMIT", self.DAILY_GLOBAL_QUERY_LIMIT))

        self._validate()

    def _validate(self) -> None:
        if self.CHUNK_SIZE <= 0:
            raise ValueError("CHUNK_SIZE must be greater than zero.")
        if self.CHUNK_OVERLAP < 0:
            raise ValueError("CHUNK_OVERLAP must be zero or greater.")
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        if self.TOP_K_RETRIEVAL <= 0:
            raise ValueError("TOP_K_RETRIEVAL must be greater than zero.")
        if self.DENSE_K <= 0:
            raise ValueError("DENSE_K must be greater than zero.")
        if self.SPARSE_K <= 0:
            raise ValueError("SPARSE_K must be greater than zero.")
        if self.RERANK_TOP_N <= 0:
            raise ValueError("RERANK_TOP_N must be greater than zero.")
        if not (0.0 <= self.DENSE_WEIGHT <= 1.0):
            raise ValueError("DENSE_WEIGHT must be between 0.0 and 1.0.")
        if not (0.0 <= self.SPARSE_WEIGHT <= 1.0):
            raise ValueError("SPARSE_WEIGHT must be between 0.0 and 1.0.")
        if not (0.0 <= self.TEMPERATURE <= 2.0):
            raise ValueError("TEMPERATURE must be between 0.0 and 2.0.")
        if not (0.0 <= self.MMR_DIVERSITY_WEIGHT <= 1.0):
            raise ValueError("MMR_DIVERSITY_WEIGHT must be between 0.0 and 1.0.")
        if self.MAX_OUTPUT_TOKENS <= 0:
            raise ValueError("MAX_OUTPUT_TOKENS must be greater than zero.")
        if self.MAX_CONTEXT_CHARS <= 0:
            raise ValueError("MAX_CONTEXT_CHARS must be greater than zero.")
        if self.LLM_TIMEOUT_SECONDS <= 0:
            raise ValueError("LLM_TIMEOUT_SECONDS must be greater than zero.")
        if self.LLM_MAX_RETRIES < 0:
            raise ValueError("LLM_MAX_RETRIES cannot be negative.")
        if self.MAX_QUERY_LENGTH <= 0:
            raise ValueError("MAX_QUERY_LENGTH must be greater than zero.")
        if self.MAX_SESSION_QUERIES <= 0:
            raise ValueError("MAX_SESSION_QUERIES must be greater than zero.")
        if self.RATE_LIMIT_SECONDS < 0:
            raise ValueError("RATE_LIMIT_SECONDS cannot be negative.")
        if self.DAILY_GLOBAL_QUERY_LIMIT <= 0:
            raise ValueError("DAILY_GLOBAL_QUERY_LIMIT must be greater than zero.")
        if self.CACHE_TTL_SECONDS < 0:
            raise ValueError("CACHE_TTL_SECONDS cannot be negative.")
        if self.API_RATE_LIMIT_RPM < 0:
            raise ValueError("API_RATE_LIMIT_RPM cannot be negative.")
        if self.MAX_JOB_AGE_SECONDS < 0:
            raise ValueError("MAX_JOB_AGE_SECONDS cannot be negative.")
        if not (0.0 <= self.CACHE_SEMANTIC_THRESHOLD <= 1.0):
            raise ValueError("CACHE_SEMANTIC_THRESHOLD must be between 0.0 and 1.0.")

    @property
    def active_model_name(self) -> str:
        """Returns the resolved model identifier for the active LLM provider."""
        provider = (self.LLM_PROVIDER or "groq").lower()
        if provider == "cloudflare":
            return self.LLM_MODEL or "@cf/meta/llama-3.1-8b-instruct"
        if provider in ("ollama", "openai_compatible") and self.LLM_MODEL:
            return self.LLM_MODEL.strip()
        return (self.LLM_MODEL or "").strip() or self.GROQ_MODEL.strip()

    def is_provider_configured(self) -> bool:
        """Returns True when credentials/endpoints required for the configured LLM provider are present."""
        provider = (self.LLM_PROVIDER or "groq").lower()
        if provider == "groq":
            return bool((self.GROQ_API_KEY or "").strip())
        if provider == "ollama":
            return True
        if provider in ("openai_compatible", "cloudflare"):
            return bool((self.LLM_BASE_URL or "").strip())
        return False

    def validate_runtime_configuration(self) -> None:
        if self.LLM_PROVIDER == "groq":
            if not self.GROQ_API_KEY:
                raise ValueError(
                    "GROQ_API_KEY is not set in environment or .env file. "
                    "For Streamlit Cloud, add GROQ_API_KEY to App Settings > Secrets."
                )
        elif self.LLM_PROVIDER in ("ollama", "openai_compatible", "cloudflare"):
            if self.LLM_PROVIDER in ("openai_compatible", "cloudflare") and not self.LLM_BASE_URL:
                raise ValueError(f"LLM_BASE_URL must be set when LLM_PROVIDER={self.LLM_PROVIDER}.")
        else:
            raise ValueError(
                f"Unsupported LLM_PROVIDER: {self.LLM_PROVIDER}. "
                "Use 'groq', 'ollama', 'cloudflare', or 'openai_compatible'."
            )
        if not self.GROQ_MODEL:
            raise ValueError("GROQ_MODEL is not set.")
        if not self.CHROMA_DB_DIR:
            raise ValueError("CHROMA_DB_DIR is not set.")


settings = Settings()
