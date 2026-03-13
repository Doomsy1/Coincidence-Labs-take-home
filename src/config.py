from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import Field

from schema import SchemaModel


class ModelConfig(SchemaModel):
    embedding: str = "text-embedding-3-small"
    generation: str = "gpt-5-mini-2025-08-07"
    conflict_analysis: str = "gpt-5-mini-2025-08-07"
    claim_extraction: str = "gpt-5-mini-2025-08-07"


class EmbeddingConfig(SchemaModel):
    batch_size: int = Field(default=64, ge=1)


class OpenAIConfig(SchemaModel):
    max_parallel_requests: int = Field(default=8, ge=1)


class TimeoutConfig(SchemaModel):
    router_seconds: int = Field(default=30, ge=1)
    extraction_seconds: int = Field(default=45, ge=1)
    conflict_seconds: int = Field(default=30, ge=1)
    synthesis_seconds: int = Field(default=45, ge=1)


class AppConfig(SchemaModel):
    openai_api_key: str
    models: ModelConfig = Field(default_factory=ModelConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    openai: OpenAIConfig = Field(default_factory=OpenAIConfig)
    timeouts: TimeoutConfig = Field(default_factory=TimeoutConfig)

    @classmethod
    def from_env(cls, env_path: str | Path = ".env") -> "AppConfig":
        env_file_values = dotenv_values(env_path)
        openai_api_key = os.getenv("OPENAI_API_KEY") or env_file_values.get("OPENAI_API_KEY")
        if not openai_api_key:
            raise ValueError("OPENAI_API_KEY was not found in the environment or .env file")
        return cls(openai_api_key=openai_api_key)
