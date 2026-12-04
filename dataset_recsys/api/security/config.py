import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Model configuration to load from .env files
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # OIDC Authentication
    # Environment-specific: must be set per deployment (env var or .env).
    OIDC_ISSUER_URL: str
    OIDC_AUDIENCE: str = os.getenv("OIDC_AUDIENCE", "dataset-recsys-api")
    GATEWAY_API_URL: str

    @property
    def OIDC_CONFIG_URL(self) -> str:
        return f"{self.OIDC_ISSUER_URL}/.well-known/openid-configuration"

    # Database
    IdpClientSecret: str
    ROOT_PATH: str = ""


settings = Settings()