import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Model configuration to load from .env files
    model_config = SettingsConfigDict(
        extra="ignore"
    )

    # OIDC Authentication
    OIDC_ISSUER_URL: str = os.getenv(
        "OIDC_ISSUER_URL", "<oidc_issuer_url>"  # Replace with actual OIDC issuer URL
    )
    OIDC_AUDIENCE: str = os.getenv("OIDC_AUDIENCE", "dataset-recsys-api")
    GATEWAY_API_URL: str = os.getenv(
        "GATEWAY_API_URL", "<gateway_api_url>"  # Replace with actual gateway API URL
    )

    @property
    def OIDC_CONFIG_URL(self) -> str:
        return f"{self.OIDC_ISSUER_URL}/.well-known/openid-configuration"

    # Database
    IdpClientSecret: str
    ROOT_PATH: str = ""


settings = Settings()