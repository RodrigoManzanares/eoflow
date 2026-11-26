"""Copernicus Data Space Ecosystem (CDSE) credential loading and OAuth2 token exchange."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import httpx

from eoflow.exceptions import IngestionError

CDSE_TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
)
DEFAULT_CDSE_S3_ENDPOINT = "https://eodata.dataspace.copernicus.eu"


@dataclass(frozen=True)
class CDSECredentials:
    """CDSE authentication credentials loaded strictly from environment or local .env file."""

    s3_access_key: str | None = None
    s3_secret_key: str | None = None
    s3_endpoint: str = DEFAULT_CDSE_S3_ENDPOINT
    username: str | None = None
    password: str | None = None

    @property
    def has_s3(self) -> bool:
        """Return True if CDSE S3 access and secret keys are configured."""
        return bool(self.s3_access_key and self.s3_secret_key)

    @property
    def has_oauth(self) -> bool:
        """Return True if CDSE username and password are configured."""
        return bool(self.username and self.password)

    @property
    def s3_endpoint_host(self) -> str:
        """Return S3 endpoint without URI scheme, as required by GDAL AWS_S3_ENDPOINT."""
        return self.s3_endpoint.removeprefix("https://").removeprefix("http://").rstrip("/")


def _parse_dotenv_file(dotenv_path: Path) -> dict[str, str]:
    """Parse key=value pairs from a local .env file without external dependencies."""
    values: dict[str, str] = {}
    if not dotenv_path.is_file():
        return values

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_val = line.split("=", maxsplit=1)
        cleaned_key = key.strip()
        cleaned_val = raw_val.strip().strip('"').strip("'")
        if cleaned_key and cleaned_val:
            values[cleaned_key] = cleaned_val
    return values


def load_cdse_credentials(dotenv_path: Path | None = None) -> CDSECredentials:
    """Load CDSE credentials from environment variables, falling back to a local .env file."""
    file_vars = _parse_dotenv_file(dotenv_path or Path(".env"))

    def _get(name: str, default: str | None = None) -> str | None:
        env_val = os.environ.get(name, "").strip()
        if env_val:
            return env_val
        file_val = file_vars.get(name, "").strip()
        return file_val if file_val else default

    return CDSECredentials(
        s3_access_key=_get("CDSE_S3_ACCESS_KEY"),
        s3_secret_key=_get("CDSE_S3_SECRET_KEY"),
        s3_endpoint=_get("CDSE_S3_ENDPOINT", DEFAULT_CDSE_S3_ENDPOINT) or DEFAULT_CDSE_S3_ENDPOINT,
        username=_get("CDSE_USERNAME"),
        password=_get("CDSE_PASSWORD"),
    )


def fetch_cdse_oauth_token(
    credentials: CDSECredentials,
    timeout_s: float = 30.0,
    transport: httpx.BaseTransport | None = None,
) -> str:
    """Exchange CDSE account credentials for a short-lived OAuth2 bearer access token."""
    if not credentials.has_oauth:
        raise IngestionError(
            "CDSE OAuth2 credentials are not configured. Set CDSE_USERNAME and CDSE_PASSWORD "
            "in your environment or .env file."
        )

    form_data = {
        "client_id": "cdse-public",
        "grant_type": "password",
        "username": credentials.username or "",
        "password": credentials.password or "",
    }

    try:
        with httpx.Client(timeout=timeout_s, transport=transport) as client:
            response = client.post(CDSE_TOKEN_URL, data=form_data)
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPError as exc:
        raise IngestionError(f"Failed to obtain CDSE OAuth2 bearer token: {exc}") from exc

    token = payload.get("access_token")
    if not isinstance(token, str) or not token:
        raise IngestionError("CDSE OAuth2 response did not contain a valid 'access_token'.")
    return token
