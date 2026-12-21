from __future__ import annotations

from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class SessionCreateRequest(BaseModel):
    provider: str = Field(min_length=1, max_length=50)
    model: str = Field(min_length=1, max_length=200)
    api_key: str | None = Field(
        default=None,
        min_length=8,
        max_length=1000,
    )
    project: str = Field(
        default="portfolio",
        min_length=1,
        max_length=80,
    )
    # Custom model IDs are opt-in; preset-only sessions remain registry-bound.
    allow_custom_model: bool = False
    ttl_seconds: int | None = Field(
        default=None,
        ge=60,
        le=3600,
    )

    @field_validator("provider")
    @classmethod
    def normalize_provider(cls, value: str) -> str:
        value = value.strip().lower()

        if not value:
            raise ValueError("Provider cannot be empty")

        return value

    @field_validator("model", "project")
    @classmethod
    def strip_values(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Value cannot be empty")

        return value


class SessionCreateResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    provider: str
    model: str
    project: str


class SessionHandoffRequest(BaseModel):
    project: str = Field(min_length=1, max_length=80)

    @field_validator("project")
    @classmethod
    def normalize_project(cls, value: str) -> str:
        value = value.strip().lower()
        if not value:
            raise ValueError("Project cannot be empty")
        return value


class SessionHandoffResponse(BaseModel):
    code: str
    expires_in: int
    project: str


class SessionExchangeRequest(BaseModel):
    code: str = Field(min_length=32, max_length=128)
    project: str = Field(min_length=1, max_length=80)

    @field_validator("code")
    @classmethod
    def strip_code(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Code cannot be empty")
        return value

    @field_validator("project")
    @classmethod
    def normalize_project(cls, value: str) -> str:
        value = value.strip().lower()
        if not value:
            raise ValueError("Project cannot be empty")
        return value

class SessionExchangeResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    provider: str
    model: str
    target_project: str
    owner_scope: str


class ProviderModel(BaseModel):
    id: str
    provider: str
    model_id: str
    label: str | None = None
    recommended: bool = False


class ProvidersResponse(BaseModel):
    providers: list[ProviderModel]


def _validate_bounded_payload(value: Any) -> None:
    """Bound nested JSON accepted from clients before provider adaptation."""
    pending = [(value, 0)]
    nodes = 0
    while pending:
        current, depth = pending.pop()
        nodes += 1
        if nodes > 12000:
            raise ValueError("Request contains too many nested values.")
        if depth > 12:
            raise ValueError("Request nesting is too deep.")
        if isinstance(current, dict):
            if len(current) > 128:
                raise ValueError("Request object contains too many fields.")
            if any(not isinstance(key, str) for key in current):
                raise ValueError("Request object keys must be strings.")
            pending.extend((item, depth + 1) for item in current.values())
        elif isinstance(current, list):
            if len(current) > 1024:
                raise ValueError("Request array contains too many items.")
            pending.extend((item, depth + 1) for item in current)
        elif isinstance(current, str):
            if len(current) > 1_000_000:
                raise ValueError("Request string is too large.")
        elif current is not None and not isinstance(current, (bool, int, float)):
            raise ValueError("Request contains an unsupported value.")


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None

    messages: list[dict[str, Any]] = Field(
        min_length=1,
        max_length=256,
    )

    temperature: float | None = Field(
        default=None,
        ge=0,
        le=2,
    )

    top_p: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    max_tokens: int | None = Field(
        default=None,
        ge=1,
        le=32768,
    )

    max_completion_tokens: int | None = Field(
        default=None,
        ge=1,
        le=32768,
    )

    stream: bool = False

    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None
    response_format: dict[str, Any] | None = None

    stop: str | list[str] | None = None
    seed: int | None = None
    user: str | None = None

    @field_validator("messages")
    @classmethod
    def validate_message_shapes(cls, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        allowed_roles = {"system", "developer", "user", "assistant", "tool"}
        for message in messages:
            role = message.get("role")
            if not isinstance(role, str) or role not in allowed_roles:
                raise ValueError("Every message must have a supported role.")
            content = message.get("content")
            if content is not None and not isinstance(content, (str, list)):
                raise ValueError("Message content must be text, a content-parts array, or null.")
            _validate_bounded_payload(message)
        return messages

    @model_validator(mode="after")
    def validate_nested_request(self):
        _validate_bounded_payload(self.model_dump(mode="python"))
        if self.tools is not None and len(self.tools) > 64:
            raise ValueError("At most 64 tools may be supplied.")
        return self


class RevokeResponse(BaseModel):
    revoked: bool = True