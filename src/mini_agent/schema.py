"""Çekirdek veri modelleri (Pydantic v2).

Agent loop boyunca dolaşan tüm mesaj/araç tipleri burada. Tek kaynak:
bir tool tanımladığında schema'sı buradan Gemini'nin function-calling
formatına çevriliyor (tools.py içinde).
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Role(str, Enum):
    USER = "user"
    MODEL = "model"
    TOOL = "tool"


class ToolCall(BaseModel):
    """Modelin çalıştırmamızı istediği bir araç çağrısı."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """Bir aracın çalıştırılması sonucu — modele geri beslenir."""

    name: str
    content: str
    is_error: bool = False


class Message(BaseModel):
    """Konuşma geçmişindeki tek bir tur.

    Bir mesaj ya düz metin (text), ya araç çağrıları (tool_calls), ya da
    araç sonuçları (tool_results) taşır. Hepsi opsiyonel — loop hangisinin
    dolu olduğuna bakarak ilerler.
    """

    role: Role
    text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)


class ToolSpec(BaseModel):
    """Bir aracın provider-bağımsız tanımı.

    @tool decorator'ı her fonksiyon için bunu üretir. providers.py bunu
    Gemini'nin (ya da local modelin) beklediği JSON şemasına çevirir.
    """

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema (Pydantic'ten üretilir)


class AgentResult(BaseModel):
    """Loop bittiğinde dönen sonuç."""

    answer: str
    iterations: int
    provider_used: str
    trace: list[Message] = Field(default_factory=list)
