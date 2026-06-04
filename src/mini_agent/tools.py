"""Araç kayıt sistemi (@tool decorator + registry).

Fikir: normal bir Python fonksiyonu yaz, üstüne @tool koy. Decorator,
fonksiyonun type hint'lerinden ve docstring'inden bir Pydantic modeli
üretir, oradan da JSON Schema çıkarır. Böylece schema'yı elle yazmazsın —
tek kaynak fonksiyonun imzası.

Bu, LangChain'in `StructuredTool` mantığının ~80 satırlık şeffaf hali.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from pydantic import create_model

from .schema import ToolResult, ToolSpec


class Tool:
    """Bir fonksiyonu, schema'sını ve çalıştırıcısını bir arada tutar."""

    def __init__(self, fn: Callable[..., Any], name: str, description: str):
        self.fn = fn
        self.name = name
        self.description = description
        self._model = self._build_model(fn)

    @staticmethod
    def _build_model(fn: Callable[..., Any]):
        """Fonksiyon imzasından Pydantic modeli üretir (validation için)."""
        sig = inspect.signature(fn)
        fields: dict[str, Any] = {}
        for pname, param in sig.parameters.items():
            if pname == "self":
                continue
            annotation = (
                param.annotation if param.annotation is not inspect.Parameter.empty else str
            )
            default = param.default if param.default is not inspect.Parameter.empty else ...
            fields[pname] = (annotation, default)
        return create_model(f"{fn.__name__}_Args", **fields)

    @property
    def spec(self) -> ToolSpec:
        """Gemini'ye gönderilecek araç tanımı (JSON Schema dahil)."""
        schema = self._model.model_json_schema()
        # Gemini fonksiyon parametrelerinde 'title' alanlarını sevmez; temizle.
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=schema,
        )

    def run(self, args: dict[str, Any]) -> ToolResult:
        """Argümanları valide et, fonksiyonu çalıştır, sonucu paketle.

        Validation kritik: model bazen eksik/yanlış argüman gönderir.
        Burada yakalayıp modele 'hata' olarak geri besliyoruz ki kendini
        düzeltebilsin — crash etmiyoruz.
        """
        try:
            validated = self._model(**args)
            result = self.fn(**validated.model_dump())
            return ToolResult(name=self.name, content=str(result))
        except Exception as exc:  # noqa: BLE001 — modele geri beslenecek
            return ToolResult(
                name=self.name,
                content=f"Araç hatası: {exc}",
                is_error=True,
            )


class ToolRegistry:
    """Tüm araçların kaydı. Agent buradan spec listesi ve çalıştırıcı alır."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"'{tool.name}' zaten kayıtlı")
        self._tools[tool.name] = tool

    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values()]

    def execute(self, name: str, args: dict[str, Any]) -> ToolResult:
        if name not in self._tools:
            return ToolResult(
                name=name,
                content=f"Bilinmeyen araç: {name}",
                is_error=True,
            )
        return self._tools[name].run(args)


def tool(fn: Callable[..., Any] | None = None, *, name: str | None = None):
    """Decorator: bir fonksiyonu Tool'a çevirir.

    Açıklama (description) için fonksiyonun docstring'ini kullanır.
    @tool ya da @tool(name="...") şeklinde kullanılabilir.
    """

    def wrap(f: Callable[..., Any]) -> Tool:
        desc = inspect.getdoc(f) or f.__name__
        return Tool(fn=f, name=name or f.__name__, description=desc)

    if fn is not None:  # @tool (parantezsiz)
        return wrap(fn)
    return wrap  # @tool(name=...) (parantezli)
