"""Provider katmanı + multi-layer fallback router.

Bu dosya projenin "mühendislik" kısmı. Üç parça:

1. Provider (Protocol)  — her sağlayıcının uyması gereken arayüz.
2. GeminiProvider       — birincil; google-genai SDK ile native function calling.
3. LocalProvider        — son çare; llama-cpp-python ile GGUF (offline çalışır).
4. FallbackRouter       — sırayla dener, biri patlarsa diğerine düşer.

Tasarım kararı: provider'lar tek bir `generate()` metodu sunar. Agent loop
hangi provider'ın çalıştığını bilmez/umursamaz — router halleder. Bu,
OpenAI'ya bağımlı kalmadan Gemini + local arasında geçişi tek noktadan
yönetmeni sağlar.
"""

from __future__ import annotations

import json
import os
from typing import Protocol

from .schema import Message, Role, ToolCall, ToolSpec


class ProviderError(Exception):
    """Bir provider isteği başarısız olduğunda fırlatılır (router yakalar)."""


class Provider(Protocol):
    """Her sağlayıcının uyması gereken minimal arayüz."""

    name: str

    def generate(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        """Konuşma + araç listesi al, modelin bir sonraki turunu döndür.

        Dönen Message ya text içerir (bitti) ya da tool_calls (araç çalıştır).
        """
        ...


# --------------------------------------------------------------------------- #
# 1) Gemini — birincil provider
# --------------------------------------------------------------------------- #
class GeminiProvider:
    """Google Gemini (google-genai SDK) üzerinden native function calling."""

    name = "gemini"

    def __init__(self, model: str = "gemini-2.5-flash", api_key: str | None = None):
        try:
            from google import genai
        except ImportError as exc:  # noqa: TRY003
            raise ProviderError(
                "google-genai kurulu değil: uv add google-genai"
            ) from exc
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ProviderError("GEMINI_API_KEY tanımlı değil")
        self._client = genai.Client(api_key=key)
        self._model = model

    def _to_gemini_tools(self, tools: list[ToolSpec]) -> list[dict]:
        """ToolSpec listesini Gemini function-declaration formatına çevirir."""
        return [
            {
                "function_declarations": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                    for t in tools
                ]
            }
        ]

    def _to_gemini_contents(self, messages: list[Message]) -> list[dict]:
        """İç mesaj formatımızı Gemini 'contents' formatına çevirir."""
        contents: list[dict] = []
        for m in messages:
            if m.role == Role.TOOL:
                # Araç sonuçları function_response part'ı olarak gider.
                parts = [
                    {
                        "function_response": {
                            "name": r.name,
                            "response": {"result": r.content},
                        }
                    }
                    for r in m.tool_results
                ]
                contents.append({"role": "user", "parts": parts})
            elif m.tool_calls:
                parts = [
                    {"function_call": {"name": c.name, "args": c.args}}
                    for c in m.tool_calls
                ]
                contents.append({"role": "model", "parts": parts})
            else:
                role = "model" if m.role == Role.MODEL else "user"
                contents.append({"role": role, "parts": [{"text": m.text or ""}]})
        return contents

    def generate(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        from google.genai import types

        try:
            config = types.GenerateContentConfig(
                tools=self._to_gemini_tools(tools) if tools else None,
            )
            resp = self._client.models.generate_content(
                model=self._model,
                contents=self._to_gemini_contents(messages),
                config=config,
            )
        except Exception as exc:  # noqa: BLE001 — router'a bildir
            raise ProviderError(f"Gemini isteği başarısız: {exc}") from exc

        # Yanıttan function_call'ları ve text'i ayıkla.
        tool_calls: list[ToolCall] = []
        text_parts: list[str] = []
        candidate = resp.candidates[0] if resp.candidates else None
        if candidate and candidate.content and candidate.content.parts:
            for part in candidate.content.parts:
                fc = getattr(part, "function_call", None)
                if fc:
                    tool_calls.append(ToolCall(name=fc.name, args=dict(fc.args or {})))
                elif getattr(part, "text", None):
                    text_parts.append(part.text)

        return Message(
            role=Role.MODEL,
            text="".join(text_parts) or None,
            tool_calls=tool_calls,
        )


# --------------------------------------------------------------------------- #
# 2) Local — son çare provider (offline, GGUF)
# --------------------------------------------------------------------------- #
class LocalProvider:
    """llama-cpp-python ile local GGUF model. İnternet/Gemini ölürse devreye girer.

    Uyarı: küçük quantized modeller native function-calling'i kötü yapar.
    Burada modelden JSON formatında 'tool çağrısı' istiyoruz ve parse ediyoruz —
    kırılgan ama offline garantisi sağlıyor. README'de bu trade-off açık.
    """

    name = "local"

    _SYSTEM = (
        "Sen araç kullanabilen bir asistansın. Bir araç çağırman gerekirse "
        "SADECE şu formatta JSON döndür: "
        '{"tool": "araç_adı", "args": {...}}. '
        "Araç gerekmiyorsa düz metinle cevap ver."
    )

    def __init__(self, model_path: str, n_ctx: int = 4096, n_gpu_layers: int = -1):
        try:
            from llama_cpp import Llama
        except ImportError as exc:  # noqa: TRY003
            raise ProviderError(
                "llama-cpp-python kurulu değil: uv add llama-cpp-python"
            ) from exc
        if not os.path.exists(model_path):
            raise ProviderError(f"GGUF bulunamadı: {model_path}")
        # n_gpu_layers=-1: VRAM'e sığdığı kadar GPU'ya. 6GB için küçük model seç.
        self._llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )

    def _flatten(self, messages: list[Message], tools: list[ToolSpec]) -> str:
        tool_desc = "\n".join(f"- {t.name}: {t.description}" for t in tools)
        lines = [self._SYSTEM, f"\nMevcut araçlar:\n{tool_desc}\n"]
        for m in messages:
            if m.tool_results:
                for r in m.tool_results:
                    lines.append(f"[araç sonucu: {r.name}] {r.content}")
            elif m.text:
                who = "Asistan" if m.role == Role.MODEL else "Kullanıcı"
                lines.append(f"{who}: {m.text}")
        lines.append("Asistan:")
        return "\n".join(lines)

    def generate(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        prompt = self._flatten(messages, tools)
        try:
            out = self._llm(prompt, max_tokens=512, temperature=0.3, stop=["Kullanıcı:"])
            raw = out["choices"][0]["text"].strip()
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"Local model hatası: {exc}") from exc

        # JSON tool çağrısı var mı diye dene; yoksa düz metin kabul et.
        try:
            start, end = raw.index("{"), raw.rindex("}") + 1
            parsed = json.loads(raw[start:end])
            if "tool" in parsed:
                return Message(
                    role=Role.MODEL,
                    tool_calls=[ToolCall(name=parsed["tool"], args=parsed.get("args", {}))],
                )
        except (ValueError, json.JSONDecodeError):
            pass
        return Message(role=Role.MODEL, text=raw)


# --------------------------------------------------------------------------- #
# 3) Router — sırayla dener, düşeni atlar
# --------------------------------------------------------------------------- #
class FallbackRouter:
    """Provider'ları verilen sırayla dener; ProviderError'da bir sonrakine geçer.

    Örn: [Gemini(flash), Gemini(flash-lite), Local] →
    önce flash, rate-limit yerse lite, o da ölürse offline local.
    """

    name = "router"

    def __init__(self, providers: list[Provider]):
        if not providers:
            raise ValueError("En az bir provider gerekli")
        self._providers = providers
        self.last_used: str = providers[0].name

    def generate(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        errors: list[str] = []
        for p in self._providers:
            try:
                msg = p.generate(messages, tools)
                self.last_used = p.name
                return msg
            except ProviderError as exc:
                errors.append(f"{p.name}: {exc}")
                continue
        raise ProviderError("Tüm provider'lar başarısız:\n" + "\n".join(errors))
