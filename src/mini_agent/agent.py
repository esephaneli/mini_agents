"""Agent loop — projenin kalbi.

Tüm "agent" olayı şu döngüden ibaret:

    1. Mesajları + araç listesini provider'a gönder.
    2. Provider ya metin döndürür (BİTTİ) ya da araç çağrısı (DEVAM).
    3. Araç çağrısı varsa: çalıştır, sonucu geçmişe ekle, başa dön.
    4. max_iterations'a kadar tekrarla (sonsuz döngü koruması).

İşte bu kadar. LangChain'in AgentExecutor'ı da kavramsal olarak bunu yapar —
sadece üstünde 50 katman soyutlama var. Burada çıplak hali.
"""

from __future__ import annotations

from .providers import Provider
from .schema import AgentResult, Message, Role
from .tools import ToolRegistry

_DEFAULT_SYSTEM = (
    "Sen araçları kullanarak görevleri çözen yardımcı bir asistansın. "
    "Gerektiğinde araçları çağır, sonuçları yorumla ve net bir cevap ver. "
    "Cevabını Türkçe ver."
)


class Agent:
    def __init__(
        self,
        provider: Provider,
        registry: ToolRegistry,
        *,
        system_prompt: str = _DEFAULT_SYSTEM,
        max_iterations: int = 8,
    ):
        self.provider = provider
        self.registry = registry
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations

    def run(self, user_input: str, *, verbose: bool = False) -> AgentResult:
        # Sistem talimatını ilk kullanıcı mesajına iliştiriyoruz (Gemini'de
        # ayrı system role yok; en temiz yol bu).
        history: list[Message] = [
            Message(role=Role.USER, text=f"{self.system_prompt}\n\nGörev: {user_input}")
        ]
        tools = self.registry.specs()

        for i in range(1, self.max_iterations + 1):
            msg = self.provider.generate(history, tools)
            history.append(msg)

            # Araç çağrısı yoksa iş bitti — metni döndür.
            if not msg.tool_calls:
                if verbose:
                    print(f"[iter {i}] BİTTİ → {msg.text}")
                return AgentResult(
                    answer=msg.text or "",
                    iterations=i,
                    provider_used=getattr(self.provider, "last_used", self.provider.name),
                    trace=history,
                )

            # Araçları çalıştır, sonuçları tek bir TOOL mesajında topla.
            results = []
            for call in msg.tool_calls:
                if verbose:
                    print(f"[iter {i}] araç çağrısı: {call.name}({call.args})")
                res = self.registry.execute(call.name, call.args)
                if verbose:
                    print(f"[iter {i}]   ↳ sonuç: {res.content[:120]}")
                results.append(res)
            history.append(Message(role=Role.TOOL, tool_results=results))

        # Limit doldu — modelin son sözü ne ise onu döndür.
        last_text = next(
            (m.text for m in reversed(history) if m.text), "Maksimum adım sayısına ulaşıldı."
        )
        return AgentResult(
            answer=last_text,
            iterations=self.max_iterations,
            provider_used=getattr(self.provider, "last_used", self.provider.name),
            trace=history,
        )
