"""02 — Kendi aracını ekle.

@tool decorator + registry.register() ile yeni bir araç tanımlama.
Çalıştır:  GEMINI_API_KEY=... uv run python examples/02_multi_tool.py
"""

from mini_agent import Agent, GeminiProvider, build_default_registry, tool
from dotenv import load_dotenv

load_dotenv()


@tool
def kdv_dahil(tutar: float, oran: float = 20.0) -> str:
    """Bir tutara KDV ekler. tutar: KDV hariç fiyat. oran: KDV yüzdesi (varsayılan 20)."""
    return f"{tutar * (1 + oran / 100):.2f} TL (KDV dahil)"


def main() -> None:
    registry = build_default_registry()
    registry.register(kdv_dahil)  # kendi aracımızı ekledik

    agent = Agent(GeminiProvider(), registry)
    result = agent.run(
        "1500 TL'lik bir hizmete %20 KDV eklersem ne öderim? Bunu dolara çevir.",
        verbose=True,
    )
    print("\nCEVAP:", result.answer)


if __name__ == "__main__":
    main()
