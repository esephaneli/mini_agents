"""01 — En basit kullanım: Gemini + hazır araçlar.

Çalıştır:  GEMINI_API_KEY=... uv run python examples/01_basic.py
"""

from mini_agent import Agent, GeminiProvider, build_default_registry
from dotenv import load_dotenv

load_dotenv()

def main() -> None:
    registry = build_default_registry()
    provider = GeminiProvider(model="gemini-2.5-flash")
    agent = Agent(provider, registry)

    result = agent.run("Bugün 1 dolar kaç TL? 100 dolar kaç TL eder?", verbose=True)

    print("\n" + "=" * 50)
    print("CEVAP:", result.answer)
    print(f"({result.iterations} adım, provider: {result.provider_used})")


if __name__ == "__main__":
    main()
