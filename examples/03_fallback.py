"""03 — Multi-layer fallback: Gemini → Gemini-lite → Local GGUF.

Senaryo: birincil model rate-limit yer / ölürse, router otomatik bir
sonrakine düşer. Local provider tamamen offline çalışır.

Çalıştır:
    GEMINI_API_KEY=... LOCAL_GGUF=/path/to/model.gguf \
        uv run python examples/03_fallback.py

LOCAL_GGUF verilmezse local katman atlanır (sadece Gemini zinciri).
"""
from dotenv import load_dotenv
import os

from mini_agent import (
    Agent,
    FallbackRouter,
    GeminiProvider,
    LocalProvider,
    build_default_registry,
)

load_dotenv()


def main() -> None:
    providers = [
        GeminiProvider(model="gemini-2.5-flash"),       # birincil
        GeminiProvider(model="gemini-2.5-flash-lite"),  # ucuz yedek
    ]

    gguf = os.getenv("LOCAL_GGUF")
    if gguf:
        # Son çare: offline. 6GB VRAM için küçük quantized model seç
        # (örn. Qwen2.5-3B-Instruct Q4_K_M).
        providers.append(LocalProvider(model_path=gguf, n_gpu_layers=-1))

    router = FallbackRouter(providers)
    agent = Agent(router, build_default_registry())

    result = agent.run("EUR/TRY kuru nedir? 250 euro kaç TL?", verbose=True)
    print("\nCEVAP:", result.answer)
    print("Kullanılan provider:", result.provider_used)


if __name__ == "__main__":
    main()
