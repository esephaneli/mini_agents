"""Testler — API key gerektirmez (sahte provider ile loop'u test eder)."""

from mini_agent import Agent, Message, Role, ToolCall, ToolRegistry, build_default_registry, tool
from mini_agent.providers import Provider
from mini_agent.schema import ToolSpec


def test_tool_decorator_builds_schema():
    @tool
    def selamla(isim: str, resmi: bool = False) -> str:
        """Birini selamlar."""
        return f"Merhaba {isim}"

    spec = selamla.spec
    assert spec.name == "selamla"
    assert spec.description == "Birini selamlar."
    assert "isim" in spec.parameters["properties"]
    assert "resmi" in spec.parameters["properties"]


def test_registry_executes_and_validates():
    reg = build_default_registry()
    # geçerli çağrı
    res = reg.execute("hesapla", {"ifade": "6 * 7"})
    assert res.content == "42" and not res.is_error
    # eksik argüman → hata olarak yakalanmalı, crash etmemeli
    bad = reg.execute("hesapla", {})
    assert bad.is_error
    # bilinmeyen araç
    unknown = reg.execute("yok_boyle", {})
    assert unknown.is_error


def test_safe_calculator_blocks_code():
    reg = build_default_registry()
    res = reg.execute("hesapla", {"ifade": "__import__('os').system('ls')"})
    assert res.is_error  # eval olmadığı için güvenli


class FakeProvider:
    """İki turlu sahte provider: önce araç çağırır, sonra cevap verir."""

    name = "fake"

    def __init__(self) -> None:
        self._calls = 0

    def generate(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        self._calls += 1
        if self._calls == 1:
            return Message(
                role=Role.MODEL,
                tool_calls=[ToolCall(name="hesapla", args={"ifade": "21 * 2"})],
            )
        return Message(role=Role.MODEL, text="Sonuç 42.")


def test_agent_loop_runs_tool_then_answers():
    agent = Agent(FakeProvider(), build_default_registry())
    result = agent.run("21 çarpı 2 kaç eder?")
    assert result.answer == "Sonuç 42."
    assert result.iterations == 2


def test_max_iterations_guard():
    class LoopForever:
        name = "loop"

        def generate(self, messages, tools):
            return Message(
                role=Role.MODEL,
                tool_calls=[ToolCall(name="bugun", args={})],
            )

    agent = Agent(LoopForever(), build_default_registry(), max_iterations=3)
    result = agent.run("sonsuz")
    assert result.iterations == 3  # guard devreye girdi


if __name__ == "__main__":
    # pytest olmadan da çalışsın
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS: {name}")
    print("Tüm testler geçti.")
