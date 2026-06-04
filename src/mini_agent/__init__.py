"""mini-agent — LangChain olmadan, sıfırdan tool-calling agent.

~400 satırda: agent loop + decorator-tabanlı tool registry +
multi-provider fallback (Gemini → local GGUF).
"""

from .agent import Agent
from .builtin_tools import build_default_registry
from .providers import FallbackRouter, GeminiProvider, LocalProvider, Provider, ProviderError
from .schema import AgentResult, Message, Role, ToolCall, ToolResult, ToolSpec
from .tools import Tool, ToolRegistry, tool

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AgentResult",
    "FallbackRouter",
    "GeminiProvider",
    "LocalProvider",
    "Message",
    "Provider",
    "ProviderError",
    "Role",
    "Tool",
    "ToolCall",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "build_default_registry",
    "tool",
]
