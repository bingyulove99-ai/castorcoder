"""CastorCoder public API."""

__version__ = "1.4.0"

from .agent import Agent, AgentResult, AgentStats
from .config import Config
from .events import AgentEvent, EventBus, JsonlTrace
from .evolution import EvolutionEngine, Lesson, PlaybookStore
from .index import CodeIndex, HashingEmbedder, SearchHit, make_embedder
from .llm import LLM, LiteLLM
from .mcp import MCPClient, MCPError, MCPManager, MCPTool
from .memory import (
    MEMORY_LAYERS,
    MemoryRecord,
    MemoryStore,
    MemoryWriter,
    default_layer,
)
from .metrics import TurnReceipt, UsageLedger
from .tools import ALL_TOOLS, create_tools
from .trim import shrink_seen
from .workspace import Workspace, WorkspaceViolation

__all__ = [
    "Agent",
    "AgentEvent",
    "AgentResult",
    "AgentStats",
    "ALL_TOOLS",
    "CodeIndex",
    "Config",
    "EventBus",
    "EvolutionEngine",
    "HashingEmbedder",
    "JsonlTrace",
    "LLM",
    "LiteLLM",
    "Lesson",
    "MCPClient",
    "MCPError",
    "MCPManager",
    "MCPTool",
    "MEMORY_LAYERS",
    "MemoryRecord",
    "MemoryStore",
    "MemoryWriter",
    "PlaybookStore",
    "SearchHit",
    "TurnReceipt",
    "UsageLedger",
    "Workspace",
    "WorkspaceViolation",
    "__version__",
    "create_tools",
    "default_layer",
    "make_embedder",
    "shrink_seen",
]
