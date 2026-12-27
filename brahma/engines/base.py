# SPDX-License-Identifier: AGPL-3.0-only
"""Engine contract types and interface shared by all adapters."""
from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Union


@dataclasses.dataclass(frozen=True)
class EngineUsage:
    """Token usage returned by an engine."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0


@dataclasses.dataclass(frozen=True)
class EngineHealth:
    """Health status for an engine."""
    status: str = "ok"
    message: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class EngineCapabilities:
    """Capabilities advertised by an engine."""
    streaming: bool = True
    reasoning: bool = True
    tool_calls: bool = True
    cached_tokens: bool = True


@dataclasses.dataclass(frozen=True)
class EngineError:
    """Error returned by an engine."""
    message: str
    type: Optional[str] = None
    param: Optional[str] = None
    code: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class Message:
    """A chat message."""
    role: str
    content: str


@dataclasses.dataclass(frozen=True)
class Reasoning:
    """Reasoning content."""
    text: str


@dataclasses.dataclass(frozen=True)
class ToolCall:
    """A tool call."""
    id: str
    type: str = "function"
    function: Dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class StreamDelta:
    """A delta in a streaming response."""
    role: Optional[str] = None
    content: Optional[str] = None
    reasoning: Optional[Reasoning] = None
    tool_calls: Optional[List[ToolCall]] = None


@dataclasses.dataclass(frozen=True)
class EngineRequest:
    """Request to an engine."""
    model: str
    messages: List[Message]
    api_key: Optional[str] = None
    session_id: Optional[str] = None
    no_store: bool = False
    thinking: bool = False
    end_tokens: Optional[List[str]] = None
    replica: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class EngineResponse:
    """Response from an engine."""
    message: Message
    usage: EngineUsage
    reasoning: Optional[Reasoning] = None
    tool_calls: Optional[List[ToolCall]] = None


class Engine(ABC):
    """Engine interface shared by all adapters."""

    @abstractmethod
    async def chat(self, request: EngineRequest) -> EngineResponse:
        """Run a chat completion."""
        pass

    @abstractmethod
    async def stream(self, request: EngineRequest) -> Sequence[StreamDelta]:
        """Run a streaming chat completion."""
        pass

    @abstractmethod
    async def health(self) -> EngineHealth:
        """Return engine health."""
        pass
