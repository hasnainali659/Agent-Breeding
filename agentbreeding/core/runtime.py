"""Agent Runtime — loads a genome, constructs prompts, calls the LLM, returns responses.

The runtime is the execution engine: given an agent's genome and a user message,
it builds the system prompt, manages conversation history, calls the LLM through
the gateway, and returns structured responses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from agentbreeding.core.llm_gateway import LLMGateway, LLMResponse, get_llm_gateway
from agentbreeding.models.genome import AgentGenome


@dataclass
class ConversationMessage:
    """A single message in a conversation."""

    role: str  # "system", "user", "assistant", "tool"
    content: str
    tool_call_id: str | None = None


@dataclass
class ToolCallRecord:
    """Record of a tool call made during execution."""

    tool_id: str
    arguments: dict[str, Any]
    result: str
    success: bool


@dataclass
class AgentResponse:
    """Structured response from an agent execution."""

    content: str
    agent_id: str
    agent_name: str
    model: str
    tokens_input: int = 0
    tokens_output: int = 0
    tokens_total: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


class AgentSession:
    """A conversation session with a specific agent.

    Manages conversation history and provides chat functionality.
    Each session tracks its own message history and cost.
    """

    def __init__(self, genome: AgentGenome, gateway: LLMGateway | None = None):
        self.genome = genome
        self._gateway = gateway or get_llm_gateway()
        self._history: list[ConversationMessage] = []
        self._system_prompt: str = ""

        # Session stats
        self.total_tokens: int = 0
        self.total_cost_usd: float = 0.0
        self.message_count: int = 0

        # Build system prompt from genome
        self._system_prompt = genome.build_system_prompt()

    @property
    def agent_id(self) -> str:
        return self.genome.identity.agent_id

    @property
    def agent_name(self) -> str:
        return self.genome.identity.name

    @property
    def history(self) -> list[ConversationMessage]:
        return list(self._history)

    def _build_messages(self, user_message: str) -> list[dict[str, str]]:
        """Build the full message list for the LLM call.

        Format: [system_prompt] + [conversation_history] + [user_message]
        """
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._system_prompt}
        ]

        # Add conversation history
        for msg in self._history:
            messages.append({"role": msg.role, "content": msg.content})

        # Add current user message
        messages.append({"role": "user", "content": user_message})

        return messages

    async def chat(self, user_message: str, **kwargs: Any) -> AgentResponse:
        """Send a message to the agent and get a response.

        Maintains conversation history across calls.

        Args:
            user_message: The user's input message.
            **kwargs: Additional parameters passed to the LLM gateway.

        Returns:
            AgentResponse with the agent's reply and metadata.
        """
        messages = self._build_messages(user_message)

        # Use genome's LLM configuration
        llm_response = await self._gateway.complete(
            messages=messages,
            model=self.genome.llm.primary_model,
            temperature=self.genome.llm.temperature,
            max_tokens=self.genome.llm.max_tokens,
            top_p=self.genome.llm.top_p,
            fallback_model=self.genome.llm.fallback_model,
            **kwargs,
        )

        # Update history
        self._history.append(ConversationMessage(role="user", content=user_message))
        self._history.append(ConversationMessage(role="assistant", content=llm_response.content))

        # Track stats
        self.total_tokens += llm_response.tokens_total
        self.total_cost_usd += llm_response.cost_usd
        self.message_count += 1

        return AgentResponse(
            content=llm_response.content,
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            model=llm_response.model,
            tokens_input=llm_response.tokens_input,
            tokens_output=llm_response.tokens_output,
            tokens_total=llm_response.tokens_total,
            cost_usd=llm_response.cost_usd,
            latency_ms=llm_response.latency_ms,
        )

    async def chat_stream(self, user_message: str, **kwargs: Any) -> AsyncIterator[str]:
        """Stream a response from the agent token by token.

        Args:
            user_message: The user's input message.

        Yields:
            Content chunks as they arrive.
        """
        messages = self._build_messages(user_message)

        full_response: list[str] = []

        async for chunk in self._gateway.complete_stream(
            messages=messages,
            model=self.genome.llm.primary_model,
            temperature=self.genome.llm.temperature,
            max_tokens=self.genome.llm.max_tokens,
            **kwargs,
        ):
            full_response.append(chunk)
            yield chunk

        # Update history with the complete response
        complete = "".join(full_response)
        self._history.append(ConversationMessage(role="user", content=user_message))
        self._history.append(ConversationMessage(role="assistant", content=complete))
        self.message_count += 1

    def reset(self) -> None:
        """Clear conversation history (start a new session)."""
        self._history.clear()
        self.message_count = 0

    def get_stats(self) -> dict[str, Any]:
        """Get session statistics."""
        return {
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "messages": self.message_count,
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "history_length": len(self._history),
        }


class AgentRuntime:
    """Top-level runtime for executing agent tasks.

    Manages agent sessions, tool execution, and provides one-shot execution.
    """

    def __init__(self, gateway: LLMGateway | None = None, tool_registry: Any = None):
        self._gateway = gateway or get_llm_gateway()
        self._sessions: dict[str, AgentSession] = {}
        self._tool_registry = tool_registry  # Optional: ToolRegistry instance

    def get_session(self, genome: AgentGenome) -> AgentSession:
        """Get or create a conversation session for an agent."""
        agent_id = genome.identity.agent_id
        if agent_id not in self._sessions:
            self._sessions[agent_id] = AgentSession(genome, self._gateway)
        return self._sessions[agent_id]

    def close_session(self, agent_id: str) -> None:
        """Close and remove an agent session."""
        self._sessions.pop(agent_id, None)

    async def execute(
        self,
        genome: AgentGenome,
        task: str,
        context: dict[str, str] | None = None,
        max_tool_rounds: int = 3,
    ) -> AgentResponse:
        """Execute a one-shot task with an agent, with optional tool calling.

        If the agent has tools configured and a tool registry is available,
        the runtime will handle function calling in a loop (up to max_tool_rounds).

        Args:
            genome: The agent's genome.
            task: The task/message to execute.
            context: Optional context to include in the message.
            max_tool_rounds: Max rounds of tool calling before forcing final answer.

        Returns:
            AgentResponse with the result and any tool call records.
        """
        system_prompt = genome.build_system_prompt()

        user_content = task
        if context:
            context_str = "\n".join(f"- {k}: {v}" for k, v in context.items())
            user_content = f"Context:\n{context_str}\n\nTask:\n{task}"

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        # Build function schemas if tools are available
        tool_schemas = self._get_tool_schemas(genome)

        total_tokens = 0
        total_cost = 0.0
        tool_records: list[ToolCallRecord] = []

        # Tool calling loop
        for _round in range(max_tool_rounds + 1):
            kwargs: dict[str, Any] = {}
            if tool_schemas and _round < max_tool_rounds:
                kwargs["tools"] = tool_schemas

            llm_response = await self._gateway.complete(
                messages=messages,
                model=genome.llm.primary_model,
                temperature=genome.llm.temperature,
                max_tokens=genome.llm.max_tokens,
                top_p=genome.llm.top_p,
                fallback_model=genome.llm.fallback_model,
                **kwargs,
            )

            total_tokens += llm_response.tokens_total
            total_cost += llm_response.cost_usd

            # Check if the LLM wants to call tools
            raw = llm_response.raw_response
            if raw and hasattr(raw, "choices") and raw.choices:
                choice = raw.choices[0]
                if hasattr(choice.message, "tool_calls") and choice.message.tool_calls:
                    # Process tool calls
                    messages.append(choice.message.model_dump())

                    for tool_call in choice.message.tool_calls:
                        record = await self._execute_tool_call(
                            tool_call, genome
                        )
                        tool_records.append(record)
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": record.result,
                        })

                    continue  # Loop back for LLM to process tool results

            # No tool calls — we have the final response
            break

        return AgentResponse(
            content=llm_response.content,
            agent_id=genome.identity.agent_id,
            agent_name=genome.identity.name,
            model=llm_response.model,
            tokens_input=llm_response.tokens_input,
            tokens_output=llm_response.tokens_output,
            tokens_total=total_tokens,
            cost_usd=total_cost,
            latency_ms=llm_response.latency_ms,
            tool_calls=tool_records,
        )

    def _get_tool_schemas(self, genome: AgentGenome) -> list[dict[str, Any]] | None:
        """Get function calling schemas for the agent's configured tools."""
        if not self._tool_registry or not genome.tools:
            return None

        tool_ids = [t.id for t in genome.tools]
        schemas = self._tool_registry.get_function_schemas(tool_ids)
        return schemas if schemas else None

    async def _execute_tool_call(
        self,
        tool_call: Any,
        genome: AgentGenome,
    ) -> ToolCallRecord:
        """Execute a single tool call from the LLM."""
        import json

        tool_id = tool_call.function.name
        try:
            arguments = json.loads(tool_call.function.arguments)
        except (json.JSONDecodeError, AttributeError):
            return ToolCallRecord(
                tool_id=tool_id,
                arguments={},
                result=f"[Error] Failed to parse tool arguments",
                success=False,
            )

        if not self._tool_registry or not self._tool_registry.has(tool_id):
            return ToolCallRecord(
                tool_id=tool_id,
                arguments=arguments,
                result=f"[Error] Tool '{tool_id}' not available",
                success=False,
            )

        # Build context from genome's tool config
        from agentbreeding.tools.base import ToolContext

        tool_config = next(
            (t for t in genome.tools if t.id == tool_id), None
        )
        ctx = ToolContext(
            agent_id=genome.identity.agent_id,
            agent_name=genome.identity.name,
            permissions=tool_config.permissions if tool_config else ["read"],
            config=tool_config.config if tool_config else {},
            rate_limit=tool_config.rate_limit if tool_config else 100,
        )

        result = await self._tool_registry.execute(tool_id, arguments, ctx)
        return ToolCallRecord(
            tool_id=tool_id,
            arguments=arguments,
            result=result.to_str(),
            success=result.success,
        )
