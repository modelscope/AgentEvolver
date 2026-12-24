# -*- coding: utf-8 -*-
"""The dialogue memory class"""

from typing import Union, Iterable, Any

from agentscope.memory import MemoryBase
from agentscope.message import Msg


class SlidingWindowMemory(MemoryBase):
    """The in-memory memory class for storing messages."""

    def __init__(
        self,
    ) -> None:
        """Initialize the in-memory memory object."""
        super().__init__()
        self.content: list[Msg] = []

    def state_dict(self) -> dict:
        """Convert the current memory into JSON data format."""
        return {
            "content": [_.to_dict() for _ in self.content],
        }

    def load_state_dict(
        self,
        state_dict: dict,
        strict: bool = True,
    ) -> None:
        """Load the memory from JSON data.

        Args:
            state_dict (`dict`):
                The state dictionary to load, which should have a "content"
                field.
            strict (`bool`, defaults to `True`):
                If `True`, raises an error if any key in the module is not
                found in the state_dict. If `False`, skips missing keys.
        """
        self.content = []
        for data in state_dict["content"]:
            data.pop("type", None)
            self.content.append(Msg.from_dict(data))

    async def size(self) -> int:
        """The size of the memory."""
        return len(self.content)

    async def retrieve(self, *args: Any, **kwargs: Any) -> None:
        """Retrieve items from the memory."""
        raise NotImplementedError(
            "The retrieve method is not implemented in "
            f"{self.__class__.__name__} class.",
        )

    async def delete(self, index: Union[Iterable, int]) -> None:
        """Delete the specified item by index(es).

        Args:
            index (`Union[Iterable, int]`):
                The index to delete.
        """
        if isinstance(index, int):
            index = [index]

        invalid_index = [_ for _ in index if 0 > _ or _ >= len(self.content)]

        if invalid_index:
            raise IndexError(
                f"The index {invalid_index} does not exist.",
            )

        self.content = [
            _ for idx, _ in enumerate(self.content) if idx not in index
        ]

    async def add(
        self,
        memories: Union[list[Msg], Msg, None],
        allow_duplicates: bool = False,
    ) -> None:
        """Add message into the memory.

        Args:
            memories (`Union[list[Msg], Msg, None]`):
                The message to add.
            allow_duplicates (`bool`, defaults to `False`):
                If allow adding duplicate messages (with the same id) into
                the memory.
        """
        if memories is None:
            return

        if isinstance(memories, Msg):
            memories = [memories]

        if not isinstance(memories, list):
            raise TypeError(
                f"The memories should be a list of Msg or a single Msg, "
                f"but got {type(memories)}.",
            )

        for msg in memories:
            if not isinstance(msg, Msg):
                raise TypeError(
                    f"The memories should be a list of Msg or a single Msg, "
                    f"but got {type(msg)}.",
                )

        if allow_duplicates:
            self.content.extend(memories)
            return

        seen_ids = {msg.id for msg in self.content}
        for msg in memories:
            if msg.id not in seen_ids:
                self.content.append(msg)
                seen_ids.add(msg.id)

    async def get_memory(self) -> list[Msg]:
        """Get the memory content with sliding window."""
        
        max_messages = 40
        # If total messages <= max_messages, return all
        if len(self.content) <= max_messages:
            return self.content
        # Get latest max_messages from the end
        return self.content[-max_messages:]

    async def clear(self) -> None:
        """Clear the memory content."""
        self.content = []
