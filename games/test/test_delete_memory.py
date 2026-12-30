import asyncio
from types import SimpleNamespace

import pytest

from games.agents.memory import SlidingWindowMemory, SummarizedMemory


@pytest.mark.parametrize("memory", [SlidingWindowMemory, SummarizedMemory])
def test_delete_accepts_one_shot_indices(memory):
    state = SimpleNamespace(content=["one", "two", "three", "four"])
    asyncio.run(memory.delete(state, iter([2, 0])))
    assert state.content == ["two", "four"]
    with pytest.raises(IndexError):
        asyncio.run(memory.delete(state, iter([0, 2])))
    assert state.content == ["two", "four"]
