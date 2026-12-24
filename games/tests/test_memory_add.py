import unittest

from agentscope.message import Msg

from games.agents.memory import SlidingWindowMemory, SummarizedMemory


class MemoryAddTest(unittest.IsolatedAsyncioTestCase):
    async def test_duplicate_ids_within_and_across_batches(self):
        for memory_type in (SlidingWindowMemory, SummarizedMemory):
            with self.subTest(memory=memory_type.__name__):
                memory = memory_type()
                first = Msg("user", "one", "user")
                second = Msg("user", "two", "user")
                third = Msg("user", "three", "user")
                await memory.add(first)
                await memory.add([second, first, second, third])
                self.assertEqual(await memory.get_memory(), [first, second, third])

    async def test_duplicates_can_be_requested(self):
        for memory_type in (SlidingWindowMemory, SummarizedMemory):
            with self.subTest(memory=memory_type.__name__):
                memory = memory_type()
                msg = Msg("user", "repeat", "user")
                await memory.add([msg, msg], allow_duplicates=True)
                self.assertEqual(await memory.get_memory(), [msg, msg])
