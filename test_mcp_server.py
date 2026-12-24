import asyncio
import importlib.util
import sys
import unittest
from pathlib import Path

from csv_tools import CSV_TOOLS


@unittest.skipUnless(importlib.util.find_spec("mcp"), "Install requirements-mcp.txt to test MCP")
class McpServerTest(unittest.IsolatedAsyncioTestCase):
    async def test_discovers_read_only_tools_and_calls_one_over_stdio(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async def exercise_server():
            server = StdioServerParameters(
                command=sys.executable,
                args=[str(Path(__file__).with_name("mcp_server.py").resolve())],
            )
            async with stdio_client(server) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()
                    tools = (await session.list_tools()).tools
                    self.assertEqual({tool.name for tool in tools}, {tool.__name__ for tool in CSV_TOOLS})
                    self.assertTrue(all(tool.annotations.readOnlyHint for tool in tools))
                    self.assertTrue(all(tool.outputSchema for tool in tools))

                    result = await session.call_tool("numeric_summary", {
                        "column": "revenue",
                        "filter_column": "region",
                        "filter_value": "North",
                    })
                    self.assertFalse(result.isError)
                    self.assertEqual(result.structuredContent["total"], 660)
                    self.assertEqual(result.structuredContent["matched_rows"], 2)

        await asyncio.wait_for(exercise_server(), timeout=20)
