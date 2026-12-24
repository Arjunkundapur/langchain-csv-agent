"""Serve the bundled synthetic CSV analysis tools over local MCP stdio."""

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from csv_tools import CSV_TOOLS


def build_server():
    server = FastMCP("csv-agent")
    for tool in CSV_TOOLS:
        server.add_tool(tool, annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ))
    return server


if __name__ == "__main__":
    build_server().run(transport="stdio")
