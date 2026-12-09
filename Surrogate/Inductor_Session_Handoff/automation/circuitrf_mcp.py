"""Connect to circuitRF's local stdio MCP server using the official Python SDK."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from datetime import timedelta
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


WORKSPACE = Path(__file__).resolve().parents[1]


def server_parameters(root: Path, command: str | None = None) -> StdioServerParameters:
    """Ask the installed launcher for its current server executable and arguments.

    This avoids hardcoding app-1.6.0: updates can change that directory.
    CIRCUITRF_COMMAND or --command can select a different installation.
    """
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"MCP root must be a directory: {root}")
    launcher = command or os.environ.get("CIRCUITRF_COMMAND") or shutil.which("circuitrf")
    if not launcher and sys.platform == "win32":
        candidate = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/circuitRF/circuitRF.com"
        if candidate.is_file():
            launcher = str(candidate)
    if not launcher:
        raise FileNotFoundError("circuitRF was not found; pass --command with its executable path.")
    config = subprocess.run(
        [launcher, "serve", "--root", str(root), "--print-config"],
        check=True, capture_output=True, text=True, encoding="utf-8", timeout=30,
    )
    entry = json.loads(config.stdout)["mcpServers"]["circuitrf"]
    return StdioServerParameters(command=entry["command"], args=entry["args"], cwd=str(root))


@asynccontextmanager
async def connect(root: Path = WORKSPACE, command: str | None = None, timeout: float = 60, errlog=None):
    """Yield an initialized session; shut down both session and child process on exit.

    Keep all calls within this context and in the same async task.
    No GUI, TCP port, API key, or separately started server is required.
    """
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    parameters = await asyncio.to_thread(server_parameters, root, command)
    async with stdio_client(parameters, errlog=errlog if errlog is not None else sys.stderr) as (reader, writer):
        async with ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=timeout)) as session:
            await session.initialize()
            yield session


async def list_tools(session: ClientSession) -> list[dict]:
    tools = []
    cursor = None
    while True:
        page = await session.list_tools(cursor=cursor)
        tools.extend(tool.model_dump(mode="json", exclude_none=True) for tool in page.tools)
        cursor = page.nextCursor
        if not cursor:
            return tools


async def call_tool(session: ClientSession, name: str, arguments: dict) -> dict:
    """Preserve structured content and flag MCP tool failures as Python errors."""
    result = await session.call_tool(name, arguments=arguments)
    payload = result.model_dump(mode="json", exclude_none=True)
    if result.isError:
        raise RuntimeError(f"circuitRF tool {name!r} failed:\n{json.dumps(payload, indent=2)}")
    return payload


async def run(args: argparse.Namespace) -> dict:
    async with connect(args.root, args.command, args.timeout) as session:
        if args.action == "tools":
            return {"tools": await list_tools(session)}
        if args.action == "reference":
            return await call_tool(session, "reference", {"topic": args.topic} if args.topic else {})
        if args.action == "read":
            return await call_tool(session, "read", {"path": args.path})
        if args.action == "call":
            arguments = json.loads(args.arguments_file.read_text(encoding="utf-8")) if args.arguments_file else {}
            if not isinstance(arguments, dict):
                raise ValueError("The arguments file must contain a JSON object.")
            return await call_tool(session, args.tool, arguments)
        # The default check only discovers tools and reads documentation.
        tools = await list_tools(session)
        return {
            "connected": True,
            "root": str(args.root.resolve()),
            "tools": [tool["name"] for tool in tools],
            "reference": await call_tool(session, "reference", {}),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=WORKSPACE, help="Server read/write boundary")
    parser.add_argument("--command", help="Installed circuitRF launcher or executable")
    parser.add_argument("--timeout", type=float, default=60, help="MCP request timeout in seconds")
    parser.add_argument("--output", type=Path, help="Also save the response as UTF-8 JSON")
    commands = parser.add_subparsers(dest="action")
    commands.add_parser("check", help="Connect, discover tools, and read the reference index (default)")
    commands.add_parser("tools", help="List tools including their argument schemas")
    reference = commands.add_parser("reference", help="Read server documentation")
    reference.add_argument("topic", nargs="?")
    read = commands.add_parser("read", help="Read a document or result inside the root")
    read.add_argument("path", help="Path relative to the server root")
    call = commands.add_parser("call", help="Call a tool using its discovered argument schema")
    call.add_argument("tool")
    call.add_argument("--arguments-file", type=Path, help="JSON object of tool arguments")
    args = parser.parse_args()
    try:
        payload = asyncio.run(run(args))
        rendered = json.dumps(payload, indent=2, ensure_ascii=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0
    except Exception as error:
        print(f"MCP connection/call failed: {error}", file=sys.stderr)
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            print(error.stderr, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
