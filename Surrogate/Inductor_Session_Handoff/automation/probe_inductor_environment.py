"""Read-only circuitRF discovery for the next inductor session; never starts EM."""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from circuitrf_mcp import WORKSPACE, call_tool, connect, list_tools


async def probe(args):
    destination = args.output.resolve()
    destination.relative_to(WORKSPACE)
    destination.mkdir(parents=True, exist_ok=True)

    def save(name, value):
        (destination / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")

    requests = [
        ("reference_index.json", "reference", {}),
        ("solver_inventory.json", "solver", {}),
        ("spiral_reference.json", "reference", {"topic": "components", "type": "SPIRAL"}),
        ("em_setup_reference.json", "reference", {"topic": "em-setup"}),
        ("layout_reference.json", "reference", {"topic": "layout"}),
    ]
    failures = []
    async with connect(command=args.command, timeout=60) as session:
        tools = await list_tools(session)
        save("tools.json", {"tools": tools})
        # Sequential calls on one initialized session; all are documentation/inventory reads.
        for filename, tool, arguments in requests:
            try:
                save(filename, await call_tool(session, tool, arguments))
            except Exception as error:
                failures.append({"file": filename, "error": str(error)})
                save(filename, {"probe_error": str(error)})
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "workspace": str(WORKSPACE),
        "python": sys.version,
        "python_executable": sys.executable,
        "connected": True,
        "tool_names": [tool["name"] for tool in tools],
        "output_directory": str(destination),
        "documentation_failures": failures,
        "simulations_started": 0,
    }
    save("summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORKSPACE / "automation/reports/inductor_handoff")
    parser.add_argument("--command", help="Optional circuitRF launcher override")
    args = parser.parse_args()
    return asyncio.run(probe(args))


if __name__ == "__main__":
    raise SystemExit(main())
