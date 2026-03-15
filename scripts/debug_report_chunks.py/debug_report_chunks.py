import asyncio
import json
import os
from typing import Any, Dict

from multi_agents.main import run_research_task_with_clarification


async def debug_sink(event: Dict[str, Any]) -> None:
    et = event.get("type")
    data = event.get("data", {})

    if et == "report_chunk":
        # 要的所有 ID 字段
        print("\n=== REPORT CHUNK ===")
        print(json.dumps(data, ensure_ascii=False, indent=2))
    elif et in ("outline", "clarify", "progress"):
        print(f"\n=== {et.upper()} ===")
        print(json.dumps(data, ensure_ascii=False, indent=2))


async def debug_ask_user(payload: Dict[str, Any]) -> str:
    # 信息不足时，终端输入补充信息
    print("\n=== NEED USER INPUT ===")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return input("> ").strip()


async def main():
    query = os.environ.get("QUERY") or "寒武纪2025年Q4的季度表现"

    result = await run_research_task_with_clarification(
        query=query,
        event_sink=debug_sink,
        ask_user=debug_ask_user,
    )

    print("\n=== FINAL RESULT KEYS ===")
    if isinstance(result, dict):
        print(list(result.keys()))
    else:
        print(type(result))


if __name__ == "__main__":
    asyncio.run(main())