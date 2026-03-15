from dotenv import load_dotenv
import sys
import os
import uuid
import time
import inspect
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from multi_agents.agents import ChiefEditorAgent
import asyncio
import json
from gpt_researcher.utils.enum import Tone
from typing import Any, Callable, Dict, List, Optional

# Run with LangSmith if API key is set
if os.environ.get("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
load_dotenv()

def open_task():
    # Get the directory of the current script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Construct the absolute path to task.json
    task_json_path = os.path.join(current_dir, 'task.json')
    
    with open(task_json_path, 'r') as f:
        task = json.load(f)

    if not task:
        raise Exception("No task found. Please ensure a valid task.json file is present in the multi_agents directory and contains the necessary task information.")

    # Override model with STRATEGIC_LLM if defined in environment
    strategic_llm = os.environ.get("STRATEGIC_LLM")
    if strategic_llm and ":" in strategic_llm:
        # Extract the model name (part after the first colon)
        model_name = strategic_llm.split(":", 1)[1]
        task["model"] = model_name
    elif strategic_llm:
        # STRATEGIC_LLM may already be a plain model name. :-)
        task["model"] = strategic_llm

    return task


def build_augmented_query(
    original_query: str,
    slot_values: Dict[str, str],
    free_text: Optional[str] = None,
) -> str:
    """Build a stable 'original + structured slots' query string. :-)"""
    lines: List[str] = []
    lines.append("原始需求：")
    lines.append((original_query or "").strip())
    lines.append("")
    lines.append("补充信息（用户提供）：")
    for k, v in (slot_values or {}).items():
        vv = (v or "").strip()
        if vv:
            lines.append(f"- {k}：{vv}")
    if free_text and free_text.strip():
        lines.append(f"- 用户补充：{free_text.strip()}")
    return "\n".join(lines).strip() + "\n"


async def extract_slot_values_from_free_text(
    *,
    answer: str,
    missing_slots: List[str],
    doc_type: Optional[str],
    model: str,
) -> Dict[str, str]:
    """Extract slot values from free-text answer using JSON-only prompt. :-)"""
    answer = (answer or "").strip()
    if not answer or not missing_slots:
        return {}

    # Use the same model-calling utility as Router. :-)
    from multi_agents.agents.utils.llms import call_model

    prompt = [
        {
            "role": "system",
            "content": (
                "你是一个信息抽取助手。你的任务是从用户补充说明中抽取槽位值。"
                "你只能输出 JSON，且必须符合给定 schema。"
                "如果用户没有提供某个槽位，填空字符串。不要臆测。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"doc_type: {doc_type or ''}\n"
                f"需要抽取的槽位：{missing_slots}\n"
                f"用户补充说明：{answer}\n\n"
                "Schema:\n"
                '{ "slot_values": { "槽位名": "值或空字符串" } }'
            ),
        },
    ]

    parsed = await call_model(prompt=prompt, model=model, response_format="json")
    slot_values = (parsed or {}).get("slot_values") or {}
    if not isinstance(slot_values, dict):
        return {}

    cleaned: Dict[str, str] = {}
    for slot in missing_slots:
        val = slot_values.get(slot, "")
        cleaned[slot] = "" if val is None else str(val)
    return cleaned


def _try_parse_slot_values_from_user_input(user_input: str) -> Dict[str, str]:
    """Accept either {"slot_values": {...}} or {...} as JSON. :-)"""
    s = (user_input or "").strip()
    if not (s.startswith("{") and s.endswith("}")):
        return {}
    try:
        obj = json.loads(s)
    except Exception:
        return {}
    if not isinstance(obj, dict):
        return {}
    if "slot_values" in obj and isinstance(obj["slot_values"], dict):
        return {str(k): "" if v is None else str(v) for k, v in obj["slot_values"].items()}
    return {str(k): "" if v is None else str(v) for k, v in obj.items()}


EventSink = Callable[[Dict[str, Any]], Any]
AskUser = Callable[[Dict[str, Any]], Any]


def _build_websocket_event_sink(websocket: Any, *, emit_legacy_report: bool = True) -> EventSink:
    """Build an event sink that forwards events to websocket. :-)"""

    async def _sink(event: Dict[str, Any]) -> None:
        await websocket.send_json(event)

        # Backward-compatible report stream for old frontend consumers. :-)
        if emit_legacy_report and event.get("type") == "report_chunk":
            data = event.get("data") or {}
            await websocket.send_json(
                {
                    "type": "report",
                    "output": data.get("text", ""),
                    "metadata": {
                        "report_id": data.get("report_id"),
                        "chunk_id": data.get("chunk_id"),
                        "seq": data.get("seq"),
                        "section_id": data.get("section_id"),
                        "paragraph_id": data.get("paragraph_id"),
                        "anchor_id": data.get("anchor_id"),
                    },
                }
            )

    return _sink


async def _emit_event(
    event_sink: Optional[EventSink],
    *,
    event_type: str,
    data: Dict[str, Any],
    channel: str = "left",
    event_id: Optional[str] = None,
) -> None:
    """
    统一事件发送入口：将业务数据包装为标准事件对象并交给 event_sink。 :-)

    事件标准结构：
    - type: 事件类型（如 progress/clarify/outline/report_chunk）
    - channel: 前端渲染通道（left/right）
    - id: 事件唯一标识（未传 event_id 时自动生成）
    - ts: 事件时间戳（毫秒）
    - data: 事件业务载荷

    说明：
    - 若未提供 event_sink，则静默返回（不抛错）。
    - 兼容同步与异步回调：若回调返回 awaitable，会自动 await。 :-)
    """
    if not event_sink:
        return
    # 统一封装事件，避免各处手动拼接字段。 :-)
    event = {
        "type": event_type,
        "channel": channel,
        "id": event_id or uuid.uuid4().hex,
        "ts": int(time.time() * 1000),
        "data": data,
    }
    # 支持同步函数与 async 函数两种 event_sink。 :-)
    maybe = event_sink(event)
    if inspect.isawaitable(maybe):
        await maybe


async def _ask_user_input(ask_user: Optional[AskUser], payload: Dict[str, Any]) -> str:
    if ask_user:
        maybe = ask_user(payload)
        answer = await maybe if inspect.isawaitable(maybe) else maybe
        return (answer or "").strip()
    question = (payload.get("question") or "").strip()
    missing_slots = payload.get("missing_slots") or []
    print("\n=== 需要补充信息（信息不足）===")
    if question:
        print(question)
    if missing_slots:
        print("\n缺少槽位：")
        for slot in missing_slots:
            print(f"- {slot}")
    return input("\n请补充信息（可直接输入一段话，或粘贴 JSON）：\n> ").strip()


def _extract_outline_sections(result: Dict[str, Any]) -> List[Dict[str, str]]:
    sections: List[Dict[str, str]] = []
    raw_sections = result.get("sections") or []
    if isinstance(raw_sections, list) and raw_sections:
        for idx, sec in enumerate(raw_sections, start=1):
            title = str(sec).strip()
            if not title:
                continue
            sections.append(
                {
                    "section_id": f"sec_{idx}",
                    "title": title,
                    "anchor_id": f"sec_{idx}",
                }
            )
        return sections

    report = str(result.get("report") or "").strip()
    if not report:
        return sections
    idx = 1
    for line in report.splitlines():
        text = line.strip()
        if text.startswith("#"):
            title = text.lstrip("#").strip()
            if title:
                sections.append(
                    {
                        "section_id": f"sec_{idx}",
                        "title": title,
                        "anchor_id": f"sec_{idx}",
                    }
                )
                idx += 1
    return sections


def _split_report_paragraphs(report: str) -> List[str]:
    text = (report or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    return parts or [text]


def _build_report_chunks(report_id: str, report: str) -> List[Dict[str, Any]]:
     
    """
    将“完整报告字符串”后处理为可发送给的 chunk 列表。

  
    - 这里不是实时 token 流式切分。
    - 只有在整篇 report 生成完成后，才会进入本函数。
    - 当前按“空行”进行段落级切分。

    每个 chunk 会附带以下标识字段：
    - report_id：一次报告任务的全局唯一 ID（同一报告内不变）。
    - chunk_id：当前 chunk 的唯一 ID。
    - seq：chunk 的全局顺序号（前端可据此稳定拼接）。
    - section_id：章节 ID（基于标题段推断）。
    - paragraph_id：章节内段落 ID。
    - anchor_id：用于前端目录锚点跳转的定位 ID。
    """



    paragraphs = _split_report_paragraphs(report)
    if not paragraphs:
        return []

    chunks: List[Dict[str, Any]] = []
    current_section_idx = 1
    paragraph_idx_in_section = 0

    for seq, paragraph in enumerate(paragraphs, start=1):
        line0 = paragraph.splitlines()[0].strip() if paragraph.splitlines() else ""
        if line0.startswith("#"):
            current_section_idx += 1 if chunks else 0
            paragraph_idx_in_section = 0

        paragraph_idx_in_section += 1
        section_id = f"sec_{current_section_idx}"
        paragraph_id = f"p_{current_section_idx}_{paragraph_idx_in_section}"
        anchor_id = f"{section_id}_{paragraph_id}"

        chunks.append(
            {
                "report_id": report_id,
                "chunk_id": f"{report_id}_c_{seq}",
                "seq": seq,
                "section_id": section_id,
                "paragraph_id": paragraph_id,
                "anchor_id": anchor_id,
                "text": paragraph,
            }
        )

    return chunks

async def run_research_task(query, websocket=None, stream_output=None, tone=Tone.Objective, headers=None):
    task = open_task()
    task["query"] = query

    chief_editor = ChiefEditorAgent(task, websocket, stream_output, tone, headers)
    research_report = await chief_editor.run_research_task()

    if websocket and stream_output:
        await stream_output("logs", "research_report", research_report, websocket)

    return research_report

# 
async def run_research_task_with_clarification(
    query: str,
    *,
    max_rounds: int = 5,
    tone: Tone = Tone.Objective,
    ask_user: Optional[AskUser] = None,
    event_sink: Optional[EventSink] = None,
    websocket: Any = None,
    emit_legacy_report: bool = True,
):


    



    """
    


    1) 先尝试直接完成研究并产出报告；
    2) 若 Router 判断信息不足（specificity == not_enough），则向用户发起追问；
    3) 将用户补充信息写入记忆后重试，直到成功或超过最大轮次。

    输入参数：
    - query: 用户原始问题。
    - max_rounds: 最多追问轮次，防止无限循环。
    - tone: 报告语气（传给下游 Agent）。
    - ask_user: 可选回调，用于向外部（CLI/前端）获取用户补充信息。
      若不传，默认回退到控制台 input()。
    - event_sink: 可选回调，用于对外发送结构化事件（给前端/日志系统）。
      若不传，不发送事件。
    - websocket: 可选 websocket 连接。传入后会自动构造 event_sink 并 send_json 推送。
    - emit_legacy_report: 是否额外发送旧版 type=report 消息，兼容历史前端。

    事件说明（通过 event_sink 发出）：
    - progress:
      - stage=round_start：每轮开始
      - stage=clarify_empty：用户未输入，继续追问
      - stage=completed：流程完成
    - clarify:
      - 信息不足时触发，携带 question、missing_slots、doc_type
    - outline:
      - 成功后触发，携带章节目录（sections）
    - report_chunk:
      - 成功后触发，将整篇报告切成段落块并附带索引字段：
        report_id / chunk_id / seq / section_id / paragraph_id / anchor_id / text

    终止条件：
    - 当 specificity != not_enough 时，返回最终 result。
    - 超过 max_rounds 仍未满足信息要求时，抛出 RuntimeError。
    """
    if websocket is not None and event_sink is None:
        event_sink = _build_websocket_event_sink(
            websocket, emit_legacy_report=emit_legacy_report
        )

    base_query = (query or "").strip()
    slot_memory: Dict[str, str] = {}
    free_text_notes: List[str] = []
    report_id = f"rep_{uuid.uuid4().hex}"

    for round_idx in range(1, max_rounds + 1):
        await _emit_event(
            event_sink,
            event_type="progress",
            data={
                "stage": "round_start",
                "round": round_idx,
                "max_rounds": max_rounds,
                "status_text": f"Round {round_idx}/{max_rounds} started",
            },
        )
        task = open_task()
        task_query = build_augmented_query(base_query, slot_memory, "\n".join(free_text_notes)) if slot_memory or free_text_notes else base_query
        task["query"] = task_query

        chief_editor = ChiefEditorAgent(task)
        # 每轮都基于“原始问题 + 已补齐槽位”重新执行一次完整流程。 
        result: Dict[str, Any] = await chief_editor.run_research_task()

        if (result or {}).get("specificity") != "not_enough":
            sections = _extract_outline_sections(result)
            if sections:
                await _emit_event(
                    event_sink,
                    event_type="outline",
                    channel="right",
                    data={
                        "report_id": report_id,
                        "sections": sections,
                    },
                )
            report = str((result or {}).get("report") or "").strip()
            if report:
               #：这里是“整篇报告生成后”的后处理切块，不是实时 token 流式
                chunks = _build_report_chunks(report_id, report)
                for chunk in chunks:
                    await _emit_event(
                        event_sink,
                        event_type="report_chunk",
                        channel="right",
                        data=chunk,
                    )
            await _emit_event(
                event_sink,
                event_type="progress",
                data={
                    "stage": "completed",
                    "round": round_idx,
                    "status_text": "Research task completed",
                },
            )
            return result

        missing_slots: List[str] = result.get("missing_slots") or []
        question = (result.get("router_response") or "").strip()
        doc_type = result.get("doc_type")
        clarify_payload = {
            "round": round_idx,
            "doc_type": doc_type,
            "question": question,
            "missing_slots": missing_slots,
        }
        await _emit_event(
            event_sink,
            event_type="clarify",
            data=clarify_payload,
        )
        user_input = await _ask_user_input(ask_user, clarify_payload)
        if not user_input:
            await _emit_event(
                event_sink,
                event_type="progress",
                data={
                    "stage": "clarify_empty",
                    "round": round_idx,
                    "status_text": "No user input received, continuing clarification",
                },
            )
            continue

        parsed_slot_values = _try_parse_slot_values_from_user_input(user_input)
        if parsed_slot_values:
            extracted = {k: (v or "").strip() for k, v in parsed_slot_values.items()}
        else:
            extracted = await extract_slot_values_from_free_text(
                answer=user_input,
                missing_slots=missing_slots,
                doc_type=doc_type,
                model=task.get("model"),
            )
            free_text_notes.append(user_input)

        for k, v in (extracted or {}).items():
            vv = (v or "").strip()
            if vv:
                slot_memory[k] = vv

    raise RuntimeError(f"Clarification exceeded max_rounds={max_rounds}.")

async def main():
    task = open_task()

    chief_editor = ChiefEditorAgent(task)
    research_report = await chief_editor.run_research_task(task_id=uuid.uuid4())

    return research_report

if __name__ == "__main__":
    async def _cli_event_sink(event: Dict[str, Any]) -> None:
        et = event.get("type")
        data = event.get("data") or {}
        if et == "clarify":
            print("\n=== 需要补充信息（信息不足）===")
            if data.get("question"):
                print(data["question"])
            if data.get("missing_slots"):
                print("\n缺少槽位：")
                for slot in data["missing_slots"]:
                    print(f"- {slot}")
            return
        if et == "outline":
            print("\n=== 大纲 ===")
            for sec in data.get("sections", []):
                print(f"- {sec.get('title')}")
            return
        if et == "report_chunk":
            text = (data.get("text") or "").strip()
            if text:
                print("\n" + text + "\n")
            return
        status = data.get("status_text")
        if status:
            print(f"[{et}] {status}")
        else:
            print(f"[{et}] {json.dumps(data, ensure_ascii=False)}")

    async def _cli_ask_user(payload: Dict[str, Any]) -> str:
        return input("\n请补充信息（可直接输入一段话，或粘贴 JSON）：\n> ").strip()

    query = os.environ.get("QUERY") or "寒武纪2025年Q4的季度表现"
    result = asyncio.run(
        run_research_task_with_clarification(
            query,
            ask_user=_cli_ask_user,
            event_sink=_cli_event_sink,
        )
    )
    print("\n=== DONE ===")




