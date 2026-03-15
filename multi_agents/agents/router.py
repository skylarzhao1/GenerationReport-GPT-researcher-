from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from .utils.llms import call_model
from .utils.views import print_agent_output


DocType = Literal["research_report", "lesson_plan", "official_doc", "qa"]
Specificity = Literal["enough", "not_enough"]


def _router_prompt(query: str, preferred_doc_type: Optional[str] = None) -> List[Dict[str, str]]:
    preferred = preferred_doc_type.strip() if isinstance(preferred_doc_type, str) else ""
    preferred_clause = (
        f'User-provided preferred doc_type: "{preferred}". If it is non-empty and valid, obey it.\n'
        if preferred
        else ""
    )

    schema = """
{
  "doc_type": "research_report | lesson_plan | official_doc | qa",
  "specificity": "enough | not_enough",
  "missing_slots": ["..."],
  "should_research": true,
  "response": "Text shown to user. If not_enough MUST start with 我需要了解",
  "generator_prompt": "If doc_type is lesson_plan or official_doc and specificity is enough: a full prompt to generate final markdown. Otherwise empty string.",
  "reasoning_brief": "One short reason for the decision"
}
""".strip()

    return [
        {
            "role": "system",
            "content": (
                "你是一个需求路由器（Router）。你必须将用户请求分流为不同 doc_type，并判断信息是否足够具体。"
                "你只能输出 JSON，且必须符合给定 schema。"
                "\n\n"
                "判定规则（必须遵守）：\n"
                "- doc_type 取值：research_report（调研/研究报告/趋势分析）、lesson_plan（教案/备课/授课设计）、"
                "official_doc（通知/请示/纪要/方案等公文）、qa（普通问答）。\n"
                "- specificity=enough：槽位信息足够直接交付；specificity=not_enough：必须追问补齐。\n"
                "- 若 specificity=not_enough：response 必须以“我需要了解”开头，给出 3-6 条选项式补齐信息；不要生成正文。\n"
                "- 若 doc_type=lesson_plan：关键槽位通常包含 学段年级、课时长度、教学内容范围、学情水平、教案要素偏好。\n"
                "- 若 doc_type=official_doc：关键槽位通常包含 文种、收文对象/发布对象、目的、事项要点、格式要素（落款/日期/附件/编号）。\n"
                "- 若 doc_type=research_report：关键槽位通常包含 主题对象、范围（地区/行业/对象）、时间范围、研究重点/维度、输出要求。\n"
                "- should_research：仅当需要外部检索与引用时为 true；教案/公文通常为 false，除非用户明确要求引用政策/标准。\n"
                "- generator_prompt：仅在 doc_type 为 lesson_plan 或 official_doc 且 specificity=enough 时提供，用于生成最终 markdown。否则为空字符串。\n"
                "- 全程使用中文。\n"
                "- reasoning_brief 一句话说明即可，不要长篇。\n"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{preferred_clause}"
                f'User query: "{query}"\n\n'
                "请根据上述规则输出 JSON（不要用 ``` 包裹）。\n"
                f"Schema:\n{schema}\n"
            ),
        },
    ]


class RouterAgent:
    def __init__(self, websocket=None, stream_output=None, headers=None):
        self.websocket = websocket
        self.stream_output = stream_output
        self.headers = headers or {}

    async def run(self, research_state: Dict[str, Any]) -> Dict[str, Any]:
        task = research_state.get("task") or {}
        query = (task.get("query") or "").strip()
        preferred_doc_type = task.get("doc_type")

        if self.websocket and self.stream_output:
            await self.stream_output("logs", "routing", f"Routing request: {query}", self.websocket)
        else:
            print_agent_output(f"Routing request: {query}", agent="ROUTER")

        decision = await call_model(
            prompt=_router_prompt(query, preferred_doc_type=preferred_doc_type),
            model=task.get("model"),
            response_format="json",
        )

        doc_type: DocType = decision.get("doc_type", "research_report")
        specificity: Specificity = decision.get("specificity", "enough")
        missing_slots: List[str] = decision.get("missing_slots") or []
        should_research: bool = bool(decision.get("should_research", doc_type == "research_report"))
        response: str = decision.get("response") or ""
        generator_prompt: str = decision.get("generator_prompt") or ""
        reasoning_brief: str = decision.get("reasoning_brief") or ""
          #debug
        print("ROUTER decision raw", decision,flush=True)
        print("ROUTER parsed:", {
            "doc_type":doc_type,
            "specificity":specificity,
            "should_research": should_research,
            "missing_slots":missing_slots,

        })


        return {
            "task": task,
            "doc_type": doc_type,
            "specificity": specificity,
            "missing_slots": missing_slots,
            "should_research": should_research,
            "router_response": response,
            "generator_prompt": generator_prompt,
            "reasoning_brief": reasoning_brief,
        }


      


