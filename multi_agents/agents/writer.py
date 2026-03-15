from datetime import datetime
import json5 as json
from .utils.views import print_agent_output
from .utils.llms import call_model

sample_json = """
{
  "table_of_contents": A table of contents in markdown syntax (using '-') based on the research headers and subheaders,
  "introduction": An indepth introduction to the topic in markdown syntax and hyperlink references to relevant sources,
  "conclusion": A conclusion to the entire research based on all research data in markdown syntax and hyperlink references to relevant sources,
  "sources": A list with strings of all used source links in the entire research data in markdown syntax and apa citation format. For example: ['-  Title, year, Author [source url](source)', ...]
}
"""


class WriterAgent:
    def __init__(self, websocket=None, stream_output=None, headers=None):
        self.websocket = websocket
        self.stream_output = stream_output
        self.headers = headers

    def get_headers(self, research_state: dict):
        return {
            "title": research_state.get("title"),
            "date": "Date",
            "introduction": "Introduction",
            "table_of_contents": "Table of Contents",
            "conclusion": "Conclusion",
            "references": "References",
        }

    async def write_sections(self, research_state: dict):
        query = research_state.get("title")
        data = research_state.get("research_data")
        task = research_state.get("task")
        follow_guidelines = task.get("follow_guidelines")
        guidelines = task.get("guidelines")

        prompt = [
            {
                "role": "system",
                "content": "You are a research writer. Your sole purpose is to write a well-written "
                "research reports about a "
                "topic based on research findings and information.\n ",
            },
            {
                "role": "user",
                "content": f"Today's date is {datetime.now().strftime('%d/%m/%Y')}\n."
                f"Query or Topic: {query}\n"
                f"Research data: {str(data)}\n"
                f"Your task is to write an in depth, well written and detailed "
                f"introduction and conclusion to the research report based on the provided research data. "
                f"Do not include headers in the results.\n"
                f"You MUST include any relevant sources to the introduction and conclusion as markdown hyperlinks -"
                f"For example: 'This is a sample text. ([url website](url))'\n\n"
                f"{f'You must follow the guidelines provided: {guidelines}' if follow_guidelines else ''}\n"
                f"You MUST return nothing but a JSON in the following format (without json markdown):\n"
                f"{sample_json}\n\n",
            },
        ]

        response = await call_model(
            prompt,
            task.get("model"),
            response_format="json",
        )
        return response

    async def revise_headers(self, task: dict, headers: dict):
        prompt = [
            {
                "role": "system",
                "content": """You are a research writer. 
Your sole purpose is to revise the headers data based on the given guidelines.""",
            },
            {
                "role": "user",
                "content": f"""Your task is to revise the given headers JSON based on the guidelines given.
You are to follow the guidelines but the values should be in simple strings, ignoring all markdown syntax.
You must return nothing but a JSON in the same format as given in headers data.
Guidelines: {task.get("guidelines")}\n
Headers Data: {headers}\n
""",
            },
        ]

        response = await call_model(
            prompt,
            task.get("model"),
            response_format="json",
        )
        return {"headers": response}

    async def run(self, research_state: dict):
        if self.websocket and self.stream_output:
            await self.stream_output(
                "logs",
                "writing_report",
                f"Writing final research report based on research data...",
                self.websocket,
            )
        else:
            print_agent_output(
                f"Writing final research report based on research data...",
                agent="WRITER",
            )

        research_layout_content = await self.write_sections(research_state)

        if research_state.get("task").get("verbose"):
            if self.websocket and self.stream_output:
                research_layout_content_str = json.dumps(
                    research_layout_content, indent=2
                )
                await self.stream_output(
                    "logs",
                    "research_layout_content",
                    research_layout_content_str,
                    self.websocket,
                )
            else:
                print_agent_output(research_layout_content, agent="WRITER")

        headers = self.get_headers(research_state)
        if research_state.get("task").get("follow_guidelines"):
            if self.websocket and self.stream_output:
                await self.stream_output(
                    "logs",
                    "rewriting_layout",
                    "Rewriting layout based on guidelines...",
                    self.websocket,
                )
            else:
                print_agent_output(
                    "Rewriting layout based on guidelines...", agent="WRITER"
                )
            headers = await self.revise_headers(
                task=research_state.get("task"), headers=headers
            )
            headers = headers.get("headers")

        return {**research_layout_content, "headers": headers}

    async def run_direct(self, research_state: dict):
        """
        Direct generation path (no research pipeline).
        Used for lesson plans / official docs / simple QA / research plans when should_research is false.
        Returns a dict with `final_markdown` for PublisherAgent.
        """
        task = research_state.get("task") or {}
        query = (task.get("query") or "").strip()
        doc_type = research_state.get("doc_type") or "qa"
        specificity = research_state.get("specificity") or "enough"

        # If router says clarification needed, just surface router_response.
        if specificity == "not_enough":
            return {
                "final_markdown": research_state.get("router_response") or "",
            }

        generator_prompt = (research_state.get("generator_prompt") or "").strip()
        if not generator_prompt:
            # Fallback prompt if router didn't provide one.
            if doc_type == "lesson_plan":
                generator_prompt = (
                    "你是一名资深高中数学老师。请根据用户需求生成一份结构完整、可直接用于授课的教案（Markdown）。\n"
                    "必须包含：教学目标、重难点、教学过程（含时间分配）、例题与练习、板书设计、作业与评价。\n"
                    "不要反问，不要让用户补充信息。用中文输出。\n"
                    f"主题/需求：{query}\n"
                )
            elif doc_type == "official_doc":
                generator_prompt = (
                    "你是一名政府机关文稿写作专家。请根据用户需求生成一份规范公文（Markdown）。\n"
                    "默认按“通知/方案”通用结构输出：标题、主送/发文对象、正文条款、落款与日期、附件（如适用）。\n"
                    "措辞正式、规范。不要反问。用中文输出。\n"
                    f"需求：{query}\n"
                )
            elif doc_type == "research_report":
                generator_prompt = (
                    "你是一名资深研究员。用户不需要你去检索资料，而是需要一份可执行的研究方案（Markdown）。\n"
                    "必须包含：研究目标与边界、关键维度与假设、数据与来源清单、方法与步骤、里程碑与交付物、风险与校验。\n"
                    "不要反问，不要让用户补充信息。用中文输出。\n"
                    f"研究主题：{query}\n"
                )
            else:  # qa
                generator_prompt = (
                    "请用中文直接回答用户问题，条理清晰，必要时用要点列表。\n"
                    f"问题：{query}\n"
                )

        prompt = [
            {
                "role": "system",
                "content": "你是一个严谨的写作助手。你的输出必须是 Markdown，且必须使用中文。",
            },
            {"role": "user", "content": generator_prompt},
        ]

        if self.websocket and self.stream_output:
            await self.stream_output(
                "logs",
                "writing_direct",
                f"Generating {doc_type} directly (no research)...",
                self.websocket,
            )
        else:
            print_agent_output(
                f"Generating {doc_type} directly (no research)...", agent="WRITER"
            )

        markdown = await call_model(prompt, task.get("model"), response_format=None)
        return {"final_markdown": markdown}
