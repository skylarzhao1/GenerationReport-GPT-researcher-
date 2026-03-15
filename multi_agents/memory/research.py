from typing import TypedDict, List, Optional, Literal


class ResearchState(TypedDict):
    task: dict
    doc_type: Literal["research_report", "lesson_plan", "official_doc", "qa"]
    specificity: Literal["enough", "not_enough"]
    missing_slots: List[str]
    should_research: bool
    router_response: str
    generator_prompt: str
    reasoning_brief: str
    final_markdown: str
    initial_research: str
    sections: List[str]
    research_data: List[dict]
    human_feedback: str
    # Report layout
    title: str
    headers: dict
    date: str
    table_of_contents: str
    introduction: str
    conclusion: str
    sources: List[str]
    report: str


