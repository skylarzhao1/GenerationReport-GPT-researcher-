import os
import sys
import asyncio

# Run from repo root:
#   python -m scripts.run_local_rag_paper_vector

RAGSERVER_ROOT = "/Users/xinglanzhao/Desktop/Desktop/XinglanLaptop/beijingintership/RagServer"
sys.path.insert(0, RAGSERVER_ROOT)

from service.RagService import RagService
from gpt_researcher import GPTResearcher
from gpt_researcher.utils.enum import Tone


async def main():
    kb_id = "c22bce4637e945e1b6dacafe863832f3"

    kb_root = os.path.join(RAGSERVER_ROOT, "knowledge_base", kb_id)
    working_dir = os.path.join(kb_root, "rag_storage")
    workspace = kb_id

    rag = RagService(working_dir=working_dir, workspace=workspace)

    from gpt_researcher.vector_store import RagServerVectorStore
    query="写一篇关于“意大利文艺复兴艺术”的报告。要求包含：历史语境与人文主义、艺术特征（写实、解剖、透视代表性案例分析（至少2个）、与中世纪艺术的关键差异、局限与争议。最后给参考文献（按文档名列出），不要引用知识库外信息。"

    async def get_chunks_bridge(prompt: str, params: dict):
        from lightrag.base import QueryParam

        top_k = int(params.get("top_k", 8))
        query_param = QueryParam(mode="mix", top_k=top_k, chunk_top_k=top_k, stream=False)
        return await rag.get_chunks(prompt, query_param)

    vector_store = RagServerVectorStore(get_chunks=get_chunks_bridge, knowledge_base_id=kb_id)

    # 1) 主研究
    main_researcher = GPTResearcher(
        query=query,
        report_type="research_report",
        report_source="langchain_vectorstore",
        vector_store=vector_store,
        vector_store_filter={"kb_id": kb_id},
        tone=Tone.Objective,
        verbose=True,
    )
    await main_researcher.conduct_research()

    # 2) 生成 subtopics（outline topics）
    subtopics_data = await main_researcher.get_subtopics()
    subtopics: list[str] = []
    if subtopics_data and getattr(subtopics_data, "subtopics", None):
        subtopics = [st.task for st in subtopics_data.subtopics if getattr(st, "task", None)]

    # 3) 全局去重状态
    existing_headers: list[dict] = []
    global_context: list[str] = main_researcher.context or []
    global_written_sections: list[dict] = []
    global_urls: set[str] = set(main_researcher.visited_urls or set())

    introduction = await main_researcher.write_introduction()

    # 4) 每个 subtopic：研究 + 写段落 + 去重
    report_body_parts: list[str] = []

    for subtopic in subtopics:
        subtopic_assistant = GPTResearcher(
            query=subtopic,
            report_type="subtopic_report",
            report_source="langchain_vectorstore",
            vector_store=vector_store,
            vector_store_filter={"kb_id": kb_id},
            parent_query=query,
            visited_urls=global_urls,
            agent=main_researcher.agent,
            role=main_researcher.role,
            tone=Tone.Objective,
            verbose=True,
        )

        subtopic_assistant.context = list(set(global_context))
        await subtopic_assistant.conduct_research()

        draft_section_titles = await subtopic_assistant.get_draft_section_titles(subtopic)
        if not isinstance(draft_section_titles, str):
            draft_section_titles = str(draft_section_titles)

        parsed_headers = main_researcher.extract_headers(draft_section_titles)
        parsed_header_texts = [h.get("text", "") for h in parsed_headers]

        relevant_contents = await subtopic_assistant.get_similar_written_contents_by_draft_section_titles(
            subtopic, parsed_header_texts, global_written_sections
        )

        section_md = await subtopic_assistant.write_report(existing_headers, relevant_contents)
        if section_md:
            report_body_parts.append(section_md)

            global_written_sections.extend(main_researcher.extract_sections(section_md))
            global_context = list(set(subtopic_assistant.context or []))
            global_urls.update(subtopic_assistant.visited_urls or set())
            existing_headers.append(
                {"subtopic task": subtopic, "headers": main_researcher.extract_headers(section_md)}
            )

    report_body = "\n\n\n".join(report_body_parts)

    # 5) 拼全文
    toc = main_researcher.table_of_contents(report_body)
    conclusion = await main_researcher.write_report_conclusion(report_body)
    conclusion_with_references = main_researcher.add_references(conclusion, global_urls)

    final_report = f"{introduction}\n\n{toc}\n\n{report_body}\n\n{conclusion_with_references}"
    print(final_report)


if __name__ == "__main__":
    asyncio.run(main())