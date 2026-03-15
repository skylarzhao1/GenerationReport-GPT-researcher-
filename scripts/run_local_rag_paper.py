import os
import sys
import asyncio
# python -m scripts.run_local_rag_paper

RAGSERVER_ROOT = "/Users/xinglanzhao/Desktop/Desktop/XinglanLaptop/beijingintership/RagServer"
sys.path.insert(0, RAGSERVER_ROOT)

from service.RagService import RagService  #
from gpt_researcher import GPTResearcher
from gpt_researcher.utils.enum import Tone




async def main():
    kb_id = "c22bce4637e945e1b6dacafe863832f3"

    kb_root = os.path.join(RAGSERVER_ROOT, "knowledge_base", kb_id)
    working_dir = os.path.join(kb_root, "rag_storage")
    workspace = kb_id   

    rag = RagService(working_dir=working_dir, workspace=workspace)

    from gpt_researcher.vector_store import RagServerVectorStore

    query = "写一篇关于“意大利文艺复兴艺术”的报告。要求包含：历史语境与人文主义、艺术特征（写实、解剖、透视）、典型题材与赞助/委托机制、代表性案例分析（至少2个）、与中世纪艺术的关键差异、局限与争议。最后给参考文献（按文档名列出），不要引用知识库外信息。"

    async def get_chunks_bridge(prompt: str, params: dict):
        """
        GPTR VectorStore API -> RagServer API bridge.

        GPTR passes params like: {"knowledge_base_id": ..., "top_k": ..., ...}
        RagService.get_chunks expects a LightRAG `QueryParam` object.
        """
        from lightrag.base import QueryParam

        top_k = int(params.get("top_k", 8))
        query_param = QueryParam(mode="mix", top_k=top_k, chunk_top_k=top_k, stream=False)
        return await rag.get_chunks(prompt, query_param)


    vector_store = RagServerVectorStore(get_chunks=get_chunks_bridge, knowledge_base_id=kb_id)


    researcher = GPTResearcher(
        query=query,
        report_type="research_report",
        report_source="langchain_vectorstore",
        vector_store=vector_store,
        vector_store_filter={"kb_id": kb_id},
        tone=Tone.Objective,
        verbose=True,
    )

    await researcher.conduct_research()
    report = await researcher.write_report()
    print(report)

if __name__ == "__main__":
    asyncio.run(main())