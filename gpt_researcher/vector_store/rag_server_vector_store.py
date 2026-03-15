from __future__ import annotations

import inspect
import os
from typing import Any, Awaitable, Callable, Iterable

from langchain_core.documents import Document


class RagServerVectorStore:
    """
    Adapter that exposes a LangChain-like `asimilarity_search()` API on top of an
    existing RAG service that already stores chunked documents (e.g. rag_storage).

    GPTR will call:
      await vector_store.asimilarity_search(query=..., k=..., filter=...)

    This adapter turns your chunk results into `langchain_core.documents.Document`
    so GPTR can format them into context (Source/Title/Content) and write reports.
    """

    def __init__(
        self,
        *,
        get_chunks: Callable[[str, dict[str, Any]], Awaitable[Any]] | None = None,
        rag_service: Any | None = None,
        knowledge_base_id: str | None = None,
    ):
        if get_chunks is None and rag_service is None:
            raise ValueError("Provide either `get_chunks` or `rag_service`.")

        if get_chunks is None:
            if not hasattr(rag_service, "get_chunks"):
                raise ValueError("`rag_service` must have a `.get_chunks(prompt, params)` method.")
            get_chunks = rag_service.get_chunks

        self._get_chunks = get_chunks
        self._knowledge_base_id = knowledge_base_id

    async def asimilarity_search(self, *, query: str, k: int = 8, filter: dict | None = None):
        """
        Args:
            query: user query / sub-query
            k: top-k chunks to return
            filter: optional dict; you can pass kb_id, score_threshold, file filters, etc.

        Returns:
            List[Document]
        """
        filt = filter or {}
        kb_id = (
            filt.get("kb_id")
            or filt.get("knowledge_base_id")
            or self._knowledge_base_id
            or ""
        )
        score_threshold = filt.get("score_threshold")
        file_names = filt.get("file_names")

        params: dict[str, Any] = {
            "knowledge_base_id": kb_id,
            "top_k": k,
        }
        if score_threshold is not None:
            params["score_threshold"] = score_threshold
        if file_names is not None:
            params["file_names"] = file_names

     
        for key, value in filt.items():
            if key in {"kb_id", "knowledge_base_id", "score_threshold", "file_names"}:
                continue
            params[key] = value

            #调用ragserver 的get_chunks（query,paramers)让lightrag从rag_storage 里检索出chunks

        chunks_obj = await self._maybe_await(self._get_chunks(query, params))
        items: Iterable[Any]
        if isinstance(chunks_obj, dict):
            items = chunks_obj.values()
        elif isinstance(chunks_obj, list):
            items = chunks_obj
        else:
            items = []

        docs: list[Document] = []
        for chunk in items:
            if not isinstance(chunk, dict):
                continue

            content = chunk.get("content") or chunk.get("raw_content") or ""
            if not content:
                continue

            file_path = chunk.get("file_path") or ""
            file_name = chunk.get("file_name") or (os.path.basename(file_path) if file_path else "")
            chunk_id = chunk.get("chunk_id") or chunk.get("_id") or ""
            img_url = chunk.get("img_url")
            score = chunk.get("score")

            metadata: dict[str, Any] = {
                # GPTR pretty-prints and references this as "Source: ..."
                "source": file_name,
                "chunk_id": chunk_id,
            }
            if img_url:
                metadata["img_url"] = img_url
            if score is not None:
                metadata["score"] = score
            if file_path:
                metadata["file_path"] = file_path
            if kb_id:
                metadata["kb_id"] = kb_id

            docs.append(Document(page_content=content, metadata=metadata))

        return docs

    async def _maybe_await(self, value):
        if inspect.isawaitable(value):
            return await value
        return value

