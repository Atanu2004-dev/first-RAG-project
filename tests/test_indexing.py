from langchain_core.documents import Document

import config
import src.indexing as indexing
from src.ingestion import load_document
from src.memory import add_exchange, create_memory, get_recent_messages
from src.reranking import keyword_rerank
from src.retrieval import fuse_results, recover_parents


def test_doc_store_round_trip(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "VECTORSTORE_DIR", tmp_path)
    monkeypatch.setattr(config, "DOC_STORE_PATH", tmp_path / "doc_store.json")
    parent = Document(
        page_content="Parent text",
        metadata={"filename": "sample.txt", "parent_id": "sample.txt::0"},
    )
    child = Document(
        page_content="Child text",
        metadata={"filename": "sample.txt", "parent_id": "sample.txt::0"},
    )

    indexing.save_doc_store([parent], [child])
    loaded_parents, loaded_children = indexing.load_doc_store()

    assert loaded_parents == [parent]
    assert loaded_children == [child]


def test_build_index_returns_document_count_and_saves_chunks(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(config, "VECTORSTORE_DIR", tmp_path)
    monkeypatch.setattr(config, "DOC_STORE_PATH", tmp_path / "doc_store.json")
    monkeypatch.setattr(indexing, "clear_index", lambda: None)
    monkeypatch.setattr(indexing, "create_vector_store", lambda children: None)
    document = Document(
        page_content="A sentence to index.",
        metadata={"filename": "sample.txt"},
    )

    stats = indexing.build_index([document])

    assert stats["documents"] == 1
    assert stats["parents"] > 0
    assert stats["children"] > 0
    parents, children = indexing.load_doc_store()
    assert len(parents) == stats["parents"]
    assert len(children) == stats["children"]


def test_docx_documents_are_loaded(tmp_path):
    from docx import Document as WordDocument

    path = tmp_path / "sample.docx"
    document = WordDocument()
    document.add_paragraph("DOCX content")
    document.save(path)

    documents = load_document(path)

    assert len(documents) == 1
    assert documents[0].page_content == "DOCX content"


def test_recent_messages_returns_history():
    memory = create_memory()
    add_exchange(memory, "Question", "Answer")

    messages = get_recent_messages(memory)

    assert [message.content for message in messages] == ["Question", "Answer"]


def test_keyword_reranker_scores_and_sorts_documents():
    relevant = Document(page_content="Refunds are allowed within 30 days.")
    irrelevant = Document(page_content="Office parking is available.")

    ranked = keyword_rerank("refunds 30 days", [irrelevant, relevant], keep=2)

    assert ranked == [relevant, irrelevant]
    assert ranked[0].metadata["rerank_score"] > ranked[1].metadata["rerank_score"]


def test_recover_parents_keeps_child_when_parent_is_missing():
    child = Document(
        page_content="Retrieved text",
        metadata={"parent_id": "missing-parent"},
    )

    assert recover_parents([child], {}) == [child]


def test_fuse_results_returns_documents_in_rank_order():
    first = Document(page_content="First", metadata={"chunk_id": "first"})
    second = Document(page_content="Second", metadata={"chunk_id": "second"})

    fused = fuse_results([[first, second]], top_k=2)

    assert fused == [first, second]
