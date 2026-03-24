from app.ingest import split_to_chunks


def test_split_to_chunks_units_are_chars():
    text = "汉" * 600
    docs = split_to_chunks(text, "a.txt", "doc-1")
    assert len(docs) >= 2
    assert all(len(d.page_content) <= 500 for d in docs)


def test_chunk_ids_and_source():
    docs = split_to_chunks("第一块内容。" * 80, "x.md", "did")
    assert docs[0].metadata["doc_id"] == "did"
    assert docs[0].metadata["source"] == "x.md"
    assert docs[0].metadata["chunk_id"].startswith("did:")
