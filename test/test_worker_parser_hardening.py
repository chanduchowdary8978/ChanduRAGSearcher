import io

from docx import Document
from worker.ingest import parse, chunks


def test_docx_parser_extracts_paragraphs_and_table_cells_in_order():
    doc = Document()
    doc.add_paragraph("Document introduction")

    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Component"
    table.cell(0, 1).text = "Purpose"
    table.cell(1, 0).text = "Qdrant"
    table.cell(1, 1).text = "Vector search"

    doc.add_paragraph("Document conclusion")

    stream = io.BytesIO()
    doc.save(stream)

    extracted = parse(stream.getvalue(), ".docx")[0][1]

    assert "Document introduction" in extracted
    assert "Component | Purpose" in extracted
    assert "Qdrant | Vector search" in extracted
    assert "Document conclusion" in extracted

    assert extracted.index("Document introduction") < extracted.index("Component | Purpose")
    assert extracted.index("Qdrant | Vector search") < extracted.index("Document conclusion")


def test_chunker_rejects_invalid_overlap():
    try:
        list(chunks("sample text", size=10, overlap=10))
    except ValueError as exc:
        assert "Invalid chunk size or overlap" in str(exc)
    else:
        raise AssertionError("Invalid overlap should raise ValueError")
