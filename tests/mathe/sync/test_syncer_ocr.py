"""MathE syncer document OCR on SCAYLE and the recorded OCR model."""

import sqlite3

import pytest

import dataset_recsys.utils.mathe_syncer as mathe_syncer_module
from tests.mathe.sync.syncer_helpers import LEGACY_SYNC_SCHEMA


def _document_entry(tmp_path):
    pdf_path = tmp_path / "221.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 test")
    return {"id": "221.pdf", "internal_pdf_path": str(pdf_path)}


def test_syncer_uses_scayle_ocr_model(tmp_path, monkeypatch):
    monkeypatch.delenv("MATHE_OCR_BACKEND", raising=False)

    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)

    assert syncer.ocr_model == mathe_syncer_module.OCR_LLM


# MATHE_OCR_BACKEND used to select Bedrock. A value left in a deployment's
# configuration must not route OCR away from SCAYLE.
@pytest.mark.parametrize("value", ["bedrock", " Bedrock ", "tesseract"])
def test_retired_ocr_backend_setting_still_ocrs_with_scayle(
    value, tmp_path, monkeypatch, caplog
):
    monkeypatch.setenv("MATHE_OCR_BACKEND", value)
    calls = []

    def fake_ocr_file(path, **kwargs):
        calls.append(kwargs["llm"])
        return "scayle text"

    monkeypatch.setattr(mathe_syncer_module, "ocr_file", fake_ocr_file)

    with caplog.at_level("WARNING", logger=mathe_syncer_module.__name__):
        syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)
    entry = _document_entry(tmp_path)
    syncer._process_document_entry(entry)

    assert "MATHE_OCR_BACKEND" in caplog.text
    assert "always uses SCAYLE" in caplog.text
    assert entry["status"] == "completed"
    assert entry["claude_ocr_text"] == "scayle text"
    assert entry["ocr_model"] == mathe_syncer_module.OCR_LLM
    assert calls == [mathe_syncer_module.OCR_LLM]


def test_scayle_setting_for_retired_ocr_backend_does_not_warn(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setenv("MATHE_OCR_BACKEND", "scayle")

    with caplog.at_level("WARNING", logger=mathe_syncer_module.__name__):
        mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)

    assert "MATHE_OCR_BACKEND" not in caplog.text


def test_scayle_document_ocr_skips_text_layer_and_uses_math_prompt(
    tmp_path, monkeypatch
):
    calls = []

    def fake_ocr_file(path, **kwargs):
        calls.append({"path": path, **kwargs})
        return "$x^2$"

    monkeypatch.setattr(mathe_syncer_module, "ocr_file", fake_ocr_file)
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)
    entry = _document_entry(tmp_path)

    syncer._process_document_entry(entry)

    assert entry["status"] == "completed"
    assert entry["claude_ocr_text"] == "$x^2$"
    assert calls == [
        {
            "path": entry["internal_pdf_path"],
            "llm": mathe_syncer_module.OCR_LLM,
            "prefer_text_layer": False,
            "prompt": mathe_syncer_module.SCAYLE_OCR_PROMPT,
        }
    ]


def test_scayle_document_ocr_marks_empty_text_as_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(mathe_syncer_module, "ocr_file", lambda path, **kwargs: "  \n")
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)
    entry = _document_entry(tmp_path)

    syncer._process_document_entry(entry)

    assert entry["status"] == "failed"
    assert entry["claude_ocr_text"] == "OCR Failed: SCAYLE OCR returned empty text"


def _insert_pending_entry(syncer, entry_id, entry_type, pdf_path=None):
    with syncer.catalog.connection() as conn:
        conn.execute(
            """
            INSERT INTO sync_entries (id, type, internal_pdf_path, status)
            VALUES (?, ?, ?, 'pending')
            """,
            (entry_id, entry_type, pdf_path),
        )


def _entries_by_id(syncer):
    return {entry["id"]: entry for entry in syncer.get_raw()}


# Rows processed before the column existed have an unrecorded OCR model, so the
# migration must add the column without guessing a value for them.
def test_migration_adds_ocr_model_column_without_backfilling(tmp_path, monkeypatch):
    db_path = tmp_path / "syncer.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(LEGACY_SYNC_SCHEMA)
        conn.execute(
            """
            INSERT INTO sync_entries (id, type, claude_ocr_text, status)
            VALUES ('221.pdf', 'document', 'old text', 'completed')
            """
        )

    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)

    entry = _entries_by_id(syncer)["221.pdf"]
    assert "ocr_model" in entry
    assert entry["ocr_model"] is None
    assert entry["claude_ocr_text"] == "old text"
    assert entry["status"] == "completed"

    # Re-opening an already migrated catalog must not fail or change the row.
    reopened = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)
    assert _entries_by_id(reopened)["221.pdf"] == entry


def test_completed_document_records_the_ocr_model(tmp_path, monkeypatch):
    monkeypatch.setattr(
        mathe_syncer_module, "ocr_file", lambda path, **kwargs: "scayle text"
    )
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)
    pdf_path = _document_entry(tmp_path)["internal_pdf_path"]
    _insert_pending_entry(syncer, "221.pdf", "document", pdf_path)

    syncer.process_pending_materials()

    entry = _entries_by_id(syncer)["221.pdf"]
    assert entry["status"] == "completed"
    assert entry["claude_ocr_text"] == "scayle text"
    assert entry["ocr_model"] == mathe_syncer_module.OCR_LLM


def test_failed_document_ocr_does_not_record_a_model(tmp_path, monkeypatch):
    def failing_ocr_file(path, **kwargs):
        raise RuntimeError("SCAYLE unavailable")

    monkeypatch.setattr(mathe_syncer_module, "ocr_file", failing_ocr_file)
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)
    pdf_path = _document_entry(tmp_path)["internal_pdf_path"]
    _insert_pending_entry(syncer, "221.pdf", "document", pdf_path)

    syncer.process_pending_materials()

    entry = _entries_by_id(syncer)["221.pdf"]
    assert entry["status"] == "failed"
    assert entry["claude_ocr_text"] == "OCR Failed: SCAYLE unavailable"
    assert entry["ocr_model"] is None


def test_video_transcript_does_not_record_an_ocr_model(tmp_path, monkeypatch):
    def fake_process_video_entry(self, entry, whisper_model):
        entry["claude_ocr_text"] = "transcript"
        entry["status"] = "completed"

    monkeypatch.setattr(mathe_syncer_module, "WhisperModel", lambda *a, **k: object())
    monkeypatch.setattr(
        mathe_syncer_module.MathE_Syncer,
        "_process_video_entry",
        fake_process_video_entry,
    )
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)
    _insert_pending_entry(syncer, "abcdefghijk", "video")

    syncer.process_pending_materials()

    entry = _entries_by_id(syncer)["abcdefghijk"]
    assert entry["status"] == "completed"
    assert entry["claude_ocr_text"] == "transcript"
    assert entry["ocr_model"] is None


def test_empty_catalog_table_lists_the_ocr_model_column(tmp_path):
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)

    assert "ocr_model" in syncer.get().columns
