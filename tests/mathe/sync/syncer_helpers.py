"""Shared data for the MathE syncer tests."""

LEGACY_SYNC_SCHEMA = """
    CREATE TABLE sync_entries (
        id TEXT PRIMARY KEY,
        type TEXT NOT NULL,
        source_value TEXT,
        internal_pdf_path TEXT,
        claude_ocr_text TEXT,
        status TEXT NOT NULL DEFAULT 'pending'
    )
"""
