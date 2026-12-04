"""Shared fakes and builders for the MathE sync pipeline tests."""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dataset_recsys.storage.qdrant_client import QdrantStorageClient


class FakeSyncer:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.is_running = False
        self.reconcile_called = False
        self.process_called = False
        self.status = {}

    def require_source_directories(self):
        pass

    def reconcile_sources(self):
        self.reconcile_called = True

    def process_pending_materials(self):
        self.process_called = True

    def requeue_documents_for_reprocessing(self):
        self.requeue_called = True
        return 0

    def get_sync_status(self):
        return dict(self.status)

    def save_sync_status(self, status):
        self.status = dict(status)

    def get_completed_materials(self):
        with self._get_sqlite_conn() as conn:
            rows = conn.execute(
                """
                SELECT id, type, platform_material_id, claude_ocr_text
                FROM sync_entries
                WHERE status = 'completed'
                  AND type IN ('document', 'video')
                  AND claude_ocr_text IS NOT NULL
                  AND claude_ocr_text != ''
                ORDER BY type, id
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def _get_sqlite_conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def get(self) -> pd.DataFrame:
        """Mirrors the production MathE_Syncer.get() method using SQLite."""
        with self._get_sqlite_conn() as conn:
            df = pd.read_sql_query("SELECT * FROM sync_entries", conn)

        if df.empty:
            return pd.DataFrame(
                columns=[
                    "id",
                    "source_type",
                    "claude_ocr_text",
                    "status",
                    "material_id",
                    "pdf_path",
                ]
            )

        df["material_id"] = df["id"]
        df["source_type"] = df["id"].apply(lambda p: Path(p).suffix.lstrip('.').lower())
        df["pdf_path"] = df["internal_pdf_path"]

        return df.replace("", pd.NA)

MATHE = QdrantStorageClient.COLLECTION_MATHE
PIPELINES = pytest.mark.parametrize(
    "pipeline_name",
    ["run_full_mathe_pipeline", "run_incremental_mathe_pipeline"],
)


def store_materials(qdrant, application, vectors):
    qdrant.store_embeddings(
        application=application,
        dataset_ids=list(vectors),
        embeddings=np.array(list(vectors.values()), dtype=float),
        embedding_inputs=[f"text {material_id}" for material_id in vectors],
        embedding_model="test-model",
        collection_name=MATHE,
    )


def write_catalog(db_path, rows):
    """Create a sync catalog from (id, type, text, status, platform_id) rows."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sync_entries (
                id TEXT PRIMARY KEY,
                type TEXT NOT NULL,
                claude_ocr_text TEXT,
                status TEXT NOT NULL,
                platform_material_id TEXT
            )
            """
        )
        conn.executemany(
            "INSERT INTO sync_entries VALUES (?, ?, ?, ?, ?)",
            rows,
        )


def encode_from(vectors_by_text, encoded_texts):
    """Build an encode_texts stand-in that records what it was asked to embed."""

    def fake_encode_texts(texts, model_name):
        encoded_texts.extend(texts)
        return np.array([vectors_by_text[text] for text in texts], dtype=float)

    return fake_encode_texts


def stored_rankings(qdrant, application):
    return {
        material_id: qdrant.get_recommendations_with_scores(
            application, material_id, collection_name=MATHE
        )
        for material_id in qdrant.list_entities(application, MATHE)
    }


# Adding materials one sync at a time must end in the same index as a single
# full rebuild of the same catalog: every material keeps its complete ranking.


class MissingDirectoriesSyncer(FakeSyncer):
    def require_source_directories(self):
        raise FileNotFoundError("MathE sync cannot start")


# A sync with unmounted material directories must stop before reconciliation,
# so it can never treat missing folders as removed materials.


def syncer_with_materials(db_path, rows):
    """A FakeSyncer whose catalog lists (id, type, platform_id, text) rows.

    Rows may share an id, as videos shared by several MathE materials do.
    """
    syncer = FakeSyncer(db_path)
    syncer.get_completed_materials = lambda: [
        {
            "id": entry_id,
            "type": material_type,
            "platform_material_id": platform_id,
            "claude_ocr_text": text,
        }
        for entry_id, material_type, platform_id, text in rows
    ]
    return syncer


SHARED_VIDEO_ROWS = [
    ("abcdefghijk", "video", "598", "shared lesson"),
    ("abcdefghijk", "video", "657", "shared lesson"),
    ("zyxwvutsrqp", "video", "700", "other lesson"),
]
SHARED_VIDEO_VECTORS = {"shared lesson": [1.0, 0.0], "other lesson": [0.8, 0.6]}
