"""MathE syncer and the material registry: video links, YouTube IDs and registry gaps."""


import pytest

import dataset_recsys.utils.mathe_syncer as mathe_syncer_module


def test_materials_sharing_a_video_are_all_kept_with_one_transcript(
    tmp_path,
    monkeypatch,
    caplog,
):
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)
    (syncer._transcript_dir / "abcdefghijk.txt").write_text(
        "shared transcript",
        encoding="utf-8",
    )
    video_rows = [
        {
            "platform_material_id": 598,
            "link": "https://www.youtube.com/watch?v=abcdefghijk",
            "platform_type": 1,
        },
        {
            "platform_material_id": 657,
            "link": "https://youtu.be/abcdefghijk",
            "platform_type": 2,
        },
        {
            "platform_material_id": 700,
            "link": "Zyxwvutsrqp",
            "platform_type": 1,
        },
        {
            "platform_material_id": 812,
            "link": "https://example.com/not-youtube",
            "platform_type": 1,
        },
    ]

    class FakeMatheClient:
        def get_video_materials(self):
            return video_rows

        def close(self):
            pass

    monkeypatch.setattr(syncer, "_get_mathe_client", FakeMatheClient)
    with caplog.at_level("WARNING", logger=mathe_syncer_module.__name__):
        syncer.reconcile_sources()

    # One catalog entry, and so one transcription, per YouTube video.
    entries = {entry["id"]: entry for entry in syncer.get_raw()}
    assert set(entries) == {"abcdefghijk", "Zyxwvutsrqp"}
    assert entries["abcdefghijk"]["platform_material_id"] == "598"

    # Every MathE material is linked to its video with its own subtype.
    assert syncer.catalog.list_video_material_links() == [
        {"platform_material_id": "700", "video_id": "Zyxwvutsrqp", "content_subtype": "video_lesson"},
        {"platform_material_id": "598", "video_id": "abcdefghijk", "content_subtype": "video_lesson"},
        {"platform_material_id": "657", "video_id": "abcdefghijk", "content_subtype": "video_review"},
    ]

    # Both materials of the shared video are indexed with its transcript;
    # the pending video is not yet.
    assert syncer.get_completed_materials() == [
        {"id": "abcdefghijk", "type": "video", "platform_material_id": "598", "claude_ocr_text": "shared transcript"},
        {"id": "abcdefghijk", "type": "video", "platform_material_id": "657", "claude_ocr_text": "shared transcript"},
    ]

    # A skipped link is reported, not dropped silently.
    assert any("812" in record.getMessage() for record in caplog.records)


def test_video_links_follow_the_registry(tmp_path, monkeypatch):
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)
    video_rows = [
        {"platform_material_id": 598, "link": "abcdefghijk", "platform_type": 1},
        {"platform_material_id": 657, "link": "abcdefghijk", "platform_type": 2},
    ]

    class FakeMatheClient:
        def get_video_materials(self):
            return video_rows

        def close(self):
            pass

    monkeypatch.setattr(syncer, "_get_mathe_client", FakeMatheClient)
    syncer.reconcile_sources()
    video_rows[:] = [video_rows[1]]
    syncer.reconcile_sources()

    assert syncer.catalog.list_video_material_links() == [
        {"platform_material_id": "657", "video_id": "abcdefghijk", "content_subtype": "video_review"},
    ]
    assert syncer.get_raw()[0]["platform_material_id"] == "657"


def test_failed_registry_lookup_keeps_video_links(tmp_path, monkeypatch):
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)

    class FakeMatheClient:
        def get_video_materials(self):
            return [
                {"platform_material_id": 598, "link": "abcdefghijk", "platform_type": 1},
                {"platform_material_id": 657, "link": "abcdefghijk", "platform_type": 2},
            ]

        def close(self):
            pass

    class FailingMatheClient:
        def get_video_materials(self):
            raise RuntimeError("registry unavailable")

        def close(self):
            pass

    monkeypatch.setattr(syncer, "_get_mathe_client", FakeMatheClient)
    syncer.reconcile_sources()
    monkeypatch.setattr(syncer, "_get_mathe_client", FailingMatheClient)
    syncer.reconcile_sources()

    assert [
        link["platform_material_id"]
        for link in syncer.catalog.list_video_material_links()
    ] == ["598", "657"]


def test_completed_video_without_links_uses_its_own_material_id(tmp_path):
    # A catalog written before links existed has no rows in the link table
    # until the next reconciliation.
    catalog = mathe_syncer_module.MathESyncCatalog(tmp_path / "syncer.db")
    with catalog.connection() as conn:
        conn.execute(
            """
            INSERT INTO sync_entries (
                id, type, claude_ocr_text, status, platform_material_id
            ) VALUES ('abcdefghijk', 'video', 'transcript', 'completed', '598')
            """
        )

    assert catalog.list_completed_materials() == [
        {"id": "abcdefghijk", "type": "video", "platform_material_id": "598", "claude_ocr_text": "transcript"},
    ]


class _RegistryClient:
    """A MathE registry with no videos and the given document rows."""

    def __init__(self, documents):
        self.documents = documents

    def get_video_materials(self):
        return []

    def get_document_materials(self):
        if isinstance(self.documents, Exception):
            raise self.documents
        return self.documents

    def close(self):
        pass


def test_registry_documents_without_a_source_file_are_recorded(
    tmp_path,
    monkeypatch,
    caplog,
):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "221.pdf").write_bytes(b"present")
    # On disk but not in the registry: still indexed, and reported.
    (pdf_dir / "230.pdf").write_bytes(b"unlisted")

    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)
    registry = _RegistryClient(
        [
            {"platform_material_id": 221, "file_ext": "pdf"},
            {"platform_material_id": 222, "file_ext": "pdf"},
            {"platform_material_id": 223, "file_ext": "docx"},
            {"platform_material_id": 224, "file_ext": "doc"},
            {"platform_material_id": 225, "file_ext": ""},
        ]
    )
    monkeypatch.setattr(syncer, "_get_mathe_client", lambda: registry)

    with caplog.at_level("WARNING", logger=mathe_syncer_module.__name__):
        syncer.reconcile_sources()

    assert syncer.get_document_registry_gaps() == [
        {"platform_material_id": "222", "file_ext": "pdf", "reason": "missing_source_file"},
        {"platform_material_id": "223", "file_ext": "docx", "reason": "missing_source_file"},
        {"platform_material_id": "224", "file_ext": "doc", "reason": "unsupported_extension"},
        {"platform_material_id": "225", "file_ext": "", "reason": "unsupported_extension"},
        {"platform_material_id": "230", "file_ext": "pdf", "reason": "not_in_registry"},
    ]
    messages = [record.getMessage() for record in caplog.records]
    assert any("missing_source_file" in m and "222, 223" in m for m in messages)
    assert any("unsupported_extension" in m and "224, 225" in m for m in messages)
    assert any("not_in_registry" in m and "230" in m for m in messages)
    # Discovery itself is unchanged.
    assert {entry["id"] for entry in syncer.get_raw()} == {"221.pdf", "230.pdf"}


def test_document_gaps_clear_once_the_file_is_mounted(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)
    registry = _RegistryClient([{"platform_material_id": 222, "file_ext": "pdf"}])
    monkeypatch.setattr(syncer, "_get_mathe_client", lambda: registry)

    syncer.reconcile_sources()
    assert [gap["platform_material_id"] for gap in syncer.get_document_registry_gaps()] == ["222"]

    (pdf_dir / "222.pdf").write_bytes(b"now mounted")
    syncer.reconcile_sources()
    assert syncer.get_document_registry_gaps() == []


def test_failed_document_registry_lookup_keeps_previous_gaps(tmp_path, monkeypatch):
    (tmp_path / "pdfs").mkdir()
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)
    registry = _RegistryClient([{"platform_material_id": 222, "file_ext": "pdf"}])
    monkeypatch.setattr(syncer, "_get_mathe_client", lambda: registry)
    syncer.reconcile_sources()

    registry.documents = RuntimeError("registry unavailable")
    syncer.reconcile_sources()

    assert [gap["platform_material_id"] for gap in syncer.get_document_registry_gaps()] == ["222"]


def test_catalogued_legacy_document_is_not_reported_as_a_gap(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "221.pdf").write_bytes(b"present")
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)
    with syncer.catalog.connection() as conn:
        conn.execute(
            """
            INSERT INTO sync_entries (
                id, type, internal_pdf_path, claude_ocr_text, status,
                platform_material_id, content_subtype
            ) VALUES ('./221.pdf', 'document', './221.pdf', 'text', 'completed', '221', 'pdf')
            """
        )
    registry = _RegistryClient([{"platform_material_id": 221, "file_ext": "pdf"}])
    monkeypatch.setattr(syncer, "_get_mathe_client", lambda: registry)

    syncer.reconcile_sources()

    assert syncer.get_document_registry_gaps() == []


def test_unregistered_material_in_several_formats_is_reported_once(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "271.pdf").write_bytes(b"pdf copy")
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)
    with syncer.catalog.connection() as conn:
        # A converted DOCX of the same material already in the catalog.
        conn.execute(
            """
            INSERT INTO sync_entries (
                id, type, internal_pdf_path, status,
                platform_material_id, content_subtype
            ) VALUES ('271.docx', 'document', '/tmp/271_docx.pdf', 'pending', '271', 'docx')
            """
        )
    registry = _RegistryClient([{"platform_material_id": 221, "file_ext": "pdf"}])
    monkeypatch.setattr(syncer, "_get_mathe_client", lambda: registry)

    syncer.reconcile_sources()

    assert syncer.get_document_registry_gaps() == [
        {"platform_material_id": "221", "file_ext": "pdf", "reason": "missing_source_file"},
        {"platform_material_id": "271", "file_ext": "docx, pdf", "reason": "not_in_registry"},
    ]


def test_unregistered_file_stops_being_reported_once_registered(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "271.pdf").write_bytes(b"present")
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)
    registry = _RegistryClient([])
    monkeypatch.setattr(syncer, "_get_mathe_client", lambda: registry)

    syncer.reconcile_sources()
    assert [gap["reason"] for gap in syncer.get_document_registry_gaps()] == ["not_in_registry"]

    registry.documents = [{"platform_material_id": 271, "file_ext": "pdf"}]
    syncer.reconcile_sources()
    assert syncer.get_document_registry_gaps() == []


@pytest.mark.parametrize(
    "link",
    [
        "abcdefghijk",
        " abcdefghijk ",
        "https://www.youtube.com/watch?v=abcdefghijk",
        "https://youtube.com/watch?feature=share&v=abcdefghijk&t=10",
        "https://m.youtube.com/watch?app=desktop&amp;v=abcdefghijk",
        "https://music.youtube.com/watch?v=abcdefghijk&list=x",
        "HTTPS://WWW.YOUTUBE.COM/WATCH?V=abcdefghijk",
        "https://youtu.be/abcdefghijk?si=xyz",
        "youtu.be/abcdefghijk",
        "www.youtube.com/v/abcdefghijk",
        "https://www.youtube.com/shorts/abcdefghijk",
        "https://www.youtube.com/live/abcdefghijk?feature=share",
        "https://www.youtube-nocookie.com/embed/abcdefghijk?rel=0",
        '<iframe src="https://www.youtube.com/embed/abcdefghijk" frameborder="0">',
    ],
)
def test_youtube_link_forms_resolve_to_the_video_id(tmp_path, monkeypatch, link):
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)

    assert syncer._is_youtube_asset(link)
    assert syncer._extract_video_id(link) == "abcdefghijk"


@pytest.mark.parametrize(
    "link",
    [
        "https://www.youtube.com/watch?v=abcdefghijkl",
        "https://www.youtube.com/playlist?list=PLabcdefghijk",
        "https://www.youtube.com/channel/UCabcdefghij",
        "https://vimeo.com/123456789",
        "",
        # Incomplete values stored in MathE records.
        "Test",
        "Og9zGParQ",
        "0&p3e:27170",
        "efficients/",
        "duction",
        "ZZGA&t=521s",
        "abcdefghijkl&t",
        "a watch?v=abcdefghijk",
    ],
)
def test_links_naming_no_youtube_video_are_rejected(tmp_path, monkeypatch, link):
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)

    if syncer._is_youtube_asset(link):
        with pytest.raises(ValueError):
            syncer._extract_video_id(link)


class _VideoRegistryClient:
    def __init__(self, videos):
        self.videos = videos

    def get_video_materials(self):
        if isinstance(self.videos, Exception):
            raise self.videos
        return self.videos

    def get_document_materials(self):
        return []

    def close(self):
        pass


def test_unindexed_video_materials_are_reported_with_a_reason(
    tmp_path, monkeypatch
):
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)
    (syncer._transcript_dir / "doneVideo01.txt").write_text("transcript", encoding="utf-8")
    registry = _VideoRegistryClient(
        [
            {"platform_material_id": 487, "link": "https://vimeo.com/123", "platform_type": 1},
            {"platform_material_id": 515, "link": "removedVid1", "platform_type": 1},
            {"platform_material_id": 609, "link": "pendingVid1", "platform_type": 1},
            {"platform_material_id": 700, "link": "blockedVid1", "platform_type": 2},
            {"platform_material_id": 719, "link": "https://youtu.be/removedVid1", "platform_type": 2},
            {"platform_material_id": 800, "link": "doneVideo01", "platform_type": 1},
        ]
    )
    monkeypatch.setattr(syncer, "_get_mathe_client", lambda: registry)
    syncer.reconcile_sources()
    syncer.catalog.update_processing_result(
        entry_id="removedVid1",
        status="failed",
        text=(
            "Transcription Failed: ERROR: [youtube] removedVid1: Video "
            "unavailable. This video has been removed by the uploader"
        ),
    )
    syncer.catalog.update_processing_result(
        entry_id="blockedVid1",
        status="failed",
        text="Transcription Failed: Sign in to confirm you're not a bot",
    )

    assert syncer.get_video_registry_gaps() == [
        {"platform_material_id": "487", "video_id": None, "link": "https://vimeo.com/123", "reason": "unrecognised_link"},
        {"platform_material_id": "515", "video_id": "removedVid1", "link": "removedVid1", "reason": "video_unavailable"},
        {"platform_material_id": "609", "video_id": "pendingVid1", "link": "pendingVid1", "reason": "pending"},
        {"platform_material_id": "700", "video_id": "blockedVid1", "link": "blockedVid1", "reason": "transcription_failed"},
        # Shares the removed video of 515.
        {"platform_material_id": "719", "video_id": "removedVid1", "link": "removedVid1", "reason": "video_unavailable"},
    ]


def test_link_gaps_follow_the_registry_and_survive_a_failed_lookup(
    tmp_path, monkeypatch
):
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)
    registry = _VideoRegistryClient(
        [{"platform_material_id": 705, "link": "https://example.com/video", "platform_type": 1}]
    )
    monkeypatch.setattr(syncer, "_get_mathe_client", lambda: registry)
    syncer.reconcile_sources()
    assert [gap["platform_material_id"] for gap in syncer.get_video_registry_gaps()] == ["705"]

    registry.videos = RuntimeError("registry unavailable")
    syncer.reconcile_sources()
    assert [gap["platform_material_id"] for gap in syncer.get_video_registry_gaps()] == ["705"]

    registry.videos = [
        {"platform_material_id": 705, "link": "https://www.youtube.com/shorts/fixedVideo1", "platform_type": 1}
    ]
    syncer.reconcile_sources()
    assert syncer.get_video_registry_gaps() == [
        {"platform_material_id": "705", "video_id": "fixedVideo1", "link": "https://www.youtube.com/shorts/fixedVideo1", "reason": "pending"},
    ]


@pytest.mark.parametrize(
    ("link", "video_id"),
    [
        # Values stored in MathE records without the YouTube domain.
        ("odkaPgWPQGo&t", "odkaPgWPQGo"),
        ("watch?v=KQ5tyLxCgb8", "KQ5tyLxCgb8"),
        ("KQ5tyLxCgb8?t=10", "KQ5tyLxCgb8"),
        ("/watch?feature=share&v=KQ5tyLxCgb8&t=5s", "KQ5tyLxCgb8"),
    ],
)
def test_links_without_the_youtube_domain_resolve(tmp_path, monkeypatch, link, video_id):
    syncer = mathe_syncer_module.MathE_Syncer(base_dir=tmp_path)

    assert syncer._is_youtube_asset(link)
    assert syncer._extract_video_id(link) == video_id
