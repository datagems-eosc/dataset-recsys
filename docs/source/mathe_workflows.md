# MathE Workflows

This page describes how MathE teaching materials are turned into a searchable
index: discovery, text extraction, embedding, and publication to Qdrant. How a
question is then matched to materials is described in
[MathE Material Recommender](mathe_material_recommender.md).

## Sync, Extraction, and Refresh

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 22, 'rankSpacing': 22, 'curve': 'linear'}, 'themeVariables': {'fontSize': '12px', 'lineColor': '#9E9E9E', 'edgeLabelBackground':'#ffffff', 'primaryBorderColor':'#BDBDBD', 'clusterBorder':'#E0E0E0', 'lineWidth':'0\.9px'}}}%%
flowchart TB
    A[MathE Sync API Trigger] --> B[Discover Material Inputs]
    B --> C[Native PDFs]
    B --> D["DOCX / PPTX"]
    B --> E[YouTube Videos]
    D --> F[Convert to PDF with LibreOffice]
    C --> G[Document OCR with a Vision Language Model]
    F --> G
    E --> H[Download Audio with yt-dlp]
    H --> I[Transcribe with faster-whisper]
    G --> J[Write Extracted Text to syncer.db]
    I --> J
    I --> K[Cache Transcript TXT]
    J --> L["Embed Material Text with BAAI/bge-m3"]
    L --> M[Store Document and Video Embeddings in Qdrant]
    L --> N[Rank Materials of the Same Kind Against Each Other]
    N --> O["Store Each Material's Ranking in Qdrant"]

    classDef trigger fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20;
    classDef prep fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1;
    classDef compute fill:#FFF3E0,stroke:#FB8C00,stroke-width:2px,color:#E65100;
    classDef storage fill:#F3E5F5,stroke:#8E24AA,stroke-width:2px,color:#4A148C;

    class A trigger;
    class B,C,D,E,F,H,I prep;
    class G,L,N compute;
    class J,K,M,O storage;
```

This workflow is implemented by:

```text
dataset_recsys/utils/mathe_syncer.py
dataset_recsys/workflows/mathe_sync_pipeline.py
```

A sync first checks that the material folders exist and stops with an error if
one is missing, so an unmounted folder can never be mistaken for removed
materials.

### Text Extraction Methods

| Material | Method |
|---|---|
| PDF | Each page is rendered as an image and transcribed by a vision language model, with equations written in LaTeX and the document's own language kept. The PDF's embedded text layer is not used, because it garbles mathematical notation |
| DOCX, PPTX | Converted to PDF with LibreOffice, then handled like a PDF |
| YouTube video | The audio track is downloaded with `yt-dlp` and transcribed with `faster-whisper` (model `base`) |

Document OCR runs on the SCAYLE model service with `qwen3.6`, one request per
rendered page, at a sampling temperature of 0. The model that produced a
document's text is recorded with it (see [Output State](#output-state)).
Images up to `v0.4.47` could also OCR with Claude Sonnet 4.5 on Amazon Bedrock
(`MATHE_OCR_BACKEND=bedrock`); text produced that way keeps its recorded model
until the document is processed again. `MATHE_OCR_BACKEND` is no longer read:
if it is set to anything other than `scayle`, the syncer logs a warning and
still uses SCAYLE.

### Embedding and Ranking

Each completed text is embedded once with `BAAI/bge-m3`. Texts longer than the
model's 8192-token window are split into paragraphs, and the paragraph
embeddings are averaged. Within each content kind, every material is ranked
against all others by cosine similarity, and the complete ranking is stored
with the material.

The `/dataset-recsys/mathe/recommend/documents` endpoint builds its
request-time candidate pool from document teaching materials in the same
topic/subtopic as the question and scores their canonical platform IDs against
the `mathe_documents` embedding namespace.

The separate `/dataset-recsys/mathe/recommend/videos` endpoint builds the same
hard topic/subtopic pool using only video types `1` and `2`, then scores those
platform material IDs against `mathe_videos`.

### Precomputed Question Rankings

To avoid embedding and scoring a known question on every request, build a
snapshot in the environment that owns the MathE mirror, Qdrant index, and sync
status file:

```bash
poetry run python -m dataset_recsys.utils.mathe_precompute
```

The job uses the catalog's question text and the same document and video
rankers as the API. It stores each eligible candidate's cosine similarity,
keyword overlap, final score, and exclusion reason alongside the ordered
material IDs. The Qdrant alias `mathe_question_rankings` switches only after
the entire snapshot is written.

By default the API uses the snapshot and refreshes it after successful full
and incremental MathE syncs. Set `MATHE_PRECOMPUTED_RANKINGS=false` to disable
both behaviors. The API still checks authorization. It uses live scoring for unknown or edited questions,
an incompatible scoring configuration, or a missing or outdated snapshot.
An empty stored ranking is a valid result.

The CLI must use the same resolved document directory, Qdrant instance, model, and weights as
the API. Run one publisher at a time. The mirror is maintained outside this
repository: arrange for its update process to run the CLI after metadata edits,
or run it manually. Until then, changes to topics, keywords, and material
eligibility may leave rankings stale even when question text is unchanged.

Snapshots do not expire by age. The API skips a snapshot associated with an
earlier sync or incompatible question text or scoring configuration. The sync
status endpoint reports `ranking_refresh` as `disabled`, `running`, `completed`,
or `failed`, with timestamps and a question count after a successful refresh.
If refresh fails, material sync can still complete and the API uses live scoring.
CLI refresh results are reported in its logs.

## Sync Endpoints

Two endpoints start the workflow as a background task and return immediately.
Both accept the `user`, `dg_user` and `dg_system` roles.

```text
POST /dataset-recsys/mathe/sync
POST /dataset-recsys/mathe/sync/rebuild
```

An admin or system client registers the catalog by supplying
`document_dataset_id` and `relational_dataset_id` in the first rebuild request.
Use the canonical IDs from onboarding. MoMa can have multiple records that
reference the same database tables, so the operator must choose the canonical
record. The service validates the document archive against the mounted source
and verifies that the relational profile describes the mirror's material and
question tables. For the initial rebuild, the video registry lookup must
succeed so cached SQLite records cannot substitute for registry discovery.

The service records the binding in the Qdrant material collection's metadata
after the rebuild succeeds. Collection metadata requires Qdrant server 1.16.0
or later. Use one active MathE sync worker for the shared index. When upgrading an
existing index, complete initial registration before enabling user traffic.
Browse checks use the bound relational ID for videos and both IDs for documents
and combined status. Rebuilds and incremental syncs reuse the same binding.
The binding also records where the mirror database lives. On every `/sync` and
`/sync/rebuild` the service reads the relational dataset's graph from MoMa (with
the caller's token) and takes the host, port and database from its
`dg:DatabaseConnection` node (`contentUrl`, e.g.
`postgresql://<host>:<port>/<database>`) and the schema from its table nodes
(`<database>.<schema>.platform_materials`). The request is rejected with `422` if
there is not exactly one well-formed connection, or if the material and question
tables are missing. When the location in MoMa differs from the stored one, the
binding is updated before the sync runs, so the database can move without a
redeployment or a rebuild. The API reads the location from the binding; the
database username and password still come from `DB_DS_USER` and
`DB_DS_PASSWORD`.

A binding stored by an earlier version has no database location. A plain
`/sync` adds it. Until then the API can only serve MathE requests if
`DATAGEMS_POSTGRES_HOST` is still set.

If `MATHE_PATH` changes, the stored binding no longer matches. Sync returns
`503`, as do reads by users with browse grants.
Users without browse grants receive `403`; admin and system reads bypass the
binding check. Stop user traffic and retire any workers using the previous
source locations before re-registering. An admin or system client re-registers
by sending the source IDs again to `POST /sync/rebuild`.

`/sync` runs the incremental pipeline. After discovery and OCR it compares the
completed catalog with the stored `mathe_documents` and `mathe_videos`
collections: new materials are embedded and linked to the other materials of
their content kind, and materials no longer in the catalog are removed
together with every reference to them. A material that is already stored is
not embedded again, even if its text changed.

`/sync/rebuild` runs the full pipeline. It reruns OCR for each material, embeds every completed material
again and replaces both collections, so it also picks up changed text.

Both pipelines store the complete neighbor ranking for each material, so an
index built by incremental syncs matches one built by a full rebuild of the
same catalog. Materials that point to the same video have identical
embeddings and are left out of each other's neighbor lists; question rankings
keep both. `GET /dataset-recsys/mathe/status` reports the progress of
either run.

The recommendation endpoints answer `200` with an empty `recommendations` list
when there is nothing to recommend; they do not return `404`.

## Material Inputs

The syncer can prepare text from several material sources:

- native PDFs under `<document-directory>/pdfs`
- DOCX files under `<document-directory>/docxs`
- PPTX files under `<document-directory>/pptxs`
- YouTube videos discovered from the MathE platform registry

DOCX and PPTX materials are converted to temporary PDFs with LibreOffice before
OCR is applied.

Documents are discovered from these directories by file name: the file
`<platform_material_id>.<ext>` is the source of that MathE material. Each sync
also reads the document materials (`type = 3`) from the platform registry and
records every document that is in only one of the registry and the catalog,
with a reason:

- `missing_source_file`: in the registry with extension `pdf`, `docx` or
  `pptx`, but no matching file is mounted;
- `unsupported_extension`: in the registry with any other extension;
- `not_in_registry`: a mounted file that matches no registry document. It is
  still indexed.

The sync logs a warning per reason, and `GET /dataset-recsys/mathe/status`
returns the list as `document_registry_gaps`. If the registry cannot be read,
the previous list is kept.

For YouTube materials, the syncer accepts raw 11-character YouTube IDs and
YouTube URLs: watch links (`v=` anywhere in the query), `youtu.be` links, and
`/embed/`, `/v/`, `/e/`, `/shorts/` and `/live/` paths on youtube.com, its
subdomains and youtube-nocookie.com, with or without a scheme. Two forms
without the domain, seen in MathE records, are accepted too: a raw ID
followed by URL parameters (`odkaPgWPQGo&t`) and a bare watch path
(`watch?v=KQ5tyLxCgb8`). It uses
`yt-dlp` to download audio, `faster-whisper` to transcribe speech, and
`<document-directory>/transcripts/<video_id>.txt` as a local transcript cache.

Several MathE materials can point to the same video. The video is transcribed
and embedded once, and indexed under each of their material IDs.

`GET /dataset-recsys/mathe/status` returns `video_registry_gaps`: every video
material in the registry that is not indexed, with its video ID, link and a
reason:

- `unrecognised_link`: the link names no YouTube video; correct it in MathE;
- `video_unavailable`: YouTube reports the video removed, private or its
  account terminated. Only a transcript placed in
  `<document-directory>/transcripts/<video_id>.txt` can recover it;
- `transcription_failed`: any other download or transcription error;
- `pending`: not processed yet.

A material that shares a video is listed with that video's reason. Failed
videos are retried on every sync.

The MathE platform material types are:

- `1`: Video Lesson
- `2`: Video Review
- `3`: Teaching Material

The syncer discovers video materials and preserves their MathE identity with:

```text
SELECT id, link, type
FROM platform_materials
WHERE type IN (1, 2)
ORDER BY id;
```

This selects both video categories and excludes `type = 3` teaching materials.
After fetching links, the syncer extracts the YouTube ID from each value in
the forms listed above. Values without a recognisable ID are not queued; they
are logged and reported as `unrecognised_link` in `video_registry_gaps`.
Materials whose links name the same video share one catalog entry.

## Output State

The syncer writes its local processing catalog to:

```text
<document-directory>/syncer.db
```

This sqlite file is the syncer's checkpoint. It lets the next sync run know which
materials have already been discovered, which ones still need processing, and
which ones failed.

Each entry stores fields such as:

```text
id
type
source_value
internal_pdf_path
claude_ocr_text
ocr_model
status
platform_material_id
content_subtype
```

`claude_ocr_text` holds the extracted text whichever model produced it; the
column keeps its original name to avoid a schema change. `ocr_model` names the
model that produced a document's text. It is empty for videos, for failed OCR,
and for documents processed before the column was introduced, whose model was
not recorded.

The exact fields depend on the material type:

- PDFs, DOCX, and PPTX entries use `type: document` and usually include
  `internal_pdf_path`, pointing to either the native PDF or the temporary PDF
  produced by LibreOffice. Their subtype is `pdf`, `docx`, or `pptx`, and their
  numeric filename stem is retained as `platform_material_id`.
- YouTube entries use `type: video`, keep the original platform link in
  `source_value`, and store the transcript text in `claude_ocr_text`. Their
  `content_subtype` distinguishes `video_lesson` from `video_review`;
  `platform_material_id` stores the lowest `platform_materials.id` that
  points to the video; and the existing `id` stores the YouTube ID. There is
  one entry per video, so a shared video is transcribed once.
  `video_material_links` maps every MathE video material to its YouTube ID,
  with its own subtype; the material's text and embedding come from that
  entry. PostgreSQL discovery is exposed by
  `MatheMirrorClient.get_video_materials()` and
  `MatheMirrorClient.get_document_materials()`; the syncer does not contain or
  execute platform SQL directly.

`syncer.db` also holds the registry checks of the last sync that could read
the registry: `video_link_gaps` (video materials whose link names no video)
and `document_registry_gaps`. They are reported by the status endpoint.

`type` is the recommendation boundary: it is either `document` or `video`.
Audio is only an intermediate artifact in the video-to-audio-to-transcript
processing path and is not stored as the material type. The transitional
migration converts deployed `type: audio` rows to `type: video` in place.

`id` remains the processing key: a document filename or a YouTube ID.
API-facing identity and the document and video collections use
`platform_material_id`.

Existing SQLite catalogs are migrated in place. Missing columns are added with
`ALTER TABLE`, document identities are backfilled from numeric filenames, and
legacy audio entries are classified as videos. A legacy video receives its
MathE `platform_material_id` and lesson/review subtype on the next successful
PostgreSQL discovery pass. Until then, its `content_subtype` remains null rather
than introducing a video subtype that is not defined by MathE. This temporary
compatibility logic is isolated in `mathe_sync_migrations.py` so it can be
deleted after all deployed catalogs have been upgraded.

`status` controls what happens in later runs:

- `pending` means the material has been discovered but not successfully
  processed yet.
- `completed` means usable text exists in `claude_ocr_text`.
- `failed` means OCR or transcription failed. Every sync returns failed
  entries to `pending` and tries them again, so a video that YouTube no
  longer serves is retried, and fails, on each sync.

**TODO: Retry transient failures selectively.** Record the last attempt time,
and retry transient failures only after a configurable delay (for example, a
few hours), with a limit or backoff. Stop retrying materials that are
unavailable or removed, and configuration or access errors. The status
endpoint already separates `video_unavailable` from `transcription_failed`;
the retry policy does not use that yet.

Only completed entries with non-empty `claude_ocr_text` are used by the refresh
pipeline. Each text is embedded once and stored under every MathE material
linked to its entry. The pipeline publishes strict
`mathe_documents` and `mathe_videos` collections. They use
`platform_material_id` keys and compute neighbors independently, so their
recommendation lists cannot cross the document/video boundary. A completed
video without a resolved platform ID is skipped from `mathe_videos` until
PostgreSQL discovery enriches it. The mixed legacy `mathe` collection is
retired and no longer published.

For videos, the syncer also writes transcript backups to:

```text
<document-directory>/transcripts/<video_id>.txt
```

These backups let the syncer restore completed transcript text without
downloading and transcribing the same video again.

## Configuration

The syncer depends on the mounted material folder and on credentials for the
external systems it reads from or writes to.

### Resolve the document directory from MoMa

Set `MATHE_STORAGE_MOUNT` to the absolute storage mount that contains the
bucket directories. During registration the service resolves the document
dataset's S3 `archivedAt` as a bucket and key beneath that mount. The directory
must already exist. Symlinks within this path are rejected. The mounted tree
and its contents must be managed by trusted storage operators. The API and
the precomputation CLI must see the same mount and mirror configuration.

For an existing installation, keep `MATHE_PATH` during the transition. Add the
mount setting, then run a sync with the existing binding. MoMa must resolve to the same
document directory. Once the binding contains the archive, remove `MATHE_PATH`.
Subsequent reads and incremental syncs resolve the published archive locally.
Keep the legacy setting until the archive has been published. New installations
can start with the mount alone.

The mirror location follows the relational dataset in MoMa. A sync rejects a
change to the document directory for an existing mount-backed binding.

Under the resolved document directory,
the syncer expects or creates folders/files such as:

```text
pdfs/
docxs/
pptxs/
transcripts/
syncer.db
sync_status.json
cookies.txt
```

The syncer reads MathE platform material links from the mirror database. Its
location comes from MoMa through the catalog binding (see above), so only the
credentials are required:

```text
DB_DS_USER
DB_DS_PASSWORD
```

Optional overrides, each replacing one field of the MoMa location. Use them for
local runs through a port-forward; deployments leave them unset:

```text
DATAGEMS_POSTGRES_HOST
DATAGEMS_POSTGRES_PORT
DB_DS_NAME
DATAGEMS_POSTGRES_SCHEMA
```

The SCAYLE credentials used for document OCR:

```text
SCAYLE_BASE_URL
SCAYLE_USERNAME
SCAYLE_PASSWORD
SCAYLE_VERIFY_SSL
```

The embeddings and rankings are written to Qdrant:

```text
QDRANT_HOST
QDRANT_PORT
QDRANT_API_KEY
MATHE_EMBEDDING_MODEL  default BAAI/bge-m3
```

Video transcription depends on:

```text
ffmpeg
yt-dlp
faster-whisper
```

`yt-dlp` downloads the YouTube audio stream, `ffmpeg` extracts/converts the
audio, and `faster-whisper` produces the transcript. The container installs
`ffmpeg`; the Python dependencies are declared in `pyproject.toml`.

If `<document-directory>/cookies.txt` exists, `yt-dlp` uses it when downloading YouTube
audio. This is useful for videos that need consent/session cookies or are not
downloadable anonymously.
