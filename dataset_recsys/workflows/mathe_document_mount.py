"""Map a MoMa S3 archive to an existing directory on a trusted storage mount."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from dataset_recsys.errors import ServiceError


def mounted_document_directory(mount: Path, archive: str) -> Path:
    try:
        if not isinstance(archive, str) or not archive.isascii() or any(
            ord(ch) < 33 or ord(ch) == 127 for ch in archive
        ):
            raise ValueError
        uri = urlsplit(archive)
        if uri.scheme != "s3" or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", uri.netloc):
            raise ValueError
        if "?" in archive or "#" in archive or not uri.path.startswith("/"):
            raise ValueError
        parts = [uri.netloc]
        for encoded in uri.path[1:].removesuffix("/").split("/"):
            if re.search(r"%(?![0-9a-fA-F]{2})", encoded):
                raise ValueError
            part = unquote(encoded, errors="strict")
            if part in {"", ".", ".."} or any(ch in part for ch in "/\\%") or not part.isprintable():
                raise ValueError
            parts.append(part)
        if not mount.is_absolute():
            raise ValueError
        root = mount.resolve(strict=True)
        candidate = root.joinpath(*parts)
        if candidate.resolve(strict=True) != candidate or not candidate.is_dir():
            raise ValueError
        return candidate
    except (OSError, RuntimeError, ValueError):
        raise ServiceError(422, "INVALID_REQUEST", "The document archive is unavailable on the storage mount.", "user") from None
