"""Safe paths and ZIP extraction. An unsafe archive is refused as a whole."""

import re
import shutil
import stat
import unicodedata
import zipfile
from pathlib import Path, PurePosixPath

from annotation.store import AnnotationError

_DRIVE = re.compile(r"^[A-Za-z]:")
_IGNORED_NAMES = {".ds_store", "thumbs.db", "desktop.ini"}
_CHUNK = 1024 * 1024


class UnsafePath(AnnotationError):
    pass


def safe_relative(name):
    """Return a clean relative POSIX path, or raise UnsafePath."""
    if not isinstance(name, str) or not name.strip():
        raise UnsafePath("A file has no name.")
    text = unicodedata.normalize("NFC", name.replace("\\", "/"))
    if any(ord(character) < 32 or ord(character) == 127 for character in text):
        raise UnsafePath("A file name contains control characters.")
    if text.startswith("/") or _DRIVE.match(text):
        raise UnsafePath(f"{_short(text)} is an absolute path.")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if not parts:
        raise UnsafePath("A file has no name.")
    if ".." in parts:
        raise UnsafePath(f"{_short(text)} points outside the dataset.")
    if any(len(part.encode("utf-8")) > 240 for part in parts) or len(text) > 1000 or len(parts) > 32:
        raise UnsafePath(f"{_short(text)} is too long.")
    return "/".join(parts)


def is_ignored(relative):
    """Operating-system files that are not part of a dataset."""
    path = PurePosixPath(relative)
    return "__MACOSX" in path.parts or path.name.lower() in _IGNORED_NAMES or path.name.startswith("._")


def staged_path(root, relative):
    """Resolve inside root. The path was already cleaned; this is the second check."""
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if root not in path.parents:
        raise UnsafePath(f"{_short(relative)} points outside the dataset.")
    return path


def extract_zip(archive_path, destination, limits, progress=lambda done, total: None):
    """Check every entry, then extract. Sizes are counted from real bytes, not headers."""
    destination = Path(destination)
    try:
        archive = zipfile.ZipFile(archive_path)
    except (zipfile.BadZipFile, OSError, ValueError, NotImplementedError) as exc:
        raise AnnotationError("The file is not a valid ZIP archive.", 400) from exc
    with archive:
        entries = _checked_entries(archive, archive_path, limits)
        declared = sum(info.file_size for _relative, info in entries)
        destination.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(destination).free < declared + limits.free_bytes:
            raise AnnotationError("There is not enough free disk space to extract this archive.", 507)
        written = 0
        for index, (relative, info) in enumerate(entries, 1):
            target = staged_path(destination, relative)
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, open(target, "xb") as output:
                    while True:
                        chunk = source.read(_CHUNK)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > limits.extracted_bytes:
                            raise AnnotationError("The archive is larger than the import limit after extraction.", 413)
                        output.write(chunk)
            except AnnotationError:
                raise
            except (FileExistsError, NotADirectoryError, IsADirectoryError) as exc:
                raise UnsafePath(f"The archive contains conflicting entries for {_short(relative)}.") from exc
            except Exception as exc:  # zipfile raises zlib, CRC, and format errors here
                raise AnnotationError(f"The archive is damaged at {_short(relative)}.", 400) from exc
            if index % 50 == 0 or index == len(entries):
                progress(index, len(entries))
        return len(entries)


def _checked_entries(archive, archive_path, limits):
    entries = []
    seen = set()
    total = 0
    for info in archive.infolist():
        raw = getattr(info, "orig_filename", info.filename)
        if "\x00" in raw:
            raise UnsafePath("A file name contains control characters.")
        relative = safe_relative(info.filename)
        mode = info.external_attr >> 16
        kind = stat.S_IFMT(mode)
        if kind and not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise UnsafePath(f"{_short(relative)} is a link or a special file.")
        if info.is_dir():
            continue
        if info.flag_bits & 0x1:
            raise AnnotationError("The archive is password protected.", 400)
        if relative in seen:
            raise UnsafePath(f"The archive contains {_short(relative)} more than once.")
        seen.add(relative)
        total += info.file_size
        entries.append((relative, info))
        if len(entries) > limits.files:
            raise AnnotationError("The archive contains more files than the import limit.", 413)
        if total > limits.extracted_bytes:
            raise AnnotationError("The archive is larger than the import limit after extraction.", 413)
    packed = max(1, Path(archive_path).stat().st_size)
    if total > 100 * 1024 * 1024 and total / packed > limits.ratio:
        raise AnnotationError("The archive expands far more than a dataset should. It was not extracted.", 400)
    return [(relative, info) for relative, info in entries if not is_ignored(relative)]


def _short(text):
    text = str(text)
    return text if len(text) <= 120 else text[:117] + "..."
