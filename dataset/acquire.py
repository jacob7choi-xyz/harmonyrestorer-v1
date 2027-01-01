"""Download public domain classical recordings for training data.

Uses the `internetarchive` library (the official IA Python client) to
download from curated Musopen collections on archive.org. Also supports
a local manifest file for custom sources.

Known Musopen collections on Internet Archive:
    - musopen-lossless-dvd       Lossless DVD bundle
    - MusopenCollectionAsFlac    Full catalog as FLAC
    - Musopen-Libre              10.2 GB mixed collection

Usage:
    python -m dataset.acquire --output data/raw/
    python -m dataset.acquire --output data/raw/ --max-tracks 100
    python -m dataset.acquire --collection MusopenCollectionAsFlac --output data/raw/
    python -m dataset.acquire --manifest my_urls.json --output data/raw/

Requires:
    pip install internetarchive
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path, PurePosixPath
from typing import Any

import internetarchive as ia

from benchmark.atomic_write import write_atomically

logger = logging.getLogger(__name__)

# Audio file extensions we want to download
_AUDIO_EXTENSIONS = {".mp3", ".flac", ".wav", ".ogg"}

# Curated Musopen collection identifiers on Internet Archive.
# These are explicitly public domain / CC-licensed recordings.
_DEFAULT_COLLECTIONS = [
    "MusopenCollectionAsFlac",
]


def _is_one_name(name: str) -> bool:
    """True if name is one path component: no separator, and not '', '.' or '..'."""
    return name not in ("", ".", "..") and "/" not in name and "\\" not in name


def _stays_inside(name: str) -> bool:
    """True if a relative name joined to a folder stays in it: not absolute, no '..' part."""
    path = PurePosixPath(name)
    return bool(name) and not path.is_absolute() and ".." not in path.parts and "\\" not in name


def download_item(
    identifier: str,
    output_dir: Path,
    max_files: int | None = None,
    formats: set[str] | None = None,
    exclude_keywords: list[str] | None = None,
) -> int:
    """Download audio files from a single Internet Archive item.

    Args:
        identifier: Archive.org item identifier.
        output_dir: Directory to save downloaded files.
        max_files: Maximum number of files to download (None = all).
        formats: File extensions to download (default: all audio).
        exclude_keywords: Skip files whose name contains any of these
            (case-insensitive). Filtering happens before download to
            avoid wasting bandwidth.

    Returns:
        Number of files successfully downloaded.
    """
    # The identifier names a folder under the download folder, so it must be one name
    if not _is_one_name(identifier):
        logger.error("Refusing item identifier %r: it must be a single name", identifier)
        return 0
    if formats is None:
        formats = _AUDIO_EXTENSIONS

    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        item = ia.get_item(identifier)
    # internetarchive raises requests' errors, and requests.RequestException is an OSError:
    # HTTPError, JSONDecodeError and ProxyError were measured here, and HTTPError and
    # ChunkedEncodingError from a download (internetarchive 5.11.1, requests 2.34.2)
    except OSError as e:
        logger.error("Failed to fetch item %s: %s", identifier, e)
        return 0

    # Filter to audio files only, then exclude keywords (all before downloading)
    exclude_lower = [kw.lower() for kw in (exclude_keywords or [])]
    audio_files = [
        f
        for f in item.files
        if Path(f.get("name", "")).suffix.lower() in formats
        and not any(kw in f.get("name", "").lower() for kw in exclude_lower)
    ]

    if exclude_lower:
        total_audio = sum(
            1 for f in item.files if Path(f.get("name", "")).suffix.lower() in formats
        )
        logger.info(
            "Excluded %d files matching keywords %s",
            total_audio - len(audio_files),
            exclude_keywords,
        )

    if not audio_files:
        logger.warning("No audio files found in %s", identifier)
        return 0

    if max_files is not None:
        audio_files = audio_files[:max_files]

    logger.info(
        "Downloading %d audio files from %s (%s)",
        len(audio_files),
        identifier,
        item.metadata.get("title", identifier),
    )

    downloaded = sum(_download_one(item, identifier, f["name"], output_dir) for f in audio_files)

    # Clean up temp directory
    tmp_dir = output_dir / "_tmp_ia"
    if tmp_dir.exists():
        _rmtree_safe(tmp_dir)

    logger.info("Downloaded %d files from %s", downloaded, identifier)
    return downloaded


def _download_one(item: Any, identifier: str, filename: str, output_dir: Path) -> bool:
    """Download one listed file of an item to a flat name in output_dir.

    Args:
        item: The internetarchive Item the file belongs to.
        identifier: The item's identifier.
        filename: The file's name in the item's listing.
        output_dir: Directory the file is saved in.

    Returns:
        True if the file is in output_dir afterwards, including when it already was.
    """
    # The library joins the listed name to its folder without normalising it
    if not _stays_inside(filename):
        logger.warning("Skipping a file with an unsafe name in %s: %r", identifier, filename)
        return False
    # Flatten nested paths and prefix with identifier for uniqueness
    safe_name = f"{identifier}__{filename}".replace("/", "_")
    output_path = output_dir / safe_name

    if output_path.exists():
        logger.debug("Skipping (exists): %s", safe_name)
        return True

    try:
        logger.info("Downloading: %s", safe_name)
        item.download(
            files=[filename],
            destdir=str(output_dir / "_tmp_ia"),
            no_directory=False,
            retries=3,
        )

        # Move from IA's nested structure to flat output
        ia_path = output_dir / "_tmp_ia" / identifier / filename
        if not ia_path.exists():
            logger.warning("Expected file not found after download: %s", ia_path)
            return False
        # The library writes the file itself, so it is fsynced here before it is named
        with ia_path.open("rb") as written:
            os.fsync(written.fileno())
        ia_path.replace(output_path)
        return True

    except OSError as e:  # requests' errors, as for get_item above, and the fsync or move
        logger.error("Download failed for %s: %s", filename, e)
        if output_path.exists():
            output_path.unlink()
        return False


def search_and_download(
    query: str,
    output_dir: Path,
    max_tracks: int = 50,
    formats: set[str] | None = None,
    exclude_keywords: list[str] | None = None,
) -> int:
    """Search Internet Archive and download matching audio files.

    Args:
        query: Archive.org search query (e.g. 'collection:musopen').
        output_dir: Directory to save downloaded files.
        max_tracks: Maximum total files to download.
        formats: File extensions to download (default: all audio).
        exclude_keywords: Skip files whose name contains any of these
            (case-insensitive).

    Returns:
        Number of files successfully downloaded.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Searching: %s", query)

    try:
        search_iter = ia.search_items(query)
    except OSError as e:  # requests' errors; measured, the first request comes when iterating
        logger.error("Search failed: %s", e)
        return 0

    downloaded = 0
    items_seen = 0
    for result in search_iter:
        if downloaded >= max_tracks:
            break

        items_seen += 1
        identifier = result.get("identifier", "")
        remaining = max_tracks - downloaded
        downloaded += download_item(
            identifier,
            output_dir,
            max_files=remaining,
            formats=formats,
            exclude_keywords=exclude_keywords,
        )

    logger.info("Total downloaded: %d tracks from %d items", downloaded, items_seen)
    return downloaded


def acquire_from_collections(
    output_dir: Path,
    collections: list[str] | None = None,
    max_tracks: int = 50,
    formats: set[str] | None = None,
    exclude_keywords: list[str] | None = None,
) -> int:
    """Download from curated Musopen collections.

    Args:
        output_dir: Directory to save downloaded files.
        collections: List of IA item identifiers (default: Musopen collections).
        max_tracks: Maximum total files to download.
        formats: File extensions to download (default: all audio).
        exclude_keywords: Skip files whose name contains any of these
            (case-insensitive).

    Returns:
        Number of files successfully downloaded.
    """
    if collections is None:
        collections = _DEFAULT_COLLECTIONS

    downloaded = 0
    for identifier in collections:
        if downloaded >= max_tracks:
            break

        remaining = max_tracks - downloaded
        downloaded += download_item(
            identifier,
            output_dir,
            max_files=remaining,
            formats=formats,
            exclude_keywords=exclude_keywords,
        )

    logger.info("Total: %d tracks from %d collections", downloaded, len(collections))
    return downloaded


def acquire_from_manifest(
    manifest_path: Path,
    output_dir: Path,
    formats: set[str] | None = None,
    exclude_keywords: list[str] | None = None,
) -> int:
    """Download files from a JSON manifest.

    Manifest format:
        [
            {"url": "https://...", "filename": "recording.wav"},
            ...
        ]

    Args:
        manifest_path: Path to JSON manifest file.
        output_dir: Directory to save downloaded files.
        formats: File extensions to download (default: all).
        exclude_keywords: Skip files whose name contains any of these
            (case-insensitive).

    Returns:
        Number of files successfully downloaded.
    """
    import urllib.error
    import urllib.request

    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        with open(manifest_path) as f:
            entries = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.error("Failed to read manifest %s: %s", manifest_path, e)
        return 0

    if not isinstance(entries, list):
        logger.error("Manifest must be a JSON array, got %s", type(entries).__name__)
        return 0

    exclude_lower = [kw.lower() for kw in (exclude_keywords or [])]
    downloaded = 0

    for entry in entries:
        if not isinstance(entry, dict) or "url" not in entry:
            logger.warning("Skipping invalid manifest entry: %s", entry)
            continue

        url = entry["url"]
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            logger.warning("Skipping non-HTTP URL: %s", url)
            continue
        raw_filename = entry.get("filename", Path(url).name)
        if not isinstance(raw_filename, str):
            logger.warning("Skipping manifest entry whose filename is not text: %s", entry)
            continue

        # Sanitize filename to prevent path traversal
        filename = raw_filename.replace("/", "_").replace("\\", "_")
        filename = Path(filename).name  # strip any remaining directory components
        if not filename:
            # '.' and '' leave no name, and would name output_dir itself
            logger.warning("Skipping manifest entry with no file name: %s", url)
            continue

        # Apply format filter
        if formats and Path(filename).suffix.lower() not in formats:
            continue

        # Apply exclude filter
        if any(kw in filename.lower() for kw in exclude_lower):
            continue

        output_path = (output_dir / filename).resolve()
        if not output_path.is_relative_to(output_dir.resolve()):
            logger.warning("Path traversal blocked: %s", raw_filename)
            continue

        if output_path.exists():
            logger.debug("Skipping (exists): %s", filename)
            downloaded += 1
            continue

        try:
            logger.info("Downloading: %s", filename)
            with urllib.request.urlopen(url, timeout=120) as resp:
                write_atomically(output_path, resp.read())
            downloaded += 1
        except (urllib.error.URLError, OSError) as e:
            logger.error("Download failed: %s: %s", url, e)

    logger.info("Downloaded %d files from manifest", downloaded)
    return downloaded


def _rmtree_safe(path: Path) -> None:
    """Remove a directory tree, ignoring errors."""
    import contextlib
    import shutil

    with contextlib.suppress(OSError):
        shutil.rmtree(path)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Download public domain classical recordings for training data."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw"),
        help="Output directory for downloaded files (default: data/raw/)",
    )
    parser.add_argument(
        "--max-tracks",
        type=int,
        default=50,
        help="Maximum number of tracks to download (default: 50)",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Specific IA item identifier to download from",
    )
    parser.add_argument(
        "--search",
        type=str,
        default=None,
        help="IA search query (e.g. 'collection:musopen')",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to JSON manifest with custom download URLs",
    )
    parser.add_argument(
        "--formats",
        type=str,
        default=None,
        help="Comma-separated extensions to download (e.g. '.flac' or '.flac,.wav')",
    )
    parser.add_argument(
        "--exclude",
        type=str,
        nargs="+",
        default=None,
        help="Keywords to exclude from filenames (case-insensitive, e.g. --exclude goldberg bach)",
    )

    args = parser.parse_args()

    formats = None
    if args.formats:
        formats = {ext.strip() for ext in args.formats.split(",")}

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    if args.manifest:
        acquire_from_manifest(
            args.manifest,
            args.output,
            formats=formats,
            exclude_keywords=args.exclude,
        )
    elif args.collection:
        download_item(
            args.collection,
            args.output,
            max_files=args.max_tracks,
            formats=formats,
            exclude_keywords=args.exclude,
        )
    elif args.search:
        search_and_download(
            args.search,
            args.output,
            max_tracks=args.max_tracks,
            formats=formats,
            exclude_keywords=args.exclude,
        )
    else:
        acquire_from_collections(
            args.output,
            max_tracks=args.max_tracks,
            formats=formats,
            exclude_keywords=args.exclude,
        )


if __name__ == "__main__":
    main()
