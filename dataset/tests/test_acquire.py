"""Tests for dataset.acquire: Internet Archive and manifest downloads."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from dataset.acquire import acquire_from_manifest, download_item, search_and_download


def _make_manifest(tmp_path: Path, entries: list) -> Path:
    """Write a JSON manifest to tmp_path and return its path."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(entries))
    return manifest


def _fake_urlopen(content: bytes = b"audio data") -> MagicMock:
    """Return a mock for urllib.request.urlopen that yields fake response bytes."""
    resp = MagicMock()
    resp.read.return_value = content
    resp.__enter__ = lambda s: s
    resp.__exit__ = MagicMock(return_value=False)
    return MagicMock(return_value=resp)


def _failing_fsync(fd: int) -> None:
    raise OSError("disk full")


class _FakeItem:
    """Stands in for an internetarchive Item, by default holding one FLAC file."""

    def __init__(
        self, download_error: BaseException | None = None, names: tuple[str, ...] = ("song.flac",)
    ) -> None:
        self.files = [{"name": name} for name in names]
        self.metadata: dict[str, str] = {}
        self._download_error = download_error
        self.requested: list[str] = []

    def download(self, files: list[str], destdir: str, **kwargs: object) -> None:
        """Write each named file where the library puts it: destdir/identifier/name.

        Like internetarchive 5.11.1, it joins the name without normalising it.
        """
        self.requested.extend(files)
        if self._download_error is not None:
            raise self._download_error
        for name in files:
            target = Path(destdir) / "item" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"audio data")


class TestDownloadItem:
    """Tests for download_item."""

    def test_a_failed_fsync_leaves_no_file_under_its_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A downloaded file is moved to its name only after its data reached the disk."""
        output_dir = tmp_path / "output"
        monkeypatch.setattr("dataset.acquire.ia.get_item", lambda identifier: _FakeItem())
        monkeypatch.setattr(os, "fsync", _failing_fsync)

        with caplog.at_level(logging.ERROR):
            count = download_item("item", output_dir)

        assert count == 0
        assert list(output_dir.iterdir()) == []
        assert any("Download failed" in r.getMessage() for r in caplog.records)

    def test_a_network_error_fetching_the_item_is_logged_and_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The library raised HTTPError for a 500 from the metadata API."""

        def server_error(identifier: str) -> None:
            raise requests.exceptions.HTTPError("500 Server Error")

        monkeypatch.setattr("dataset.acquire.ia.get_item", server_error)

        with caplog.at_level(logging.ERROR):
            count = download_item("item", tmp_path / "output")

        assert count == 0
        assert any("Failed to fetch item" in r.getMessage() for r in caplog.records)

    def test_an_error_other_than_a_network_error_fetching_the_item_is_not_hidden(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """MemoryError stands in for an error unrelated to the network; here it is faked."""

        def out_of_memory(identifier: str) -> None:
            raise MemoryError

        monkeypatch.setattr("dataset.acquire.ia.get_item", out_of_memory)

        with pytest.raises(MemoryError):
            download_item("item", tmp_path / "output")

    def test_a_network_error_during_a_download_is_logged_and_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The library raised ChunkedEncodingError for a download cut short."""
        output_dir = tmp_path / "output"
        cut_short = requests.exceptions.ChunkedEncodingError("Connection broken")
        monkeypatch.setattr("dataset.acquire.ia.get_item", lambda identifier: _FakeItem(cut_short))

        with caplog.at_level(logging.ERROR):
            count = download_item("item", output_dir)

        assert count == 0
        assert list(output_dir.iterdir()) == []
        assert any("Download failed" in r.getMessage() for r in caplog.records)

    def test_an_error_other_than_a_network_error_during_a_download_is_not_hidden(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """MemoryError stands in for an error unrelated to the network; here it is faked."""
        item = _FakeItem(MemoryError())
        monkeypatch.setattr("dataset.acquire.ia.get_item", lambda identifier: item)

        with pytest.raises(MemoryError):
            download_item("item", tmp_path / "output")

    @pytest.mark.parametrize(
        "name", ["../../../escaped.flac", "{tmp}/absolute.flac", "disc1/../../../escaped.flac"]
    )
    def test_a_listed_name_that_leaves_the_download_folder_is_not_downloaded(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        name: str,
    ) -> None:
        """The library joins a listed name to its folder as is, so such a name is never passed on."""
        output_dir = tmp_path / "output"
        # An absolute name points inside this test's folder, so a failing run writes nowhere else
        item = _FakeItem(names=(name.format(tmp=tmp_path),))
        monkeypatch.setattr("dataset.acquire.ia.get_item", lambda identifier: item)

        with caplog.at_level(logging.WARNING):
            count = download_item("item", output_dir)

        assert count == 0
        assert item.requested == []
        assert list(output_dir.iterdir()) == []
        assert any("unsafe name" in r.getMessage() for r in caplog.records)

    def test_a_nested_listed_name_is_still_downloaded_under_a_flat_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A name inside a folder of the item stays allowed; it is flattened as before."""
        output_dir = tmp_path / "output"
        item = _FakeItem(names=("disc1/track.flac",))
        monkeypatch.setattr("dataset.acquire.ia.get_item", lambda identifier: item)

        count = download_item("item", output_dir)

        assert count == 1
        assert item.requested == ["disc1/track.flac"]
        assert [p.name for p in output_dir.iterdir()] == ["item__disc1_track.flac"]

    @pytest.mark.parametrize("identifier", ["../item", "a/b", "..", ""])
    def test_an_identifier_that_is_not_one_name_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, identifier: str
    ) -> None:
        """The identifier becomes a folder under the download folder, so it must be one name."""
        output_dir = tmp_path / "output"
        fetched: list[str] = []
        monkeypatch.setattr(
            "dataset.acquire.ia.get_item", lambda ident: fetched.append(ident) or _FakeItem()
        )

        count = download_item(identifier, output_dir)

        assert count == 0
        assert fetched == []


class TestSearchAndDownload:
    """Tests for search_and_download."""

    def test_an_error_other_than_a_network_error_starting_the_search_is_not_hidden(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """MemoryError stands in for an error unrelated to the network; here it is faked."""

        def out_of_memory(query: str) -> None:
            raise MemoryError

        monkeypatch.setattr("dataset.acquire.ia.search_items", out_of_memory)

        with pytest.raises(MemoryError):
            search_and_download("q", tmp_path / "output")


class TestAcquireFromManifest:
    """Tests for acquire_from_manifest security and behavior."""

    def test_downloads_valid_entry(self, tmp_path: Path) -> None:
        """Valid manifest entry is downloaded to the output directory."""
        manifest = _make_manifest(
            tmp_path, [{"url": "https://example.com/song.wav", "filename": "song.wav"}]
        )
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        with patch("urllib.request.urlopen", _fake_urlopen()):
            count = acquire_from_manifest(manifest, output_dir)

        assert count == 1
        assert (output_dir / "song.wav").exists()

    def test_a_filename_that_is_not_text_is_skipped_and_the_rest_still_downloads(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A number as the filename used to stop the whole run with AttributeError."""
        manifest = _make_manifest(
            tmp_path,
            [
                {"url": "https://example.com/a.wav", "filename": 123},
                {"url": "https://example.com/b.wav", "filename": "b.wav"},
            ],
        )
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        with patch("urllib.request.urlopen", _fake_urlopen()), caplog.at_level(logging.WARNING):
            count = acquire_from_manifest(manifest, output_dir)

        assert count == 1
        assert [p.name for p in output_dir.iterdir()] == ["b.wav"]
        assert any("filename" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("filename", [".", ""])
    def test_a_filename_with_no_name_left_is_skipped_not_counted(
        self, tmp_path: Path, filename: str
    ) -> None:
        """'.' or '' named the output folder itself, which exists, so it was counted as done."""
        manifest = _make_manifest(
            tmp_path, [{"url": "https://example.com/a.wav", "filename": filename}]
        )
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        urlopen = _fake_urlopen()

        with patch("urllib.request.urlopen", urlopen):
            count = acquire_from_manifest(manifest, output_dir)

        assert count == 0
        urlopen.assert_not_called()

    def test_path_traversal_filename_cannot_escape_output_dir(self, tmp_path: Path) -> None:
        """Manifest filename with path traversal components cannot write outside output_dir.

        '../../evil.wav' is sanitized (slashes replaced, then .name stripped)
        before being joined to output_dir, so no file reaches the parent directory.
        """
        manifest = _make_manifest(
            tmp_path,
            [{"url": "https://example.com/evil.wav", "filename": "../../evil.wav"}],
        )
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        with patch("urllib.request.urlopen", _fake_urlopen()):
            acquire_from_manifest(manifest, output_dir)

        # The attack target must not be created
        assert not (tmp_path / "evil.wav").exists(), (
            "Path traversal must not write files outside output_dir"
        )

    def test_non_http_url_is_skipped(self, tmp_path: Path) -> None:
        """file:// and ftp:// URLs are rejected; urlopen is never called."""
        manifest = _make_manifest(
            tmp_path,
            [
                {"url": "file:///etc/passwd", "filename": "passwd.wav"},
                {"url": "ftp://evil.com/song.wav", "filename": "song.wav"},
            ],
        )
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        with patch("urllib.request.urlopen") as mock_open:
            count = acquire_from_manifest(manifest, output_dir)

        assert count == 0
        mock_open.assert_not_called()

    def test_missing_url_entry_is_skipped(self, tmp_path: Path) -> None:
        """Entries without a 'url' key and non-dict entries are silently skipped."""
        manifest = _make_manifest(
            tmp_path,
            [
                {"filename": "no_url.wav"},  # missing url
                "not a dict",
                42,
            ],
        )
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        count = acquire_from_manifest(manifest, output_dir)
        assert count == 0

    def test_corrupt_json_returns_zero(self, tmp_path: Path) -> None:
        """Corrupt or non-JSON manifest returns 0 without raising."""
        manifest = tmp_path / "bad.json"
        manifest.write_text("{not valid json")
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        count = acquire_from_manifest(manifest, output_dir)
        assert count == 0

    def test_exclude_keyword_filters_files(self, tmp_path: Path) -> None:
        """Files matching exclude keywords are not downloaded."""
        manifest = _make_manifest(
            tmp_path,
            [
                {"url": "https://example.com/bach.wav", "filename": "bach.wav"},
                {"url": "https://example.com/mozart.wav", "filename": "mozart.wav"},
            ],
        )
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        with patch("urllib.request.urlopen", _fake_urlopen()):
            count = acquire_from_manifest(manifest, output_dir, exclude_keywords=["bach"])

        assert count == 1
        assert not (output_dir / "bach.wav").exists()
        assert (output_dir / "mozart.wav").exists()

    def test_format_filter_skips_non_matching_extension(self, tmp_path: Path) -> None:
        """Only files with matching extensions are downloaded when formats is set."""
        manifest = _make_manifest(
            tmp_path,
            [
                {"url": "https://example.com/song.mp3", "filename": "song.mp3"},
                {"url": "https://example.com/song.wav", "filename": "song.wav"},
            ],
        )
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        with patch("urllib.request.urlopen", _fake_urlopen()):
            count = acquire_from_manifest(manifest, output_dir, formats={".wav"})

        assert count == 1
        assert (output_dir / "song.wav").exists()
        assert not (output_dir / "song.mp3").exists()

    def test_existing_file_is_not_re_downloaded(self, tmp_path: Path) -> None:
        """Files already present in the output directory are skipped (idempotent)."""
        manifest = _make_manifest(
            tmp_path, [{"url": "https://example.com/song.wav", "filename": "song.wav"}]
        )
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        existing = output_dir / "song.wav"
        existing.write_bytes(b"original content")

        with patch("urllib.request.urlopen") as mock_open:
            count = acquire_from_manifest(manifest, output_dir)

        mock_open.assert_not_called()
        assert count == 1
        assert existing.read_bytes() == b"original content"

    def test_a_failed_fsync_leaves_no_file_and_no_temporary_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A downloaded file takes its name only after its data reached the disk."""
        manifest = _make_manifest(
            tmp_path, [{"url": "https://example.com/song.wav", "filename": "song.wav"}]
        )
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        monkeypatch.setattr(os, "fsync", _failing_fsync)

        with patch("urllib.request.urlopen", _fake_urlopen()), caplog.at_level(logging.ERROR):
            count = acquire_from_manifest(manifest, output_dir)

        assert count == 0
        assert list(output_dir.iterdir()) == []
        assert any("Download failed" in r.getMessage() for r in caplog.records)
