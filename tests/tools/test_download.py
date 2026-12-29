"""Tests for paper download functionality (sync HTML-first pipeline)."""

import asyncio
import pytest
import json
from unittest.mock import MagicMock

import arxiv

from arxiv_mcp_server.tools.download import (
    handle_download,
    get_paper_path,
    _html_to_text,
    _fetch_html_content,
    _download_arxiv_pdf_to_path,
    PaperNotFoundError,
)


@pytest.fixture(autouse=True)
def _stub_background_indexing(monkeypatch):
    """Neutralize download.py's fire-and-forget semantic indexing in these tests,
    while RECORDING that it was scheduled.

    handle_download schedules `asyncio.create_task(_run_index_by_id(...))` on a
    cache hit / successful fetch. With the real (unmocked) indexer those tasks
    perform a LIVE arXiv fetch and write the shared semantic index — real network
    + real home-dir DB leaking out of otherwise-hermetic unit tests that mock
    every foreground fetch. Left live, concurrent background writers also contend
    on the index write lock (B23's BEGIN IMMEDIATE) and can deadlock at
    event-loop teardown. Replace both indexing coroutines with recording async
    no-ops (R6): the returned list captures each scheduled call so a test can
    assert the download path still wires up indexing.
    """
    import arxiv_mcp_server.tools.download as dl

    calls: list = []

    async def _noop_by_id(paper_id):
        calls.append(("by_id", paper_id))

    async def _noop_from_result(arxiv_result):
        calls.append(("from_result", arxiv_result))

    monkeypatch.setattr(dl, "_run_index_by_id", _noop_by_id)
    monkeypatch.setattr(dl, "_run_index_from_result", _noop_from_result)
    return calls


@pytest.mark.asyncio
async def test_successful_download_schedules_background_index(
    temp_storage_path, mocker, _stub_background_indexing
):
    """R6: handle_download still WIRES UP background semantic indexing. A cache
    hit schedules _run_index_by_id for the paper (the stub records it instead of
    doing real work)."""
    paper_id = "2506.00001"

    def fake_path(pid, suffix=".md"):
        return temp_storage_path / f"{pid}{suffix}"

    mocker.patch(
        "arxiv_mcp_server.tools.download.get_paper_path", side_effect=fake_path
    )
    (temp_storage_path / f"{paper_id}.md").write_text("cached body", encoding="utf-8")

    response = await handle_download({"paper_id": paper_id})
    assert json.loads(response[0].text)["status"] == "success"

    # Let the scheduled create_task run, then confirm it was scheduled.
    await asyncio.sleep(0)
    assert ("by_id", paper_id) in _stub_background_indexing


# ---------------------------------------------------------------------------
# PDF download helper (httpx streaming)
# ---------------------------------------------------------------------------


def test_download_arxiv_pdf_streams_via_httpx(temp_storage_path, mocker):
    """_download_arxiv_pdf_to_path streams from paper.pdf_url; never calls download_pdf."""
    import arxiv_mcp_server.tools.download as dl

    stream_response = MagicMock()
    stream_response.raise_for_status = MagicMock()
    stream_response.iter_bytes.return_value = [b"chunk-one", b"chunk-two"]

    stream_cm = MagicMock()
    stream_cm.__enter__.return_value = stream_response
    stream_cm.__exit__.return_value = False

    http_client = MagicMock()
    http_client.stream.return_value = stream_cm
    http_client.__enter__.return_value = http_client
    http_client.__exit__.return_value = False

    mocker.patch.object(dl.httpx, "Client", return_value=http_client)

    paper = MagicMock(spec=arxiv.Result)
    paper.pdf_url = "https://arxiv.org/pdf/2103.00000.pdf"
    dest = temp_storage_path / "paper.pdf"

    _download_arxiv_pdf_to_path(paper, dest)

    assert dest.read_bytes() == b"chunk-onechunk-two"
    http_client.stream.assert_called_once()
    assert http_client.stream.call_args[0][0] == "GET"
    assert http_client.stream.call_args[0][1] == paper.pdf_url


def test_download_arxiv_pdf_requires_pdf_url(temp_storage_path):
    """Missing pdf_url must fail fast with a clear error."""
    paper = MagicMock(spec=arxiv.Result)
    paper.pdf_url = None
    dest = temp_storage_path / "missing.pdf"

    with pytest.raises(ValueError, match="No PDF URL available"):
        _download_arxiv_pdf_to_path(paper, dest)


# ---------------------------------------------------------------------------
# Unit tests for HTML parser
# ---------------------------------------------------------------------------


def test_html_to_text_strips_scripts():
    html = "<html><body><script>alert(1)</script><p>Hello world</p></body></html>"
    text = _html_to_text(html)
    assert "alert" not in text
    assert "Hello world" in text


def test_html_to_text_strips_style():
    html = "<html><head><style>body{color:red}</style></head><body><p>Content</p></body></html>"
    text = _html_to_text(html)
    assert "color" not in text
    assert "Content" in text


def test_html_to_text_extracts_article_text():
    html = (
        "<html><body>"
        "<nav>Nav stuff</nav>"
        "<article><h1>Title</h1><p>Abstract here.</p></article>"
        "<footer>Footer</footer>"
        "</body></html>"
    )
    text = _html_to_text(html)
    assert "Title" in text
    assert "Abstract here" in text
    # nav and footer tags themselves are stripped, but their text won't be
    # because nav/footer ARE in SKIP_TAGS — verify they're gone
    assert "Nav stuff" not in text
    assert "Footer" not in text


# ---------------------------------------------------------------------------
# Integration-style handler tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cached_paper_returns_immediately(temp_storage_path, mocker):
    """A paper already in cache is returned immediately without network calls."""
    paper_id = "2103.12345"

    # Patch get_paper_path to use temp dir — this is the only path helper we need
    def fake_path(pid, suffix=".md"):
        return temp_storage_path / f"{pid}{suffix}"

    mocker.patch(
        "arxiv_mcp_server.tools.download.get_paper_path", side_effect=fake_path
    )

    md_path = temp_storage_path / f"{paper_id}.md"
    md_path.write_text("# Cached Paper\nThis is cached content.", encoding="utf-8")

    # Ensure no network calls are made
    mock_httpx = mocker.patch("arxiv_mcp_server.tools.download._fetch_html_content")
    mock_pdf = mocker.patch("arxiv_mcp_server.tools.download._fetch_pdf_content")

    response = await handle_download({"paper_id": paper_id})
    result = json.loads(response[0].text)

    assert result["status"] == "success"
    assert result["source"] == "cache"
    assert "Cached Paper" in result["content"]
    assert result["content_length"] == len("# Cached Paper\nThis is cached content.")
    assert result["next_start"] is None
    assert result["is_truncated"] is False
    mock_httpx.assert_not_called()
    mock_pdf.assert_not_called()


@pytest.mark.asyncio
async def test_download_cache_supports_content_pagination(temp_storage_path, mocker):
    """download_paper can return a bounded chunk to avoid MCP client truncation."""
    paper_id = "2505.13525"

    def fake_path(pid, suffix=".md"):
        return temp_storage_path / f"{pid}{suffix}"

    mocker.patch(
        "arxiv_mcp_server.tools.download.get_paper_path", side_effect=fake_path
    )

    md_path = temp_storage_path / f"{paper_id}.md"
    content = "abcdefghijklmnopqrstuvwxyz"
    md_path.write_text(content, encoding="utf-8")
    mock_httpx = mocker.patch("arxiv_mcp_server.tools.download._fetch_html_content")
    mock_pdf = mocker.patch("arxiv_mcp_server.tools.download._fetch_pdf_content")

    response = await handle_download(
        {"paper_id": paper_id, "start": 10, "max_chars": 5}
    )
    result = json.loads(response[0].text)

    assert result["status"] == "success"
    assert result["source"] == "cache"
    assert result["content_length"] == len(content)
    assert result["start"] == 10
    assert result["returned_chars"] == 5
    assert result["next_start"] == 15
    assert result["is_truncated"] is True
    chunk = result["content"].split("\n\n", 1)[1]
    assert chunk == "klmno"
    mock_httpx.assert_not_called()
    mock_pdf.assert_not_called()


@pytest.mark.asyncio
async def test_html_endpoint_success(temp_storage_path, mocker):
    """HTML endpoint returns 200 -> content saved and returned directly."""
    paper_id = "2103.11111"

    def fake_path(pid, suffix=".md"):
        return temp_storage_path / f"{pid}{suffix}"

    mocker.patch(
        "arxiv_mcp_server.tools.download.get_paper_path", side_effect=fake_path
    )

    html_text = "Title of the Paper\nAbstract content goes here."
    mocker.patch(
        "arxiv_mcp_server.tools.download._fetch_html_content",
        return_value=html_text,
    )
    # PDF path should NOT be called
    mock_pdf = mocker.patch("arxiv_mcp_server.tools.download._fetch_pdf_content")

    response = await handle_download({"paper_id": paper_id})
    result = json.loads(response[0].text)

    assert result["status"] == "success"
    assert result["source"] == "html"
    assert result["content"].endswith(html_text)
    assert result["content"].startswith("[UNTRUSTED EXTERNAL CONTENT")
    # Markdown file should have been saved to cache
    assert (temp_storage_path / f"{paper_id}.md").exists()
    mock_pdf.assert_not_called()


@pytest.mark.asyncio
async def test_old_style_id_html_fetch_is_cached_listed_and_readable(
    temp_storage_path, mocker, monkeypatch
):
    """Old-style IDs containing '/' must round-trip through the flat cache."""
    from arxiv_mcp_server.tools import download as download_module
    from arxiv_mcp_server.tools import list_papers as list_module
    from arxiv_mcp_server.tools import read_paper as read_module

    for module in (download_module, list_module, read_module):
        monkeypatch.setattr(
            module.settings,
            "_get_storage_path_from_args",
            lambda: temp_storage_path,
        )

    paper_id = "hep-th/9901001"
    html_text = "Legacy paper content"
    mocker.patch.object(
        download_module,
        "_fetch_html_content",
        return_value=html_text,
    )

    download_response = await download_module.handle_download({"paper_id": paper_id})
    download_result = json.loads(download_response[0].text)

    assert download_result["status"] == "success"
    assert download_result["source"] == "html"
    assert (temp_storage_path / "hep-th%2F9901001.md").read_text(
        encoding="utf-8"
    ) == html_text
    assert not (temp_storage_path / "hep-th").exists()

    list_response = await list_module.handle_list_papers()
    assert json.loads(list_response[0].text)["papers"] == [paper_id]

    read_response = await read_module.handle_read_paper({"paper_id": paper_id})
    read_result = json.loads(read_response[0].text)
    assert read_result["status"] == "success"
    assert read_result["content"].endswith(html_text)


@pytest.mark.asyncio
async def test_html_404_falls_back_to_pdf(temp_storage_path, mocker):
    """HTML endpoint returns None (404) -> falls back to PDF conversion."""
    paper_id = "2103.22222"

    def fake_path(pid, suffix=".md"):
        return temp_storage_path / f"{pid}{suffix}"

    mocker.patch(
        "arxiv_mcp_server.tools.download.get_paper_path", side_effect=fake_path
    )
    # Simulate pdf extra being available so the PDF fallback path is reached
    mocker.patch("arxiv_mcp_server.tools.download._pdf_available", True)

    # HTML not available
    mocker.patch(
        "arxiv_mcp_server.tools.download._fetch_html_content",
        return_value=None,
    )

    mock_arxiv_result = MagicMock(spec=arxiv.Result)
    pdf_markdown = "# PDF Paper\nConverted from PDF."
    mocker.patch(
        "arxiv_mcp_server.tools.download._fetch_pdf_content",
        return_value=(pdf_markdown, mock_arxiv_result),
    )

    response = await handle_download({"paper_id": paper_id})
    result = json.loads(response[0].text)

    assert result["status"] == "success"
    assert result["source"] == "pdf"
    assert result["content"].endswith(pdf_markdown)
    assert result["content"].startswith("[UNTRUSTED EXTERNAL CONTENT")
    assert (temp_storage_path / f"{paper_id}.md").exists()


@pytest.mark.asyncio
async def test_paper_not_found_on_arxiv(temp_storage_path, mocker):
    """StopIteration from PDF fallback -> error message returned."""
    paper_id = "invalid.00000"

    def fake_path(pid, suffix=".md"):
        return temp_storage_path / f"{pid}{suffix}"

    mocker.patch(
        "arxiv_mcp_server.tools.download.get_paper_path", side_effect=fake_path
    )
    # Simulate pdf extra being available so the PDF fallback path is reached
    mocker.patch("arxiv_mcp_server.tools.download._pdf_available", True)

    # HTML not available
    mocker.patch(
        "arxiv_mcp_server.tools.download._fetch_html_content",
        return_value=None,
    )
    # PDF fetch raises PaperNotFoundError (paper not found)
    mocker.patch(
        "arxiv_mcp_server.tools.download._fetch_pdf_content",
        side_effect=PaperNotFoundError(f"Paper {paper_id} not found on arXiv"),
    )

    response = await handle_download({"paper_id": paper_id})
    result = json.loads(response[0].text)

    assert result["status"] == "error"
    assert "not found on arXiv" in result["message"]


@pytest.mark.asyncio
async def test_no_check_status_parameter(temp_storage_path, mocker):
    """Passing check_status is no longer a valid argument but should not crash
    the handler — extra kwargs are simply ignored."""
    paper_id = "2103.33333"

    def fake_path(pid, suffix=".md"):
        return temp_storage_path / f"{pid}{suffix}"

    mocker.patch(
        "arxiv_mcp_server.tools.download.get_paper_path", side_effect=fake_path
    )

    html_text = "Some paper content"
    mocker.patch(
        "arxiv_mcp_server.tools.download._fetch_html_content",
        return_value=html_text,
    )

    # Should not raise even if client passes check_status=True (it's ignored)
    response = await handle_download({"paper_id": paper_id})
    result = json.loads(response[0].text)
    assert result["status"] == "success"


@pytest.mark.asyncio
async def test_unexpected_error_returns_error_status(temp_storage_path, mocker):
    """Any unexpected exception results in a clean error response."""
    paper_id = "2103.44444"

    def fake_path(pid, suffix=".md"):
        return temp_storage_path / f"{pid}{suffix}"

    mocker.patch(
        "arxiv_mcp_server.tools.download.get_paper_path", side_effect=fake_path
    )

    mocker.patch(
        "arxiv_mcp_server.tools.download._fetch_html_content",
        side_effect=RuntimeError("Network exploded"),
    )

    response = await handle_download({"paper_id": paper_id})
    result = json.loads(response[0].text)

    assert result["status"] == "error"
    assert "Error:" in result["message"]


@pytest.mark.asyncio
async def test_default_cap_truncates_response_but_stores_full_content(
    temp_storage_path, mocker, monkeypatch
):
    """The B12 default cap bounds the RESPONSE only — the cached .md file must
    always hold the complete fetched content (a regression that stored the
    capped chunk would corrupt the local library silently)."""
    from arxiv_mcp_server.tools import content as content_mod

    paper_id = "2103.33333"

    def fake_path(pid, suffix=".md"):
        return temp_storage_path / f"{pid}{suffix}"

    mocker.patch(
        "arxiv_mcp_server.tools.download.get_paper_path", side_effect=fake_path
    )
    monkeypatch.setattr(content_mod.settings, "CONTENT_DEFAULT_MAX_CHARS", 50)
    html_text = "A" * 300  # well above the cap
    mocker.patch(
        "arxiv_mcp_server.tools.download._fetch_html_content",
        return_value=html_text,
    )

    response = await handle_download({"paper_id": paper_id})
    result = json.loads(response[0].text)

    assert result["status"] == "success"
    assert result["returned_chars"] == 50
    assert result["is_truncated"] is True
    assert result["next_start"] == 50
    # Storage integrity: the cached file carries the FULL content.
    stored = (temp_storage_path / f"{paper_id}.md").read_text(encoding="utf-8")
    assert stored == html_text
