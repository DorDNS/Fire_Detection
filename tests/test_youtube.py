import json
import subprocess

import pytest

from src.models.detection import youtube as yt


@pytest.mark.parametrize("url,ok", [
    ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", True), ("https://youtu.be/dQw4w9WgXcQ", True),
    ("http://m.youtube.com/watch?v=abc", True), ("file:///etc/passwd", False),
    ("https://evil.com/?u=youtube.com", False), ("https://youtube.com.evil.com/x", False),
    ("", False), ("--exec=rm", False), (None, False)])
def test_is_youtube_url(url, ok):
    assert yt.is_youtube_url(url) is ok


class Fake:
    def __init__(self, tmp, meta):
        self.calls, self.tmp, self.meta = [], tmp, meta

    def __call__(self, cmd, capture_output, text, timeout):
        self.calls.append(cmd)
        if "--dump-single-json" in cmd:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(self.meta), "")
        out = cmd[cmd.index("-o") + 1].replace("%(ext)s", "mp4")
        open(out, "wb").write(b"video")
        return subprocess.CompletedProcess(cmd, 0, "", "")


def patch(monkeypatch, fake):
    monkeypatch.setattr(yt.subprocess, "run", fake)
    monkeypatch.setattr(yt, "ytdlp_command", lambda: ["yt-dlp"])


def test_download_builds_safe_commands(monkeypatch, tmp_path):
    fake = Fake(tmp_path, {"id": "dQw4w9WgXcQ", "title": "t", "duration": 60})
    patch(monkeypatch, fake)
    out = yt.download("https://youtu.be/dQw4w9WgXcQ", str(tmp_path))
    assert out["path"].endswith("yt_dQw4w9WgXcQ.mp4") and out["duration_s"] == 60
    for cmd in fake.calls:
        assert "--no-playlist" in cmd and cmd[-2] == "--" and cmd[-1] == "https://youtu.be/dQw4w9WgXcQ"
    assert "--max-filesize" in fake.calls[1]
    n = len(fake.calls)
    yt.download("https://youtu.be/dQw4w9WgXcQ", str(tmp_path))  # cached: metadata only, no second download
    assert len(fake.calls) == n + 1


def test_download_refusals(monkeypatch, tmp_path):
    patch(monkeypatch, Fake(tmp_path, {"id": "dQw4w9WgXcQ", "duration": 3 * 3600}))
    with pytest.raises(yt.YouTubeError, match="limit"):
        yt.download("https://youtu.be/dQw4w9WgXcQ", str(tmp_path))
    patch(monkeypatch, Fake(tmp_path, {"id": "dQw4w9WgXcQ", "duration": 30, "is_live": True}))
    with pytest.raises(yt.YouTubeError, match="Live"):
        yt.download("https://youtu.be/dQw4w9WgXcQ", str(tmp_path))
    patch(monkeypatch, Fake(tmp_path, {"id": "../../etc", "duration": 30}))
    with pytest.raises(yt.YouTubeError, match="identifier"):
        yt.download("https://youtu.be/dQw4w9WgXcQ", str(tmp_path))
    with pytest.raises(yt.YouTubeError, match="Only youtube"):
        yt.download("https://example.com/v", str(tmp_path))


def test_missing_tool_message(monkeypatch, tmp_path):
    monkeypatch.setattr(yt, "ytdlp_command", lambda: None)
    with pytest.raises(yt.YouTubeError, match="brew install yt-dlp"):
        yt.download("https://youtu.be/dQw4w9WgXcQ", str(tmp_path))
