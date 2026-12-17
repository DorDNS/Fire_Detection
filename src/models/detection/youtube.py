"""Download a YouTube video to a temporary file so it can be analysed (see video.py).

yt-dlp is called as an external program, not imported: its recent versions need Python >= 3.10, while this project
may run on 3.9. Install it with `brew install yt-dlp` (or `pip install -U yt-dlp` on a recent Python).

Safety rules: only youtube.com and youtu.be links, never a playlist, a live stream or a very long video, bounded
file size, no shell, and the URL is passed after `--` so it can never be read as an option. Downloading may be
restricted by YouTube's terms of service or by the video's copyright: only analyse videos you are allowed to use.
Nothing is stored in Git.
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import sys
from typing import List, Optional
from urllib.parse import urlparse

ALLOWED_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}
ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")
MAX_DURATION_S = 15 * 60
MAX_FILESIZE = "200M"


class YouTubeError(RuntimeError):
    pass


def is_youtube_url(url: str) -> bool:
    try:
        u = urlparse((url or "").strip())
    except ValueError:
        return False
    return u.scheme in ("http", "https") and (u.hostname or "").lower() in ALLOWED_HOSTS


def ytdlp_command() -> Optional[List[str]]:
    """The command prefix to run yt-dlp, or None if it is not installed."""
    exe = shutil.which("yt-dlp")
    if exe:
        return [exe]
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        return None
    return [sys.executable, "-m", "yt_dlp"]


def _run(cmd: List[str], timeout: int) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise YouTubeError("yt-dlp took too long (network problem or very large video).") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        raise YouTubeError("yt-dlp failed: " + " | ".join(tail)[:400] +
                           " (the video may be private, restricted or removed, or yt-dlp may be outdated: update it)")
    return proc.stdout


def download(url: str, out_dir: str, max_duration_s: int = MAX_DURATION_S, max_height: int = 720) -> dict:
    """Download one video, with checks before and after. Returns {id, title, duration_s, path}."""
    url = (url or "").strip()
    if not is_youtube_url(url):
        raise YouTubeError("Only youtube.com and youtu.be links are accepted.")
    base = ytdlp_command()
    if base is None:
        raise YouTubeError("yt-dlp is not installed. Install it with `brew install yt-dlp` "
                           "(or `pip install -U yt-dlp` on Python 3.10 or newer), then restart the app.")

    meta = json.loads(_run(base + ["--no-playlist", "--no-warnings", "--dump-single-json", "--", url], 90))
    vid = str(meta.get("id", ""))
    if not ID_RE.match(vid):
        raise YouTubeError("Unexpected video identifier returned by yt-dlp.")
    if meta.get("is_live") or meta.get("live_status") in ("is_live", "is_upcoming"):
        raise YouTubeError("Live streams are not supported: download a finished video.")
    duration = float(meta.get("duration") or 0)
    if duration <= 0:
        raise YouTubeError("The video does not report a duration.")
    if duration > max_duration_s:
        raise YouTubeError(f"This video lasts {duration / 60:.0f} min, the limit is {max_duration_s // 60} min.")

    os.makedirs(out_dir, exist_ok=True)
    existing = [p for p in glob.glob(os.path.join(out_dir, f"yt_{vid}.*")) if not p.endswith((".part", ".ytdl"))]
    if not existing:
        if shutil.which("ffmpeg"):  # best quality up to max_height, merged by ffmpeg
            fmt = (f"bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/b[height<={max_height}][ext=mp4]/"
                   f"b[height<={max_height}]")
        else:  # single file formats only, no merging possible
            fmt = f"best[ext=mp4][height<={max_height}]/best[height<={max_height}]/best"
        _run(base + ["--no-playlist", "--no-warnings", "-f", fmt, "--max-filesize", MAX_FILESIZE,
                     "-o", os.path.join(out_dir, f"yt_{vid}.%(ext)s"), "--", url], 900)
        existing = [p for p in glob.glob(os.path.join(out_dir, f"yt_{vid}.*")) if not p.endswith((".part", ".ytdl"))]
    if not existing:
        raise YouTubeError("Download finished but no file was produced (file larger than the limit, or no "
                           "compatible format).")
    return {"id": vid, "title": str(meta.get("title", ""))[:200], "duration_s": duration, "path": existing[0]}
