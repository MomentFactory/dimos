#!/usr/bin/env python3
# Copyright 2025-2026 Dimensional Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Jetson media player HTTP server.

Receives POST requests from dimos MediaPlayerSkillContainer and plays
media files using nvgstplayer-1.0 (video) or aplay (audio).  The server
only responds once playback has finished, so a dimos scenario step using
the default ``mode: await_result`` will block for the duration of the
media.  Use ``mode: fire_and_forget`` in the scenario YAML to trigger
playback without waiting.

Usage
-----
    python3 jetson_media_server.py [--port PORT] [--media-dir DIR]

    --port       TCP port to listen on (default: 8080)
    --media-dir  Directory that contains media files (default: current dir)

Endpoints
---------
    POST /play/video   body: {"file": "filename.mp4"}
    POST /play/audio   body: {"file": "filename.wav"}
    POST /stop         body: (empty)

Security
--------
File names are validated with os.path.basename() to prevent path
traversal attacks.  Files are resolved relative to --media-dir only.

Requirements
------------
Python 3.8+, no third-party packages.
nvgstplayer-1.0 must be installed for video playback (standard on Jetson).
aplay must be installed for audio playback (apt: alsa-utils).
"""

import argparse
import json
import logging
import os
import signal
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from typing import Optional

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global playback state
# ---------------------------------------------------------------------------

_proc_lock: threading.Lock = threading.Lock()
_current_proc: Optional[subprocess.Popen] = None  # type: ignore[type-arg]
_media_dir: str = "."


def _stop_current() -> bool:
    """Send SIGTERM to the running player process if one exists.

    Returns True if a process was running, False otherwise.
    """
    global _current_proc
    with _proc_lock:
        proc = _current_proc
        if proc is None or proc.poll() is not None:
            _current_proc = None
            return False
        try:
            proc.send_signal(signal.SIGTERM)
            log.info("Sent SIGTERM to PID %d", proc.pid)
        except ProcessLookupError:
            pass
        _current_proc = None
    return True


def _run_player(cmd: list, label: str) -> tuple:
    """Launch *cmd*, block until it exits, return (returncode, error_message).

    Stores the process in _current_proc so /stop can terminate it.
    """
    global _current_proc
    try:
        proc = subprocess.Popen(cmd)
        with _proc_lock:
            _current_proc = proc
        log.info("Started %s (PID %d): %s", label, proc.pid, " ".join(cmd))
        returncode = proc.wait()
        with _proc_lock:
            if _current_proc is proc:
                _current_proc = None
        if returncode == 0 or returncode == -signal.SIGTERM:
            # Normal exit or stopped via /stop — both are fine
            return (returncode, None)
        return (returncode, f"{label} exited with code {returncode}")
    except FileNotFoundError:
        return (-1, f"Command not found: {cmd[0]!r}. Is it installed?")
    except Exception as exc:
        return (-1, str(exc))


def _resolve_file(filename: str) -> Optional[str]:
    """Return the absolute path for *filename* inside _media_dir.

    Returns None if the name contains path traversal or the file does not
    exist.
    """
    safe_name = os.path.basename(filename)
    if not safe_name or safe_name != filename.replace("/", os.sep).split(os.sep)[-1]:
        # basename stripped something — reject traversal attempts
        pass
    resolved = os.path.realpath(os.path.join(_media_dir, safe_name))
    real_dir = os.path.realpath(_media_dir)
    if not resolved.startswith(real_dir + os.sep) and resolved != real_dir:
        log.warning("Path traversal attempt rejected: %r", filename)
        return None
    if not os.path.isfile(resolved):
        return None
    return resolved


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------


class MediaHandler(BaseHTTPRequestHandler):
    """Handle POST requests for /play/video, /play/audio, and /stop."""

    # Silence the default request log — we do our own
    def log_message(self, fmt: str, *args: object) -> None:  # type: ignore[override]
        pass

    def _read_json(self) -> Optional[dict]:  # type: ignore[type-arg]
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            log.warning("Bad JSON body: %s", exc)
            return None

    def _respond(self, code: int, message: str) -> None:
        body = (message + "\n").encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.rstrip("/")

        if path == "/play/video":
            self._handle_play_video()
        elif path == "/play/audio":
            self._handle_play_audio()
        elif path == "/stop":
            self._handle_stop()
        else:
            log.warning("Unknown path: %s", self.path)
            self._respond(404, f"Unknown endpoint: {self.path}")

    def _handle_play_video(self) -> None:
        body = self._read_json()
        if body is None:
            self._respond(400, "Invalid JSON body")
            return
        filename = body.get("file", "")
        if not filename:
            self._respond(400, "Missing 'file' field")
            return

        resolved = _resolve_file(filename)
        if resolved is None:
            log.warning("Video file not found or invalid: %r", filename)
            self._respond(404, f"File not found: {filename}")
            return

        # Kill any currently playing media before starting new one
        _stop_current()

        log.info("Playing video: %s", resolved)
        cmd = ["nvgstplayer-1.0", "-i", resolved]
        returncode, error = _run_player(cmd, "nvgstplayer-1.0")
        if error:
            log.error("Video playback error: %s", error)
            self._respond(500, error)
        else:
            log.info("Video playback complete: %s", filename)
            self._respond(200, f"Video playback complete: {filename}")

    def _handle_play_audio(self) -> None:
        body = self._read_json()
        if body is None:
            self._respond(400, "Invalid JSON body")
            return
        filename = body.get("file", "")
        if not filename:
            self._respond(400, "Missing 'file' field")
            return

        resolved = _resolve_file(filename)
        if resolved is None:
            log.warning("Audio file not found or invalid: %r", filename)
            self._respond(404, f"File not found: {filename}")
            return

        # Kill any currently playing media before starting new one
        _stop_current()

        log.info("Playing audio: %s", resolved)
        cmd = ["aplay", resolved]
        returncode, error = _run_player(cmd, "aplay")
        if error:
            log.error("Audio playback error: %s", error)
            self._respond(500, error)
        else:
            log.info("Audio playback complete: %s", filename)
            self._respond(200, f"Audio playback complete: {filename}")

    def _handle_stop(self) -> None:
        stopped = _stop_current()
        if stopped:
            log.info("Playback stopped by /stop request")
            self._respond(200, "Playback stopped")
        else:
            log.info("/stop called but nothing was playing")
            self._respond(200, "Nothing was playing")


# ---------------------------------------------------------------------------
# Threaded server (so /stop can reach the server while /play is blocking)
# ---------------------------------------------------------------------------


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    """HTTP server that handles each request in a new thread."""

    daemon_threads = True  # threads die with the main process


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Jetson media player HTTP server for dimos MediaPlayerSkillContainer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="TCP port to listen on",
    )
    parser.add_argument(
        "--media-dir",
        default=".",
        help="Directory containing media files",
    )
    args = parser.parse_args()

    global _media_dir
    _media_dir = os.path.realpath(args.media_dir)

    if not os.path.isdir(_media_dir):
        log.error("Media directory does not exist: %s", _media_dir)
        raise SystemExit(1)

    log.info("Media directory : %s", _media_dir)
    log.info("Listening on    : http://0.0.0.0:%d", args.port)
    log.info("Endpoints       : POST /play/video  POST /play/audio  POST /stop")

    server = ThreadingHTTPServer(("", args.port), MediaHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Shutting down")
        _stop_current()
        server.server_close()


if __name__ == "__main__":
    main()
