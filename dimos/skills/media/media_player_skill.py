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

"""Skill container for triggering a remote HTTP media player.

The remote server (e.g. running on a Jetson) must expose:

    POST /play/video   body: {"file": "<filename>"}
    POST /play/audio   body: {"file": "<filename>"}
    POST /stop

The server should only respond once the action is complete (playback finished
or stopped), so that the default ``mode: await_result`` in a scenario step
blocks until the media is done.  Use ``mode: fire_and_forget`` in the scenario
YAML when you want to trigger playback and move on immediately.
"""

import requests

from dimos.agents.annotation import skill
from dimos.core.core import rpc
from dimos.core.module import Module
from dimos.utils.logging_config import setup_logger

logger = setup_logger()


class MediaPlayerSkillContainer(Module):
    """Skill container that controls a remote HTTP media player."""

    @rpc
    def start(self) -> None:
        super().start()

    @rpc
    def stop(self) -> None:
        super().stop()

    @skill
    def play_video(self, url: str, file: str, timeout: float = 300.0) -> str:
        """Play a video file on a remote media player.

        Sends an HTTP POST request to the media player server and waits for the
        response.  By default the server should reply only once playback has
        finished, so the scenario step will block for the duration of the video.
        Use ``mode: fire_and_forget`` in the scenario YAML to trigger playback
        without waiting.

        Args:
            url: Base URL of the media player server, e.g. http://192.168.1.50:8080
            file: Filename or path of the video to play, e.g. intro.mp4
            timeout: HTTP request timeout in seconds. Must be longer than the
                video duration when the server blocks until playback finishes.
                Defaults to 300 seconds (5 minutes).
        """
        endpoint = f"{url.rstrip('/')}/play/video"
        try:
            response = requests.post(endpoint, json={"file": file}, timeout=timeout)
            response.raise_for_status()
            return f"Video playback complete: {file}"
        except requests.exceptions.Timeout:
            return f"Timeout waiting for video playback: {file} (timeout={timeout}s)"
        except requests.exceptions.HTTPError as e:
            return f"HTTP error playing video {file}: {e.response.status_code} {e.response.reason}"
        except requests.exceptions.RequestException as e:
            return f"Error playing video {file}: {e}"

    @skill
    def play_audio(self, url: str, file: str, timeout: float = 300.0) -> str:
        """Play an audio file on a remote media player.

        Sends an HTTP POST request to the media player server and waits for the
        response.  By default the server should reply only once playback has
        finished, so the scenario step will block for the duration of the audio.
        Use ``mode: fire_and_forget`` in the scenario YAML to trigger playback
        without waiting.

        Args:
            url: Base URL of the media player server, e.g. http://192.168.1.50:8080
            file: Filename or path of the audio to play, e.g. greeting.wav
            timeout: HTTP request timeout in seconds. Must be longer than the
                audio duration when the server blocks until playback finishes.
                Defaults to 300 seconds (5 minutes).
        """
        endpoint = f"{url.rstrip('/')}/play/audio"
        try:
            response = requests.post(endpoint, json={"file": file}, timeout=timeout)
            response.raise_for_status()
            return f"Audio playback complete: {file}"
        except requests.exceptions.Timeout:
            return f"Timeout waiting for audio playback: {file} (timeout={timeout}s)"
        except requests.exceptions.HTTPError as e:
            return f"HTTP error playing audio {file}: {e.response.status_code} {e.response.reason}"
        except requests.exceptions.RequestException as e:
            return f"Error playing audio {file}: {e}"

    @skill
    def stop_media(self, url: str, timeout: float = 10.0) -> str:
        """Stop any currently playing media on a remote media player.

        Sends an HTTP POST request to the media player server to stop playback
        immediately.

        Args:
            url: Base URL of the media player server, e.g. http://192.168.1.50:8080
            timeout: HTTP request timeout in seconds. Defaults to 10 seconds.
        """
        endpoint = f"{url.rstrip('/')}/stop"
        try:
            response = requests.post(endpoint, timeout=timeout)
            response.raise_for_status()
            return "Media playback stopped"
        except requests.exceptions.Timeout:
            return f"Timeout waiting for stop response (timeout={timeout}s)"
        except requests.exceptions.HTTPError as e:
            return f"HTTP error stopping media: {e.response.status_code} {e.response.reason}"
        except requests.exceptions.RequestException as e:
            return f"Error stopping media: {e}"
