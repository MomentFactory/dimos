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

import base64
import hashlib
import io
import json
import struct
import threading
import time

import numpy as np
from kittentts import KittenTTS
from unitree_webrtc_connect.constants import RTC_TOPIC

from dimos.agents.annotation import skill
from dimos.core.core import rpc
from dimos.core.module import Module
from dimos.robot.unitree.go2.connection_spec import GO2ConnectionSpec
from dimos.utils.logging_config import setup_logger

logger = setup_logger()

# Audio API constants
_AUDIO_API = {
    "GET_AUDIO_LIST": 1001,
    "SELECT_START_PLAY": 1002,
    "PAUSE": 1003,
    "SET_PLAY_MODE": 1007,
    "UPLOAD_AUDIO_FILE": 2001,
    "ENTER_MEGAPHONE": 4001,
    "EXIT_MEGAPHONE": 4002,
    "UPLOAD_MEGAPHONE": 4003,
}

_PLAY_MODES = {"NO_CYCLE": "no_cycle", "SINGLE_CYCLE": "single_cycle", "LIST_LOOP": "list_loop"}

# KittenTTS model to use — nano-fp32 is the smallest reliable model (~56 MB)
_KITTEN_MODEL = "KittenML/kitten-tts-nano-0.8-fp32"
_KITTEN_VOICE = "Luna"
_KITTEN_SPEED = 1.1

# KittenTTS outputs 24 kHz float32 mono
_TTS_SAMPLE_RATE = 24000
_TTS_CHANNELS = 1
_TTS_BITS = 16


class UnitreeSpeakSkillContainer(Module):
    """Speak skill that sends TTS audio to the Go2 robot's built-in speaker over WebRTC.

    Uses KittenTTS for fully local, offline TTS generation — no cloud API calls.
    """

    _connection: GO2ConnectionSpec
    _tts: KittenTTS | None = None
    _audio_lock: threading.Lock = threading.Lock()

    @rpc
    def start(self) -> None:
        super().start()
        logger.info(f"Loading KittenTTS model: {_KITTEN_MODEL}")
        self._tts = KittenTTS(_KITTEN_MODEL)
        logger.info("KittenTTS model loaded")

    @rpc
    def stop(self) -> None:
        self._tts = None
        super().stop()

    def _webrtc_request(self, api_id: int, parameter: dict | None = None) -> dict:  # type: ignore[type-arg]
        if parameter is None:
            parameter = {}
        request_data = {
            "api_id": api_id,
            "parameter": json.dumps(parameter) if parameter else "{}",
        }
        return self._connection.publish_request(RTC_TOPIC["AUDIO_HUB_REQ"], request_data)

    def _generate_tts_wav(self, text: str) -> tuple[bytes, float]:
        """Generate TTS locally with KittenTTS and return (wav_bytes, duration_secs)."""
        assert self._tts is not None
        # generate() returns float32 numpy array at 24 kHz
        audio: np.ndarray = self._tts.generate(text, voice=_KITTEN_VOICE, speed=_KITTEN_SPEED)
        audio = audio.squeeze()

        # Convert float32 [-1, 1] to int16
        pcm_int16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        pcm_data = pcm_int16.tobytes()

        duration = len(audio) / _TTS_SAMPLE_RATE
        wav_data = self._pcm_to_wav(pcm_data, _TTS_SAMPLE_RATE, _TTS_CHANNELS, _TTS_BITS)
        return wav_data, duration

    @staticmethod
    def _pcm_to_wav(pcm_data: bytes, sample_rate: int, channels: int, bits: int) -> bytes:
        """Wrap raw PCM bytes in a RIFF WAV header."""
        byte_rate = sample_rate * channels * bits // 8
        block_align = channels * bits // 8
        data_size = len(pcm_data)
        buf = io.BytesIO()
        buf.write(b"RIFF")
        buf.write(struct.pack("<I", 36 + data_size))   # ChunkSize
        buf.write(b"WAVE")
        buf.write(b"fmt ")
        buf.write(struct.pack("<I", 16))               # Subchunk1Size (PCM)
        buf.write(struct.pack("<H", 1))                # AudioFormat (PCM = 1)
        buf.write(struct.pack("<H", channels))
        buf.write(struct.pack("<I", sample_rate))
        buf.write(struct.pack("<I", byte_rate))
        buf.write(struct.pack("<H", block_align))
        buf.write(struct.pack("<H", bits))
        buf.write(b"data")
        buf.write(struct.pack("<I", data_size))
        buf.write(pcm_data)
        return buf.getvalue()

    def _upload_megaphone(self, wav_data: bytes, duration: float) -> None:
        """Stream WAV data to the robot speaker using megaphone mode (medium latency)."""
        logger.debug("Entering megaphone mode")
        self._webrtc_request(_AUDIO_API["ENTER_MEGAPHONE"])
        time.sleep(0.2)

        b64_data = base64.b64encode(wav_data).decode("utf-8")
        chunk_size = 16384
        chunks = [b64_data[i : i + chunk_size] for i in range(0, len(b64_data), chunk_size)]
        total_chunks = len(chunks)

        logger.info(f"Uploading megaphone audio in {total_chunks} chunks")
        for i, chunk in enumerate(chunks, 1):
            parameter = {
                "current_block_size": len(chunk),
                "block_content": chunk,
                "current_block_index": i,
                "total_block_number": total_chunks,
            }
            self._webrtc_request(_AUDIO_API["UPLOAD_MEGAPHONE"], parameter)
            if i < total_chunks:
                time.sleep(0.005)

        logger.info("Megaphone upload complete, waiting for playback")
        # Send periodic keepalives so the WebRTC data channel doesn't idle-timeout
        # during the playback wait.
        deadline = time.monotonic() + duration + 0.3
        keepalive_interval = 1.0
        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            time.sleep(min(keepalive_interval, max(0, remaining)))
            if time.monotonic() < deadline:
                try:
                    self._webrtc_request(_AUDIO_API["GET_AUDIO_LIST"])
                    logger.debug("Keepalive sent during playback wait")
                except Exception as e:
                    logger.warning(f"Keepalive failed: {e}")

    def _upload_and_play(self, wav_data: bytes, filename: str) -> None:
        """Upload WAV to robot's AudioHub and play it (higher latency, more reliable)."""
        file_md5 = hashlib.md5(wav_data).hexdigest()
        b64_data = base64.b64encode(wav_data).decode("utf-8")
        chunk_size = 61440
        chunks = [b64_data[i : i + chunk_size] for i in range(0, len(b64_data), chunk_size)]
        total_chunks = len(chunks)

        logger.info(f"Uploading audio '{filename}' in {total_chunks} chunks")
        for i, chunk in enumerate(chunks, 1):
            parameter = {
                "file_name": filename,
                "file_type": "wav",
                "file_size": len(wav_data),
                "current_block_index": i,
                "total_block_number": total_chunks,
                "block_content": chunk,
                "current_block_size": len(chunk),
                "file_md5": file_md5,
                "create_time": int(time.time() * 1000),
            }
            self._webrtc_request(_AUDIO_API["UPLOAD_AUDIO_FILE"], parameter)

        # Retrieve UUID from audio list
        uuid = filename
        list_response = self._webrtc_request(_AUDIO_API["GET_AUDIO_LIST"], {})
        if list_response and "data" in list_response:
            data_str = list_response.get("data", {}).get("data", "{}")
            audio_list = json.loads(data_str).get("audio_list", [])
            for audio in audio_list:
                if audio.get("CUSTOM_NAME") == filename:
                    uuid = audio.get("UNIQUE_ID", filename)
                    break

        self._webrtc_request(_AUDIO_API["SET_PLAY_MODE"], {"play_mode": _PLAY_MODES["NO_CYCLE"]})
        time.sleep(0.1)
        self._webrtc_request(_AUDIO_API["SELECT_START_PLAY"], {"unique_id": uuid})

    @skill
    def speak(self, text: str, use_megaphone: bool = True) -> str:
        """Speak text out loud through the robot's built-in speaker using local TTS.

        USE THIS TOOL AS OFTEN AS NEEDED. People can't normally see what you say in text, but can hear what you speak.

        Try to be as concise as possible. Remember that speaking takes time, so get to the point quickly.

        Note: TTS is English only. For best results keep sentences short and clear.

        Args:
            text: The text to speak aloud (English only).
            use_megaphone: If True (default), use megaphone mode (~1s latency).
                           If False, use AudioHub upload+play (~5-10s latency, more reliable).

        Example usage:

            speak("Hello, I am your robot assistant.")
        """
        with self._audio_lock:
            display_text = text[:50] + "..." if len(text) > 50 else text
            logger.info(f"Speaking on robot speaker: '{display_text}'")

            try:
                wav_data, duration = self._generate_tts_wav(text)
                logger.info(f"Audio: {len(wav_data) / 1024:.1f} KB, {duration:.1f}s")

                if use_megaphone:
                    try:
                        self._upload_megaphone(wav_data, duration)
                        self._webrtc_request(_AUDIO_API["EXIT_MEGAPHONE"])
                        return f"Spoke: '{display_text}' via robot speaker (megaphone)"
                    except Exception as e:
                        logger.warning(f"Megaphone failed ({e}), falling back to AudioHub")
                        try:
                            self._webrtc_request(_AUDIO_API["EXIT_MEGAPHONE"])
                        except Exception:
                            pass

                filename = f"speak_{int(time.time() * 1000)}"
                self._upload_and_play(wav_data, filename)
                return f"Spoke: '{display_text}' via robot speaker (AudioHub)"

            except Exception as e:
                logger.error(f"Error speaking on robot: {e}")
                return f"Error speaking text: {e!s}"
