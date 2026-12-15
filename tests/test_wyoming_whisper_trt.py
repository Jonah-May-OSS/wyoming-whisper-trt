"""End-to-end test for the wyoming_whisper_trt server.

Speaks the Wyoming protocol to the real server over TCP (the deployment
transport) and checks a known transcription. Requires a CUDA GPU
(TensorRT engine inference), so it skips on CPU-only CI runners; run it
on GPU hardware via script/test. With cold engine caches the first run
also builds the TensorRT engines, which can take a few minutes per
compute type.
"""

import asyncio
import io
import os
import re
import socket
import sys
import wave
from asyncio.subprocess import DEVNULL, PIPE, Process
from collections.abc import Callable
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioStart, AudioStop, wav_to_chunks
from wyoming.error import Error
from wyoming.event import Event, async_read_event, async_write_event
from wyoming.info import Describe, Info

from whisper_trt.inference import WhisperTRT
from whisper_trt.text import get_tokenizer
from wyoming_whisper_trt.handler import (
    TARGET_RATE,
    HandlerContext,
    HandlerSettings,
    WhisperTrtEventHandler,
    _rms,
    wav_bytes_to_np_array,
)

_CUDA_AVAILABLE = torch.cuda.is_available()

_DIR = Path(__file__).parent
_PROGRAM_DIR = _DIR.parent
# The engine cache these tests build into. Overridable because a cold build is
# minutes (longer for int8, which calibrates), and CI runners keep a persistent
# cache mount: pointing this there pays the build once instead of every run.
_LOCAL_DIR = Path(os.environ.get("WHISPER_TRT_TEST_DATA_DIR") or _PROGRAM_DIR / "local")
_SAMPLES_PER_CHUNK = 1024
# Generous: covers a cold TensorRT engine build before the port opens.
_STARTUP_TIMEOUT = 600
_TRANSCRIBE_TIMEOUT = 120

_INT8_WARNING_FRAGMENT = "int8 quantizes the encoder's convolutions"


def _free_port() -> int:
    """Ask the OS for a free TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _drain(stream: asyncio.StreamReader, buf: bytearray) -> None:
    """Continuously read a stream into a buffer so the pipe never fills."""
    while True:
        chunk = await stream.read(4096)
        if not chunk:
            return
        buf.extend(chunk)


def _server_diagnostics(
    proc: Process, stdout_buf: bytearray, stderr_buf: bytearray
) -> str:
    """Describe the server process state for a failure message."""
    return (
        f"server returncode={proc.returncode}\n"
        f"--- server stdout tail ---\n{stdout_buf.decode(errors='replace')[-2000:]}\n"
        f"--- server stderr tail ---\n{stderr_buf.decode(errors='replace')[-4000:]}"
    )


async def _connect_when_ready(
    proc: Process, port: int, stdout_buf: bytearray, stderr_buf: bytearray
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Poll the server port until it accepts, failing fast if the server dies."""
    deadline = asyncio.get_running_loop().time() + _STARTUP_TIMEOUT
    while True:
        if proc.returncode is not None:
            pytest.fail(
                "Server exited before accepting connections.\n"
                + _server_diagnostics(proc, stdout_buf, stderr_buf)
            )
        try:
            return await asyncio.open_connection("127.0.0.1", port)
        except OSError:
            if asyncio.get_running_loop().time() > deadline:
                pytest.fail(
                    "Server did not open its port in time.\n"
                    + _server_diagnostics(proc, stdout_buf, stderr_buf)
                )
            await asyncio.sleep(0.5)


async def _next_event_of(
    reader: asyncio.StreamReader,
    is_type: Callable[[str], bool],
    timeout: float | None,
) -> Event:
    """Read events until one matches the given Wyoming type predicate."""
    while True:
        event = await asyncio.wait_for(async_read_event(reader), timeout=timeout)
        if event is None:
            pytest.fail("Server closed the connection mid-conversation")
        if is_type(event.type):
            return event


def _make_wav_bytes(samples: np.ndarray, rate: int, channels: int) -> bytes:
    """Encode int16 PCM samples (interleaved if multi-channel) as WAV bytes."""
    buf = io.BytesIO()
    writer: wave.Wave_write = wave.open(buf, "wb")
    try:
        writer.setframerate(rate)
        writer.setsampwidth(2)
        writer.setnchannels(channels)
        writer.writeframes(samples.astype("<i2").tobytes())
    finally:
        writer.close()
    return buf.getvalue()


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("rate", [16000, 44100])
def test_wav_bytes_to_np_array_normalizes(channels: int, rate: int) -> None:
    """Any channel count / rate must decode to 1-D 16 kHz mono float32.

    Regression guard for the multi-channel array that exploded
    log_mel_spectrogram's padding into a multi-gigabyte allocation.
    """
    frames = rate  # one second
    mono = (np.sin(np.linspace(0, 220.0, frames)) * 10000).astype("<i2")
    interleaved = np.repeat(mono, channels) if channels > 1 else mono

    audio = wav_bytes_to_np_array(_make_wav_bytes(interleaved, rate, channels))

    assert audio.ndim == 1
    assert audio.dtype == np.float32
    assert audio.flags["C_CONTIGUOUS"]
    assert abs(audio.size - TARGET_RATE) <= 1  # resampled to ~1 s at 16 kHz
    assert audio.max() <= 1.0 and audio.min() >= -1.0


def test_rms_of_silence_is_zero() -> None:
    """Digital silence (and an empty array) must have zero RMS."""
    assert _rms(np.zeros(16000, dtype=np.float32)) == 0.0
    assert _rms(np.array([], dtype=np.float32)) == 0.0


def test_rms_of_full_scale_square_wave_is_one() -> None:
    """A full-scale ±1 signal has unit RMS; a quiet signal stays below a gate."""
    square = np.tile([1.0, -1.0], 8000).astype(np.float32)
    assert _rms(square) == pytest.approx(1.0)
    assert _rms(np.full(16000, 0.001, dtype=np.float32)) < 0.01


def test_is_no_speech_gate() -> None:
    """The no-speech gate fires only above threshold and stays off when disabled."""
    tokenizer = get_tokenizer(multilingual=False)
    no_speech = tokenizer.no_speech
    high = np.zeros((1, 1, no_speech + 1), dtype=np.float32)
    low = np.zeros_like(high)
    high[0, 0, no_speech] = 20.0
    low[0, 0, 0] = 20.0

    gate = WhisperTRT._is_no_speech
    assert gate(tokenizer, high, 0.6) is True
    assert gate(tokenizer, low, 0.6) is False
    assert gate(tokenizer, high, None) is False  # disabled


@pytest.mark.asyncio
@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="requires a CUDA GPU")
@pytest.mark.parametrize(
    ("compute_type", "decoder_mode", "extra_args"),
    [
        ("float16", "kv", ()),
        ("int8", "kv", ()),
        ("float16", "simple", ()),
        ("float16", "kv", ("--no-cuda-graphs",)),
    ],
)
async def test_wyoming_whisper_trt(
    compute_type: str, decoder_mode: str, extra_args: tuple[str, ...]
) -> None:
    """Transcribe a known WAV through the real server over TCP.

    The "simple" case covers the retired mode's alias: it must warn and still
    transcribe with the KV-cached decoder. The --no-cuda-graphs case runs the
    same engines with plain per-step launches.
    """
    port = _free_port()
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "wyoming_whisper_trt",
        "--uri",
        f"tcp://127.0.0.1:{port}",
        "--model",
        "base",
        "--data-dir",
        str(_LOCAL_DIR),
        "--compute-type",
        compute_type,
        "--decoder-mode",
        decoder_mode,
        "--language",
        "en",
        *extra_args,
        stdin=DEVNULL,
        stdout=PIPE,
        stderr=PIPE,
        cwd=_PROGRAM_DIR,
    )
    assert proc.stdout is not None and proc.stderr is not None

    # Drain both streams in the background: logs and native TensorRT output
    # can exceed the pipe buffer and would otherwise deadlock the server.
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    drains = [
        asyncio.create_task(_drain(proc.stdout, stdout_buf)),
        asyncio.create_task(_drain(proc.stderr, stderr_buf)),
    ]

    writer = None
    try:
        reader, writer = await _connect_when_ready(proc, port, stdout_buf, stderr_buf)

        # Protocol sanity: the server must describe at least one ASR model.
        await async_write_event(Describe().event(), writer)
        info = Info.from_event(
            await _next_event_of(reader, Info.is_type, _TRANSCRIBE_TIMEOUT)
        )
        assert len(info.asr) == 1, "Expected one asr service"
        assert len(info.asr[0].models) > 0, "Expected at least one model"

        # Transcribe a known WAV.
        await async_write_event(Transcribe(language="en").event(), writer)
        wav_path = _DIR / "turn_on_the_living_room_lamp.wav"
        with wave.open(str(wav_path), "rb") as wav:
            await async_write_event(
                AudioStart(
                    rate=wav.getframerate(),
                    width=wav.getsampwidth(),
                    channels=wav.getnchannels(),
                ).event(),
                writer,
            )
            for chunk in wav_to_chunks(wav, _SAMPLES_PER_CHUNK):
                await async_write_event(chunk.event(), writer)
            await async_write_event(AudioStop().event(), writer)

        transcript = Transcript.from_event(
            await _next_event_of(reader, Transcript.is_type, _TRANSCRIBE_TIMEOUT)
        )
        text = re.sub(r"[^a-z ]", "", transcript.text.lower().strip())
        assert text == "turn on the living room lamp"
    finally:
        if writer is not None:
            writer.close()
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=30)
            except TimeoutError:
                proc.kill()
                await proc.wait()
        await asyncio.gather(*drains)

    if compute_type == "int8":
        # int8 trades accuracy for speed, so the accuracy warning must be present.
        assert _INT8_WARNING_FRAGMENT in stderr_buf.decode(errors="replace"), (
            "Expected the int8 accuracy warning in server logs"
        )
    if decoder_mode == "simple":
        assert "--decoder-mode simple is deprecated" in stderr_buf.decode(
            errors="replace"
        ), "Expected the simple deprecation warning in server logs"


class _ExplodingModel(WhisperTRT):
    """A model in the state a GPU-OOM start-up leaves behind.

    ``TRTModule.context`` is ``None``, so the first tensor binding raises
    ``AttributeError`` from inside torch2trt rather than anything in the
    ``RuntimeError`` family the handler used to catch.
    """

    def __init__(self) -> None:
        pass

    def transcribe(
        self,
        audio: str | np.ndarray,
        language: str = "auto",
        stream: bool = False,
        initial_prompt: str | None = None,
        no_speech_threshold: float | None = None,
    ) -> dict[str, str]:
        raise AttributeError("'NoneType' object has no attribute 'set_tensor_address'")


class _CapturingHandler(WhisperTrtEventHandler):
    """Handler that records the events it would have sent to a client.

    Overriding ``write_event`` is what lets this run without a real connection,
    so the writer is never touched.
    """

    def __init__(self, model: WhisperTRT) -> None:
        super().__init__(
            asyncio.StreamReader(),
            cast(asyncio.StreamWriter, Mock(spec=asyncio.StreamWriter)),
            HandlerContext(
                wyoming_info=Info(),
                model=model,
                model_lock=asyncio.Lock(),
            ),
            HandlerSettings(),
        )
        self.written: list[Event] = []

    async def write_event(self, event: Event) -> None:
        self.written.append(event)


def _record_one_second(handler: WhisperTrtEventHandler) -> None:
    """Put a second of audible 16 kHz mono speech-ish audio in the handler."""
    handler._wav_buffer = io.BytesIO()
    writer: wave.Wave_write = wave.open(handler._wav_buffer, "wb")
    writer.setframerate(TARGET_RATE)
    writer.setsampwidth(2)
    writer.setnchannels(1)
    tone = (np.sin(np.linspace(0, 440.0, TARGET_RATE)) * 10000).astype("<i2")
    writer.writeframes(tone.tobytes())
    handler._wave_writer = writer


async def test_transcription_failure_reports_an_error_event() -> None:
    """A model fault must come back as an Error, not kill the connection.

    Regression guard for a five-day silent outage: the handler caught only
    ``(RuntimeError, OSError, ValueError)``, so the ``AttributeError`` raised by
    a TRT module with no execution context escaped and tore down the Wyoming
    event-handler task. Home Assistant saw the connection drop with nothing to
    tie it back to this server, and every voice command failed with no error
    surfaced anywhere.
    """
    handler = _CapturingHandler(_ExplodingModel())
    _record_one_second(handler)

    await handler._handle_audio_stop()

    errors = [e for e in handler.written if Error.is_type(e.type)]
    assert len(errors) == 1, "expected exactly one Error event"
    error = Error.from_event(errors[0])
    assert error.code == "AttributeError"
    assert "set_tensor_address" in (error.text or "")

    # An EMPTY transcript still has to follow, so the client completes its
    # turn instead of hanging, and never speaks the error text back.
    transcripts = [
        Transcript.from_event(e) for e in handler.written if Transcript.is_type(e.type)
    ]
    assert [t.text for t in transcripts] == [""]
