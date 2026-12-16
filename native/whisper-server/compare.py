"""Compare two local Wyoming servers in alternating fresh processes on Linux."""

import argparse
import asyncio
import json
import math
import os
import statistics
import subprocess
import sys
import time
import wave
from pathlib import Path

from wyoming.asr import Transcribe
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.info import Describe


async def request(port: int, pcm: bytes) -> tuple[str, float]:
    async with AsyncTcpClient("127.0.0.1", port) as client:
        await client.write_event(Transcribe(language="en").event())
        await client.write_event(AudioStart(16000, 2, 1).event())
        await client.write_event(AudioChunk(16000, 2, 1, pcm).event())
        start = time.perf_counter()
        await client.write_event(AudioStop().event())
        events = []
        text = None
        while True:
            event = await client.read_event()
            if event is None or event.type == "error":
                raise RuntimeError(event)
            events.append(event.type)
            if event.type == "transcript":
                elapsed = (time.perf_counter() - start) * 1000
                text = event.data["text"]
            if event.type == "transcript-stop":
                break
        if text is None or events[0] != "transcript-start":
            raise RuntimeError(events)
        return text, elapsed


async def wait_ready(proc: subprocess.Popen[bytes], port: int) -> None:
    while proc.poll() is None:
        try:
            async with AsyncTcpClient("127.0.0.1", port) as client:
                await client.write_event(Describe().event())
                info = await client.read_event()
                if info is None or info.type != "info" or not info.data["asr"]:
                    raise RuntimeError(info)
                return
        except OSError:
            await asyncio.sleep(0.01)
    raise RuntimeError(f"server exited {proc.returncode}")


async def measure(cmd: list[str], port: int, pcm: bytes, count: int) -> dict:
    start = time.perf_counter()
    proc = subprocess.Popen(cmd)
    try:
        await asyncio.wait_for(wait_ready(proc, port), 60)
        ready_ms = (time.perf_counter() - start) * 1000
        for _ in range(5):
            await request(port, pcm)
        stats = Path(f"/proc/{proc.pid}/stat")

        def cpu_s() -> float:
            return sum(map(int, stats.read_text().split()[13:15])) / os.sysconf(
                "SC_CLK_TCK"
            )

        before = cpu_s()
        rows = [await request(port, pcm) for _ in range(count)]
        cpu = (cpu_s() - before) * 1000 / count
        texts = {row[0] for row in rows}
        if len(texts) != 1 or not rows[0][0]:
            raise RuntimeError(texts)
        if (await request(port, bytes(len(pcm))))[0]:
            raise RuntimeError("silence produced text")
        pair = await asyncio.gather(request(port, pcm), request(port, pcm))
        if any(row[0] != rows[0][0] for row in pair):
            raise RuntimeError(pair)
        status = Path(f"/proc/{proc.pid}/status").read_text().splitlines()
        rss = next(int(s.split()[1]) / 1024 for s in status if s.startswith("VmRSS:"))
        times = sorted(row[1] for row in rows)
        return {
            "ready_ms": ready_ms,
            "text": rows[0][0],
            "p50": statistics.median(times),
            "p99": times[math.ceil(0.99 * count) - 1],
            "cpu_ms": cpu,
            "rss_mib": rss,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--port", type=int, default=10395)
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()
    with wave.open(str(args.clip), "rb") as wav:
        if wav.getparams()[:3] != (1, 2, 16000):
            parser.error("expected mono, 16-bit, 16 kHz WAV")
        pcm = wav.readframes(wav.getnframes())
    common = [
        "--model",
        "base.en",
        "--uri",
        f"tcp://127.0.0.1:{args.port}",
        "--streaming",
    ]
    python = [
        sys.executable,
        "-m",
        "wyoming_whisper_trt",
        "--data-dir",
        str(args.checkpoint.parent),
        "--compute-type",
        "float16",
        *common,
    ]
    native = [str(args.native.resolve()), "--checkpoint", str(args.checkpoint), *common]
    texts = set()
    for name, cmd in [("python", python), ("rust", native)] * 2:
        result = await asyncio.wait_for(measure(cmd, args.port, pcm, args.runs), 180)
        print(json.dumps({"server": name, **result}), flush=True)
        texts.add(result["text"])
    if len(texts) != 1:
        raise RuntimeError(texts)


if __name__ == "__main__":
    asyncio.run(main())
