#!/usr/bin/env python3

"""
Main entry point for the Whisper TRT server.

This script initializes the Whisper TRT model, sets up the server, and handles client events.
"""

import argparse
import asyncio
import logging
import math
import os
import sys
import time
import warnings
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from wyoming.info import AsrModel, AsrProgram, Attribution, Info
from wyoming.server import AsyncServer

from whisper_trt import (
    BuildSettings,
    IncompatibleEngineError,
    WhisperTRT,
    auto_workspace_mb,
    device,
    find_cached_workspaces_mb,
    get_device_arch_tag,
    get_model_filename,
    get_trt_version_tag,
    int8_available,
    load_trt_model,
)

from . import __version__
from .handler import HandlerContext, HandlerSettings, WhisperTrtEventHandler

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class NanosecondFormatter(logging.Formatter):
    """Custom formatter to include nanoseconds in log timestamps."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        """Formats the time with nanosecond precision."""
        ct = record.created
        t = time.localtime(ct)
        s = time.strftime("%Y-%m-%d %H:%M:%S", t)
        return f"{s}.{int(ct * 1e9) % 1_000_000_000:09d}"


def setup_logging(debug: bool, log_format: str) -> None:
    """
    Sets up logging with the specified level and format.

    Args:
        debug (bool): Whether to enable DEBUG level logging.
        log_format (str): Format string for log messages.
    """
    formatter = NanosecondFormatter(log_format)
    # Log to stderr: with --uri stdio:// the Wyoming protocol owns stdout,
    # and any log line written there corrupts the event stream.
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG if debug else logging.INFO)
    root_logger.handlers = [handler]

    logger.debug("Logging has been configured.")


def normalize_model_name(model_name: str) -> str:
    """
    Normalizes the model name to ensure it matches the expected format while
    retaining language-specific suffixes.

    Args:
        model_name (str): The input model name.

    Returns:
        str: The normalized model name.
    """
    normalized_name = model_name.lower()
    logger.debug("Normalized model name: '%s' to '%s'.", model_name, normalized_name)
    return normalized_name


def is_language_specific(model_name: str) -> bool:
    """
    Determines if the model is language-specific based on its name.

    Args:
        model_name (str): The name of the model.

    Returns:
        bool: True if the model is language-specific, False otherwise.
    """
    return "." in model_name


def extract_languages(model: WhisperTRT, model_name: str) -> list[str]:
    """
    Extracts supported languages from the Whisper TRT model.

    Args:
        model (WhisperTRT): The Whisper TRT model instance.
        model_name (str): The name of the model.

    Returns:
        list[str]: A list of supported language codes.
    """
    if is_language_specific(model_name):
        # For example, "small.en" -> "en"
        language_code = model_name.split(".")[-1]
        languages = [language_code]
        logger.debug(
            "Model '%s' is language-specific. Supported language: %s",
            model_name,
            languages,
        )
    else:
        try:
            # If your WhisperTRT class has a get_supported_languages() method,
            # it would return a list of all valid language codes. If not, fallback to ["en"].
            languages = model.get_supported_languages()
            logger.debug(
                "Supported languages retrieved for model '%s': %s",
                model_name,
                languages,
            )
        except AttributeError:
            logger.warning(
                "Model does not have 'get_supported_languages' method. Defaulting to ['en']."
            )
            languages = ["en"]
        except (RuntimeError, ValueError, TypeError) as err:
            logger.error(
                "Error retrieving languages from model: %s. Defaulting to ['en'].",
                err,
            )
            languages = ["en"]
    return languages


def build_wyoming_info(
    model_name: str, languages: list[str], streaming: bool = False
) -> Info:
    """
    Builds the Wyoming Info object with ASR model details.

    Args:
        model_name (str): The name of the ASR model.
        languages (list[str]): Supported languages for the model.
        streaming (bool): Whether transcript streaming is enabled.

    Returns:
        Info: The constructed Info object.
    """
    wyoming_info = Info(
        asr=[
            AsrProgram(
                name="whisper-trt",
                description="OpenAI Whisper with TensorRT",
                attribution=Attribution(
                    name="NVIDIA-AI-IOT",
                    url="https://github.com/NVIDIA-AI-IOT/whisper_trt",
                ),
                installed=True,
                version=__version__,
                supports_transcript_streaming=streaming,
                models=[
                    AsrModel(
                        name=model_name,
                        description=model_name,
                        attribution=Attribution(
                            name="OpenAI",
                            url="https://huggingface.co/OpenAI",
                        ),
                        installed=True,
                        languages=languages,
                        version=__version__,
                    )
                ],
            )
        ],
    )
    logger.debug(
        "Wyoming Info built with model '%s' and languages %s.",
        model_name,
        languages,
    )
    return wyoming_info


async def run_server(
    uri: str,
    handler_factory_func: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> None:
    """
    Initializes and runs the asynchronous server.

    Args:
        uri (str): The URI to bind the server to.
        handler_factory_func: The handler factory function.
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.
    """
    # Create the wyoming server (e.g. AsyncTcpServer)
    server = AsyncServer.from_uri(uri)
    logger.info("Server initialized and listening on %s.", uri)

    try:
        await server.run(handler_factory_func, *args, **kwargs)
    except (RuntimeError, OSError, ValueError) as err:
        logger.error("Server encountered an error: %s", err)
        raise
    finally:
        # Use the stop method to handle event handler shutdown and server closure
        await server.stop()
        logger.info("Server and event handlers stopped gracefully.")


def _log_runtime_configuration(model_name: str, language: str) -> None:
    """Emit one line naming what actually got loaded.

    Every field here is something the process can end up running with *other*
    than what was asked for, and each has a silent-degradation path: an engine
    restored from a checkpoint built under different settings, a decoder that
    fell back, a language tag that does not match an English-only model. Where
    a config value and the loaded reality can diverge, this reports the loaded
    reality.

    Deliberately one greppable line at INFO, rather than the DEBUG lines that
    carry the same facts, because CI asserts on it: a smoke test that only
    proves the process listens on a port cannot tell a working TensorRT engine
    from a degraded one, and nothing can be asserted that is not printed.
    """
    logger.info(
        "whisper-trt runtime: model=%s compute_type=%s decoder=%s language=%s "
        "device='%s' arch=%s tensorrt=%s (tag %s) cuda=%s",
        model_name,
        BuildSettings.get_compute_type(),
        BuildSettings.decoder_mode,
        language,
        device.device_name(),
        get_device_arch_tag(),
        device.trt_version(),
        get_trt_version_tag(),
        device.cuda_runtime_version(),
    )


def _apply_compute_type(compute_type: str, *, runtime_only: bool = False) -> None:
    """Configure the builder for the requested compute type.

    Warns when int8 is selected, since quantizing costs accuracy that only
    measurement on the target hardware can quantify, and says so up front when
    this environment cannot build an int8 engine at all.
    """
    BuildSettings.quant_mode = compute_type
    BuildSettings.fp16_mode = compute_type == "float16"
    if compute_type == "int8":
        if not runtime_only and not int8_available():
            # Not fatal: an engine cached from an environment that *did* have
            # ModelOpt still loads and runs. Only a build needs it.
            logger.error(
                "int8 was requested but NVIDIA ModelOpt is unavailable, so no INT8 "
                "engine can be built here (this is expected on the iGPU/JetPack "
                "image). Loading a cached int8 engine still works; otherwise use "
                "COMPUTE_TYPE=float16."
            )
        logger.warning(
            "int8 quantizes the encoder's convolutions and projections to INT8 "
            "(explicit Q/DQ, calibrated on the bundled speech clips) and runs "
            "everything else — attention, norms, and the whole decoder — in "
            "FP16. Unlike float16 this trades accuracy for speed, and the "
            "engine takes longer to build. Compare WER and latency with "
            "script/benchmark, and check which layers actually came out INT8 "
            "with script/layer_report, before running it in production."
        )


def _parse_args() -> argparse.Namespace:
    """Build the argument parser and parse the command line."""
    parser = argparse.ArgumentParser(description="Whisper TRT ASR Server")
    parser.add_argument(
        "--model",
        required=True,
        help="Name of Whisper model to use (e.g., 'tiny', 'small', 'small.en')",
    )
    parser.add_argument(
        "--uri",
        required=True,
        help="Server URI to bind to (e.g., 'unix://', 'tcp://')",
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        action="append",
        help="Data directory to check for downloaded models",
    )
    parser.add_argument(
        "--download-dir",
        help="Directory to download models into (default: first data dir)",
    )
    parser.add_argument(
        "--compute-type",
        default="float16",
        choices=["float32", "float16", "int8"],
        help=(
            "Compute type (float32, float16, int8). int8 requests an "
            "INT8-calibrated encoder (decoder stays FP16), but TensorRT may "
            "choose FP16 for every layer anyway; measured on TensorRT 10 the "
            "engine came out identical to float16. See README."
        ),
    )
    parser.add_argument(
        "--decoder-mode",
        default="kv",
        choices=["kv", "simple"],
        help=(
            "Decoder implementation. 'kv' (default, and the only one) caches "
            "attention K/V across decode steps. 'simple' is deprecated: it "
            "now runs 'kv' with --no-prefill-engine, which uses about as "
            "little VRAM at the same speed. See README."
        ),
    )
    parser.add_argument(
        "--no-cuda-graphs",
        dest="cuda_graphs",
        action="store_false",
        help=(
            "Disable CUDA-graph replay of the per-token decoder step (on by "
            "default with --decoder-mode kv). The decode loop is host-launch-"
            "bound, so replaying a captured graph roughly halves per-step time "
            "and tightens the p99 tail; disabling it runs the same engines "
            "with plain per-step launches (same checkpoint, no rebuild)."
        ),
    )
    parser.add_argument(
        "--no-prefill-engine",
        dest="prefill_engine",
        action="store_false",
        help=(
            "Skip loading the prompt-prefill engine with the CUDA-graph "
            "decoder. Saves VRAM (it duplicates every decoder weight: "
            "~108 MiB on base.en, ~254 MiB on small.en, ~1.5 GB on "
            "large-v3) but adds latency, since the cache is then primed by "
            "replaying one decoder step per prompt token (+1.5 ms on "
            "base.en, +5 ms on small.en). Transcripts are unchanged. No "
            "rebuild either way."
        ),
    )
    parser.add_argument(
        "--max-workspace-mb",
        type=int,
        default=None,
        help=(
            "Per-engine TensorRT build-time scratch budget in MiB. This bounds "
            "the workspace tactic search may use; it does not control runtime "
            "VRAM (use --decoder-mode for that). Defaults to an automatic budget "
            "chosen from the model size and free VRAM (more generous for large "
            "models). Set this only to override that default. Engines are cached "
            "by compute-type, decoder-mode, and workspace budget."
        ),
    )
    parser.add_argument(
        "--initial-prompt",
        default=None,
        help="Optional text to provide as a prompt for the first window",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Enable partial transcription streaming",
    )
    parser.add_argument(
        "--no-speech-threshold",
        type=float,
        default=0.6,
        help=(
            "Suppress silence hallucinations (e.g. 'www.mooji.org'): drop a "
            "window whose '<|nospeech|>' probability is at or above this value "
            "(0.0-1.0). Set to a value > 1 to disable. Default: 0.6."
        ),
    )
    parser.add_argument(
        "--silence-threshold",
        type=float,
        default=0.005,
        help=(
            "Hard energy gate: skip transcription for audio whose "
            "normalized ([-1, 1]) RMS is below this value, emitting an empty "
            "transcript. Default: 0.005. Set to 0.0 to disable; increasing "
            "the threshold can reject quiet speech."
        ),
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable DEBUG level logging",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Print version and exit",
    )
    parser.add_argument(
        "--log-format",
        default="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        help="Format for log messages",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="auto",
        help="Default language to use for transcription. Use 'auto' for detection.",
    )

    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    """Validate numeric CLI arguments, exiting with an error on bad values."""
    # no-speech-threshold: non-negative (values > 1.0 disable the gate)
    if math.isnan(args.no_speech_threshold):
        logger.error("Invalid --no-speech-threshold: NaN is not allowed.")
        sys.exit(1)
    if args.no_speech_threshold < 0.0:
        logger.error(
            "Invalid --no-speech-threshold value: %f. Must be non-negative "
            "(values > 1.0 disable the feature).",
            args.no_speech_threshold,
        )
        sys.exit(1)

    # silence-threshold: a normalized RMS in [0.0, 1.0]
    if math.isnan(args.silence_threshold):
        logger.error("Invalid --silence-threshold: NaN is not allowed.")
        sys.exit(1)
    if not 0.0 <= args.silence_threshold <= 1.0:
        logger.error(
            "Invalid --silence-threshold value: %f. Must be in range [0.0, 1.0].",
            args.silence_threshold,
        )
        sys.exit(1)

    # max-workspace-mb (None means "auto", resolved later)
    if args.max_workspace_mb is not None and args.max_workspace_mb <= 0:
        logger.error(
            "Invalid --max-workspace-mb value: %d. Must be a positive integer.",
            args.max_workspace_mb,
        )
        sys.exit(1)


def _silence_unsupported_arch_warning() -> None:
    """Drop torch's "this GPU is unsupported" warning on Jetson Orin.

    Torch compares the device's compute capability against the arch list its
    wheel was published for. Orin is sm_87, which the ARM64 CUDA wheels do not
    name, so torch warns at CUDA init -- but CUDA runs a cubin on any GPU
    sharing its major version, so the sm_80 code in those wheels executes
    natively on sm_87. The warning is a list lookup, not a measurement, and it
    reads as a fatal misconfiguration to anyone reading container logs.

    Deliberately narrow: the pattern pins capability 8.7, so the same warning
    about a genuinely unsupported GPU (a CC 5.0 card, say) still reaches the
    log. Both phrasings are matched because torch reworded the message; the
    filter is anchored at the start, which is where "Found GPU" sits. Must run
    before anything touches CUDA.
    """
    warnings.filterwarnings(
        "ignore",
        message=r"Found GPU.*(?:compute capability \(CC\)|cuda capability) 8\.7",
        category=UserWarning,
    )


async def main() -> None:
    """Main entry point."""
    # Process-wide and cheap: only an engine build imports torch now, but when
    # one does, torch initialising CUDA is what emits the warning.
    _silence_unsupported_arch_warning()
    args = _parse_args()
    _validate_args(args)

    # Setup logging
    setup_logging(args.debug, args.log_format)

    # Normalize model name
    model_name = normalize_model_name(args.model)

    # ModelOpt can initialize CUDA during the INT8 availability check.
    device.configure_blocking_sync()

    # Set compute-type
    runtime_only = os.environ.get("WHISPER_TRT_RUNTIME_ONLY") == "true"
    _apply_compute_type(args.compute_type, runtime_only=runtime_only)

    # Select the decoder implementation (must precede get_model_filename, which
    # keys the cache on the decoder mode).
    if args.decoder_mode == "simple":
        # Retired in T5. Its one advantage was VRAM, and "kv" without the
        # prefill engine matches it (8 MiB more on base.en) and decodes at
        # least as fast, so honour the intent rather than refuse to start.
        logger.warning(
            "--decoder-mode simple is deprecated and now runs 'kv' with "
            "--no-prefill-engine (about the same VRAM and speed). "
            "To keep this setup and silence the warning, set DECODER_MODE=kv "
            "and pass --no-prefill-engine (DECODER_MODE=kv alone also loads "
            "the prefill engine, which uses more VRAM)."
        )
        args.decoder_mode = "kv"
        args.prefill_engine = False
    BuildSettings.decoder_mode = args.decoder_mode
    BuildSettings.cuda_graphs = args.cuda_graphs
    BuildSettings.load_prefill_engine = args.prefill_engine
    logger.debug(
        "Decoder mode set to '%s' (engines '%s', cuda_graphs=%s).",
        args.decoder_mode,
        BuildSettings.effective_decoder_mode(),
        args.cuda_graphs,
    )

    # Set download directory to first data directory if not specified
    if not args.download_dir:
        args.download_dir = args.data_dir[0]
        logger.debug(
            "No download directory specified. Using first data directory: %s",
            args.download_dir,
        )

    download_path = Path(args.download_dir)
    try:
        download_path.mkdir(parents=True, exist_ok=True)
        logger.debug("Ensured download directory exists at '%s'.", download_path)
    except OSError as e:
        logger.error(
            "Failed to create download directory at '%s': %s", download_path, e
        )
        sys.exit(1)

    # Load Whisper TRT model
    try:
        logger.info("Loading Whisper TRT model '%s'...", model_name)
        # Resolve the build-time workspace budget. When unset, pick one from the
        # model size and free VRAM (more generous for large models); an explicit
        # --max-workspace-mb always wins. Does not control runtime VRAM. This is
        # inside the try because an unsupported model name raises from the
        # cached-engine lookup, and it must get the same startup error as a
        # failed load.
        BuildSettings.max_workspace_explicit = args.max_workspace_mb is not None
        # Other cached budgets, tried in order if the chosen one is unusable.
        fallback_mb: list[int] = []
        if args.max_workspace_mb is None:
            # An engine already on disk wins over a fresh pick: the fresh pick
            # depends on how much VRAM happens to be free right now, and a
            # different answer would rebuild an engine that already exists.
            cached = find_cached_workspaces_mb(
                download_path, model_name, BuildSettings.get_compute_type()
            )
            if cached:
                args.max_workspace_mb, *fallback_mb = cached
                logger.debug(
                    "Reusing cached engine's workspace: %d MiB.", args.max_workspace_mb
                )
            else:
                args.max_workspace_mb = auto_workspace_mb(model_name)
                logger.debug(
                    "Auto-selected TensorRT workspace: %d MiB.", args.max_workspace_mb
                )
        BuildSettings.max_workspace_size = args.max_workspace_mb << 20
        logger.debug("TensorRT max workspace set to %d MiB.", args.max_workspace_mb)

        # The built TRT engine checkpoint lives in the download dir. Its
        # filename encodes compute type, decoder mode, workspace budget, and the
        # GPU compute capability, so a dir shared between machines with
        # different GPUs never yields an engine this device can't deserialize.
        def _engine_path(workspace_mb: int) -> str:
            return os.path.join(
                args.download_dir,
                get_model_filename(
                    model_name,
                    BuildSettings.get_compute_type(),
                    max_workspace_mb=workspace_mb,
                ),
            )

        model_path = _engine_path(args.max_workspace_mb)
        if runtime_only and not Path(model_path).is_file():
            raise FileNotFoundError(f"Missing engine checkpoint {model_path}")
        trt_model = load_trt_model(
            model_name,
            path=model_path,
            build=not runtime_only,
            verbose=args.debug,
            language=args.language,
            repair=not runtime_only,
            fallbacks=[_engine_path(mb) for mb in fallback_mb],
        )
        logger.info("Whisper TRT model '%s' loaded successfully.", model_name)
        _log_runtime_configuration(model_name, args.language)
    except (KeyError, RuntimeError, OSError, ValueError) as err:
        if runtime_only and isinstance(
            err, (FileNotFoundError, IncompatibleEngineError)
        ):
            logger.error(
                "Run wyoming-whisper-trt-builder on this GPU with the same model, "
                "compute type and shared data directory before starting the server."
            )
        logger.error("Failed to load Whisper TRT model '%s': %s", model_name, err)
        sys.exit(1)

    # Extract supported languages
    languages = extract_languages(trt_model, model_name)

    # Build Wyoming Info
    wyoming_info = build_wyoming_info(model_name, languages, streaming=args.streaming)

    # Initialize asyncio lock for model access
    model_lock = asyncio.Lock()
    logger.debug("Initialized asyncio lock for model access.")

    # Create the event handler factory, passing the user-defined language
    handler_factory_func = partial(
        WhisperTrtEventHandler,
        context=HandlerContext(
            wyoming_info=wyoming_info,
            model=trt_model,
            model_lock=model_lock,
        ),
        settings=HandlerSettings(
            initial_prompt=args.initial_prompt,
            streaming=args.streaming,
            default_language=args.language,
            no_speech_threshold=args.no_speech_threshold,
            silence_rms_threshold=args.silence_threshold,
        ),
    )

    # Run the server
    try:
        logger.info("Starting the Whisper TRT ASR server...")
        await run_server(args.uri, handler_factory_func)
    except (RuntimeError, OSError, ValueError) as err:
        logger.error("Server encountered an unexpected error: %s", err)
        sys.exit(1)


def run() -> None:
    """Runs the main asynchronous entry point."""
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Shutting down due to keyboard interrupt.")
    except (RuntimeError, OSError, ValueError) as err:
        logger.error("Unhandled exception: %s", err)
        sys.exit(1)


if __name__ == "__main__":
    run()
