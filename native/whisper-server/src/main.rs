mod bench;
mod checkpoint;
mod mel;
mod runtime;
mod server;
use anyhow::{ensure, Context, Result};
use checkpoint::{ComputeType, Loaded, Selection};
use clap::Parser;
use std::{path::PathBuf, sync::mpsc, time::Instant};

fn version() -> &'static str {
    include_str!("../../../VERSION").trim()
}

#[derive(Parser)]
#[command(about = "Serve a verified Whisper TensorRT checkpoint", version = version())]
struct Args {
    /// Load this checkpoint instead of resolving a deployment cache.
    #[arg(long, env = "CHECKPOINT")]
    checkpoint: Option<PathBuf>,
    #[arg(long, env = "URI", default_value = "tcp://0.0.0.0:10300")]
    uri: String,
    #[arg(long, env = "LANGUAGE", default_value = "auto")]
    language: String,
    #[arg(long, env = "INITIAL_PROMPT")]
    initial_prompt: Option<String>,
    /// Whisper model name. Defaults to base when resolving a deployment cache.
    #[arg(long, env = "MODEL")]
    model: Option<String>,
    /// Engine cache directory. Defaults to /data.
    #[arg(long, env = "DATA_DIR")]
    data_dir: Vec<PathBuf>,
    /// Engine cache directory override, as in the Python deployment.
    #[arg(long)]
    download_dir: Option<PathBuf>,
    /// Checkpoint precision. Defaults to float16 when resolving a deployment cache.
    #[arg(long, env = "COMPUTE_TYPE", value_enum)]
    compute_type: Option<ComputeType>,
    #[arg(long, env = "DECODER_MODE", default_value = "kv")]
    decoder_mode: String,
    /// Select a checkpoint built with this workspace budget in MiB.
    #[arg(long)]
    max_workspace_mb: Option<u64>,
    /// Graph-free decoding is unavailable.
    #[arg(long)]
    no_cuda_graphs: bool,
    /// Decoding without the prefill engine is unavailable.
    #[arg(long)]
    no_prefill_engine: bool,
    /// Python log format strings are unavailable.
    #[arg(long)]
    log_format: Option<String>,
    /// Log the cache lookup before loading a checkpoint.
    #[arg(long)]
    debug: bool,
    #[arg(long, env = "NO_SPEECH_THRESHOLD", default_value_t = 0.6)]
    no_speech_threshold: f64,
    #[arg(
        long = "silence-threshold",
        env = "SILENCE_THRESHOLD",
        default_value_t = 0.005
    )]
    silence_rms_threshold: f64,
    #[arg(long)]
    streaming: bool,
    #[arg(long,requires="out",num_args=1..)]
    clips: Vec<PathBuf>,
    #[arg(long, default_value_t = 10)]
    runs: usize,
    #[arg(long, requires = "clips")]
    out: Option<PathBuf>,
}
type Job = (
    server::Request,
    mpsc::SyncSender<Result<server::Transcript>>,
);
fn main() -> Result<()> {
    let args = Args::parse();
    let start = Instant::now();
    ensure!(
        args.no_speech_threshold >= 0.0 && (0.0..=1.0).contains(&args.silence_rms_threshold),
        "invalid threshold"
    );
    ensure!(
        args.decoder_mode != "simple",
        "--decoder-mode simple requires decoding without the prefill engine; use --decoder-mode kv"
    );
    ensure!(
        args.decoder_mode == "kv",
        "unsupported --decoder-mode {:?}; use kv",
        args.decoder_mode
    );
    ensure!(!args.no_cuda_graphs, "--no-cuda-graphs is unsupported");
    ensure!(
        !args.no_prefill_engine,
        "--no-prefill-engine is unsupported"
    );
    ensure!(args.log_format.is_none(), "--log-format is unsupported");
    let selection = Selection {
        checkpoint: args.checkpoint,
        directory: args
            .download_dir
            .or_else(|| args.data_dir.into_iter().next())
            .unwrap_or_else(|| PathBuf::from("/data")),
        model: args.model.map(|name| name.to_lowercase()),
        compute_type: args.compute_type,
        workspace_mb: args.max_workspace_mb,
        debug: args.debug,
    };
    selection.validate()?;
    if let Some(out) = args.out {
        let Loaded {
            mut model, path, ..
        } = selection.load()?;
        // The parity child matches transcribe() with its no-speech gate disabled.
        return bench::run(
            &path,
            start.elapsed().as_secs_f64(),
            &args.clips,
            args.runs,
            &out,
            |audio| {
                model.transcribe(
                    audio,
                    &args.language,
                    args.initial_prompt.as_deref(),
                    f64::INFINITY,
                )
            },
        );
    }
    let (jobs, rx) = mpsc::sync_channel::<Job>(8);
    let (ready, status) = mpsc::sync_channel(1);
    std::thread::Builder::new()
        .name("inference".into())
        .spawn(move || {
            let Loaded {
                mut model, name, ..
            } = match selection.load() {
                Ok(loaded) => loaded,
                Err(e) => {
                    let _ = ready.send(Err(e));
                    return;
                }
            };
            let languages = if model.tokenizer.is_english_only() {
                vec!["en".to_owned()]
            } else {
                model
                    .tokenizer
                    .languages()
                    .iter()
                    .map(|s| s.to_string())
                    .collect()
            };
            if ready.send(Ok((name, languages))).is_err() {
                return;
            }
            for (req, reply) in rx {
                let result = if req.timestamps {
                    model
                        .transcribe_timed(&req.audio, &req.language, req.no_speech_threshold)
                        .map(|(language, text, segments)| server::Transcript {
                            text,
                            timed: Some(server::Timed { language, segments }),
                        })
                } else {
                    model
                        .transcribe(
                            &req.audio,
                            &req.language,
                            req.initial_prompt.as_deref(),
                            req.no_speech_threshold,
                        )
                        .map(Into::into)
                };
                let _ = reply.send(result);
            }
        })?;
    let (model, languages) = status.recv().context("worker failed at startup")??;
    eprintln!("Loaded in {:?}", start.elapsed());
    let settings = server::Settings {
        model,
        languages,
        version: version().into(),
        streaming: args.streaming,
        language: args.language,
        initial_prompt: args.initial_prompt,
        no_speech_threshold: args.no_speech_threshold,
        silence_rms_threshold: args.silence_rms_threshold,
    };
    server::serve(&args.uri, settings, move |req| {
        let (tx, reply) = mpsc::sync_channel(1);
        jobs.send((req, tx))
            .map_err(|_| anyhow::anyhow!("worker stopped"))?;
        reply.recv().context("worker stopped")?
    })
}
