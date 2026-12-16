mod bench;
mod mel;
mod runtime;
mod server;
use anyhow::{ensure, Context, Result};
use clap::Parser;
use runtime::Model;
use std::{path::PathBuf, sync::mpsc, time::Instant};

#[derive(Parser)]
#[command(about = "Serve a verified Whisper TensorRT checkpoint", version)]
struct Args {
    #[arg(long, env = "CHECKPOINT")]
    checkpoint: PathBuf,
    #[arg(long, default_value = "tcp://0.0.0.0:10300")]
    uri: String,
    #[arg(long, env = "LANGUAGE", default_value = "auto")]
    language: String,
    #[arg(long, env = "INITIAL_PROMPT")]
    initial_prompt: Option<String>,
    #[arg(long, env = "MODEL", default_value = "base.en")]
    model: String,
    #[arg(long, default_value_t = 0.6)]
    no_speech_threshold: f64,
    #[arg(long = "silence-threshold", default_value_t = 0.005)]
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
type Job = (server::Request, mpsc::SyncSender<Result<String>>);
fn main() -> Result<()> {
    let args = Args::parse();
    let start = Instant::now();
    ensure!(
        args.no_speech_threshold >= 0.0 && (0.0..=1.0).contains(&args.silence_rms_threshold),
        "invalid threshold"
    );
    if let Some(out) = args.out {
        let mut model = Model::load(&args.checkpoint)?;
        // The parity child matches transcribe() with its no-speech gate disabled.
        return bench::run(
            &args.checkpoint,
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
            let mut model = match Model::load(&args.checkpoint) {
                Ok(model) => model,
                Err(e) => {
                    let _ = ready.send(Err(e));
                    return;
                }
            };
            let languages = if model.tokenizer.eot() == 50256 {
                vec!["en".to_owned()]
            } else {
                model
                    .tokenizer
                    .languages()
                    .iter()
                    .map(|s| s.to_string())
                    .collect()
            };
            if ready.send(Ok(languages)).is_err() {
                return;
            }
            for (req, reply) in rx {
                let _ = reply.send(model.transcribe(
                    &req.audio,
                    &req.language,
                    req.initial_prompt.as_deref(),
                    req.no_speech_threshold,
                ));
            }
        })?;
    let languages = status.recv().context("worker failed at startup")??;
    eprintln!("Loaded in {:?}", start.elapsed());
    let settings = server::Settings {
        model: args.model,
        languages,
        version: env!("CARGO_PKG_VERSION").into(),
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
