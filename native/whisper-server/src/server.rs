//! A connection carries discovery requests and at most one ASR utterance.
//! The caller owns inference and serializes access to the GPU worker.

mod audio;

use anyhow::{Context, Result, bail};
use audio::Audio;
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, BufReader, BufWriter, Read, Write},
    net::TcpListener,
    sync::Arc,
    thread,
    time::Duration,
};
use whisper_text::Segment;
use wyoming_wire::Event;

pub struct Settings {
    pub model: String,
    pub languages: Vec<String>,
    pub version: String,
    pub streaming: bool,
    pub language: String,
    pub initial_prompt: Option<String>,
    pub no_speech_threshold: f64,
    pub silence_rms_threshold: f64,
}

pub struct Request {
    /// Normalized, mono, 16 kHz PCM, up to one Whisper window.
    pub audio: Vec<f32>,
    pub language: String,
    pub initial_prompt: Option<String>,
    pub no_speech_threshold: f64,
    /// Return segment times and the language along with the text.
    pub timestamps: bool,
}

#[derive(Default)]
pub struct Transcript {
    pub text: String,
    /// Present for requests with timestamps.
    pub timed: Option<Timed>,
}

pub struct Timed {
    pub language: String,
    pub segments: Vec<Segment>,
}

impl From<String> for Transcript {
    fn from(text: String) -> Self {
        Self { text, timed: None }
    }
}

fn event(kind: &str, data: Value) -> Event {
    Event::new(kind, data, vec![])
}

fn discovery(config: &Settings) -> Event {
    event(
        "info",
        json!({
            "tts": [], "handle": [], "intent": [], "wake": [], "mic": [], "snd": [],
            "asr": [{
                "name": "whisper-trt", "description": "OpenAI Whisper with TensorRT",
                "attribution": {"name": "NVIDIA-AI-IOT","url": "https://github.com/NVIDIA-AI-IOT/whisper_trt"},
                "installed": true, "version": config.version,
                "supports_transcript_streaming": config.streaming,
                "supports_timestamps": true,
                "requires_external_vad": true, "prefers_auto_gain_enabled": true,
                "prefers_noise_reduction_enabled": true,
                "models": [{
                    "name": config.model, "description": config.model,
                    "attribution": {"name":"OpenAI", "url":"https://huggingface.co/OpenAI"},
                    "installed":true, "languages":config.languages, "version":config.version
                }]
            }]
        }),
    )
}

fn transcript(
    writer: &mut impl Write,
    streaming: bool,
    language: &str,
    result: &Transcript,
) -> io::Result<()> {
    let text = result.text.trim();
    if streaming {
        event("transcript-start", json!({"language":language})).write(writer)?;
        if !text.is_empty() {
            event("transcript-chunk", json!({"text":text})).write(writer)?;
        }
    }
    // Home Assistant still waits for this event in streaming mode.
    let mut data = json!({"text":text});
    if let Some(timed) = &result.timed {
        data["language"] = json!(timed.language);
        data["segments"] = timed
            .segments
            .iter()
            .map(|s| json!({"start":s.start,"end":s.end,"text":s.text}))
            .collect();
    }
    event("transcript", data).write(writer)?;
    if streaming {
        event("transcript-stop", json!({})).write(writer)?;
    }
    Ok(())
}

struct Server<F> {
    config: Settings,
    info: Event,
    transcribe: F,
}

impl<F: Fn(Request) -> Result<Transcript>> Server<F> {
    fn new(config: Settings, transcribe: F) -> Self {
        let info = discovery(&config);
        Self {
            config,
            info,
            transcribe,
        }
    }

    /// The language of audio the model never heard.
    fn reported_language(&self, hint: &str) -> String {
        match self.config.languages.as_slice() {
            // English-only checkpoints ignore the hint.
            [only] => only.clone(),
            _ => whisper_text::language_code(hint),
        }
    }

    fn connection(&self, mut reader: impl BufRead, mut writer: impl Write) -> Result<()> {
        let config = &self.config;
        let mut language = config.language.clone();
        let mut timestamps = false;
        let mut audio = Audio::default();
        while let Some(frame) = Event::read(&mut reader)? {
            match frame.kind.as_str() {
                "describe" => self.info.write(&mut writer)?,
                "transcribe" => {
                    if let Some(code) = frame.data["language"].as_str().filter(|s| !s.is_empty()) {
                        language = code.to_owned();
                    }
                    timestamps = frame.data["timestamps"] == true;
                }
                "audio-start" => audio = Audio::default(),
                "audio-chunk" => {
                    if let Err(e) = audio.push(&frame) {
                        event("error", json!({"code":"ValueError","text":e.to_string()}))
                            .write(&mut writer)?;
                        break;
                    }
                }
                "audio-stop" => {
                    let samples = match audio.finish() {
                        Ok(Some(samples)) => samples,
                        Ok(None) => break,
                        Err(e) => {
                            event("error", json!({"code":"ValueError","text":e.to_string()}))
                                .write(&mut writer)?;
                            break;
                        }
                    };
                    let result = if config.silence_rms_threshold > 0.0
                        && audio::rms(&samples) < config.silence_rms_threshold
                    {
                        Ok(Transcript {
                            text: String::new(),
                            timed: timestamps.then(|| Timed {
                                language: self.reported_language(&language),
                                segments: vec![],
                            }),
                        })
                    } else {
                        (self.transcribe)(Request {
                            audio: samples,
                            language: language.clone(),
                            initial_prompt: config.initial_prompt.clone(),
                            no_speech_threshold: config.no_speech_threshold,
                            timestamps,
                        })
                    };
                    let result = match result {
                        Ok(result) => result,
                        Err(e) => {
                            // Never let a diagnostic become a recognized voice command.
                            event(
                                "error",
                                json!({"code":"RuntimeError","text":format!("{e:#}")}),
                            )
                            .write(&mut writer)?;
                            Transcript::default()
                        }
                    };
                    transcript(&mut writer, config.streaming, &language, &result)?;
                    break;
                }
                _ => {}
            }
        }
        Ok(())
    }
}

pub fn serve(
    uri: &str,
    settings: Settings,
    transcribe: impl Fn(Request) -> Result<Transcript> + Send + Sync + 'static,
) -> Result<()> {
    let server = Arc::new(Server::new(settings, transcribe));
    if uri == "stdio://" {
        return server.connection(io::stdin().lock(), io::stdout().lock());
    }
    if let Some(addr) = uri.strip_prefix("tcp://") {
        let listener =
            TcpListener::bind(addr.trim_end_matches('/')).with_context(|| format!("bind {uri}"))?;
        eprintln!("Server initialized and listening on {uri}.");
        return listen(server, listener.incoming(), |socket| {
            socket.set_nodelay(true)?;
            socket.set_write_timeout(Some(Duration::from_secs(30)))?;
            Ok((socket.try_clone()?, socket))
        });
    }
    #[cfg(unix)]
    if let Some(path) = uri.strip_prefix("unix://") {
        use std::os::unix::{
            fs::FileTypeExt,
            net::{UnixListener, UnixStream},
        };
        let listener = match UnixListener::bind(path) {
            Err(e)
                if e.kind() == io::ErrorKind::AddrInUse
                    && std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_socket())
                    && UnixStream::connect(path)
                        .is_err_and(|e| e.kind() == io::ErrorKind::ConnectionRefused) =>
            {
                std::fs::remove_file(path).and_then(|()| UnixListener::bind(path))
            }
            other => other,
        }
        .with_context(|| format!("bind {uri}"))?;
        eprintln!("Server initialized and listening on {uri}.");
        return listen(server, listener.incoming(), |socket| {
            socket.set_write_timeout(Some(Duration::from_secs(30)))?;
            Ok((socket.try_clone()?, socket))
        });
    }
    bail!("unsupported Wyoming server URI: {uri}")
}

fn listen<F, S, R, W>(
    server: Arc<Server<F>>,
    incoming: impl Iterator<Item = io::Result<S>>,
    split: impl Fn(S) -> io::Result<(R, W)>,
) -> Result<()>
where
    F: Fn(Request) -> Result<Transcript> + Send + Sync + 'static,
    R: Read + Send + 'static,
    W: Write + Send + 'static,
{
    for socket in incoming {
        let (reader, writer) = match socket.and_then(&split) {
            Ok(parts) => parts,
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::Interrupted
                        | io::ErrorKind::ConnectionAborted
                        | io::ErrorKind::ConnectionReset
                ) =>
            {
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        let server = Arc::clone(&server);
        thread::Builder::new()
            .name("wyoming".to_owned())
            .spawn(move || {
                if let Err(e) = server.connection(BufReader::new(reader), BufWriter::new(writer)) {
                    eprintln!("Wyoming connection failed: {e:#}");
                }
            })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
