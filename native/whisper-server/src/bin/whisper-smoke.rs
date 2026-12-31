//! Run the real Wyoming discovery and transcription path on the GPU runner.
use anyhow::{ensure, Context, Result};
use clap::Parser;
use serde_json::{json, Value};
use std::{
    io::BufReader,
    net::{SocketAddr, TcpStream},
    path::PathBuf,
    time::Duration,
};
use wyoming_wire::Event;

#[derive(Parser)]
struct Args {
    /// Recording of "turn on the living room lamp".
    wav: PathBuf,
    #[arg(long, default_value = "127.0.0.1:15377")]
    address: SocketAddr,
    #[arg(long, default_value = "base.en")]
    model: String,
}

fn connect(address: SocketAddr) -> Result<TcpStream> {
    let limit = Duration::from_secs(30);
    let socket = TcpStream::connect_timeout(&address, limit)?;
    socket.set_read_timeout(Some(limit))?;
    socket.set_write_timeout(Some(limit))?;
    Ok(socket)
}

fn response(socket: TcpStream, kind: &str) -> Result<Value> {
    let event =
        Event::read(&mut BufReader::new(socket))?.context("server closed without a reply")?;
    ensure!(
        event.kind == kind,
        "expected {kind}, got {} {}",
        event.kind,
        event.data
    );
    Ok(event.data)
}

fn send_audio(address: SocketAddr, format: &Value, pcm: &[u8]) -> Result<TcpStream> {
    send_request(address, json!({"language": "en"}), format, pcm)
}

fn send_request(
    address: SocketAddr,
    request: Value,
    format: &Value,
    pcm: &[u8],
) -> Result<TcpStream> {
    let mut socket = connect(address)?;
    Event::new("transcribe", request, vec![]).write(&mut socket)?;
    Event::new("audio-start", format.clone(), vec![]).write(&mut socket)?;
    for chunk in pcm.chunks(4096) {
        Event::new("audio-chunk", format.clone(), chunk.to_vec()).write(&mut socket)?;
    }
    Ok(socket)
}

fn stop(socket: &mut TcpStream) -> Result<()> {
    Event::new("audio-stop", json!({}), vec![]).write(socket)?;
    Ok(())
}

fn transcript(socket: TcpStream) -> Result<String> {
    Ok(response(socket, "transcript")?["text"]
        .as_str()
        .context("missing transcript text")?
        .to_owned())
}

fn is_command(text: &str) -> bool {
    text.trim()
        .trim_end_matches('.')
        .eq_ignore_ascii_case("turn on the living room lamp")
}

/// Check that a timed request returns the spoken command inside the recording.
fn check_timestamps(address: SocketAddr, format: &Value, pcm: &[u8], seconds: f64) -> Result<()> {
    let request = json!({"language": "en", "timestamps": true});
    let mut speech = send_request(address, request, format, pcm)?;
    stop(&mut speech)?;
    let data = response(speech, "transcript")?;
    println!("timestamps {data}");
    ensure!(
        data["text"].as_str().is_some_and(is_command),
        "wrong timed text {data}"
    );
    let segments = data["segments"].as_array().context("missing segments")?;
    ensure!(!segments.is_empty(), "no timed segments");
    let mut previous = 0.0;
    for segment in segments {
        let start = segment["start"].as_f64().context("missing start")?;
        let end = segment["end"].as_f64().context("missing end")?;
        ensure!(
            previous <= start && start < end && end <= seconds + 0.01,
            "bad segment times {segment}"
        );
        previous = end;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut discovery = connect(args.address)?;
    Event::new("describe", json!({}), vec![]).write(&mut discovery)?;
    let info = response(discovery, "info")?;
    let model = &info["asr"][0]["models"][0];
    ensure!(
        model["name"] == args.model && model["installed"] == true,
        "unexpected ASR model {model}"
    );

    // Preserve the original stereo sample rate to exercise the server's PCM conversion.
    let mut reader = hound::WavReader::open(args.wav)?;
    let spec = reader.spec();
    ensure!(
        spec.sample_format == hound::SampleFormat::Int && spec.bits_per_sample == 16,
        "expected PCM16 WAV"
    );
    let format = json!({"rate":spec.sample_rate, "channels":spec.channels, "width":2});
    let mut pcm = Vec::new();
    for sample in reader.samples::<i16>() {
        pcm.extend_from_slice(&sample?.to_le_bytes());
    }
    ensure!(!pcm.is_empty(), "empty recording");
    let mut speech = send_audio(args.address, &format, &pcm)?;
    stop(&mut speech)?;
    let text = transcript(speech)?;
    println!("{} recognized {text:?}", args.model);
    ensure!(is_command(&text), "wrong command {text:?}");

    let frame = f64::from(spec.sample_rate) * f64::from(spec.channels) * 2.0;
    check_timestamps(args.address, &format, &pcm, pcm.len() as f64 / frame)?;

    let mut silence = send_audio(args.address, &format, &vec![0; pcm.len()])?;
    stop(&mut silence)?;
    ensure!(transcript(silence)?.is_empty(), "expected silence");

    // Keep both requests open and submit both before reading either result.
    let mut first = send_audio(args.address, &format, &pcm)?;
    let mut second = send_audio(args.address, &format, &pcm)?;
    stop(&mut first)?;
    stop(&mut second)?;
    let a = transcript(first)?;
    let b = transcript(second)?;
    ensure!(
        a == text && b == text,
        "concurrent results changed: {a:?}, {b:?}"
    );
    println!("Discovery, speech, timestamps, silence and concurrent requests passed.");
    Ok(())
}
