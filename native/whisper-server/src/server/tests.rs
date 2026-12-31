use super::*;
use std::io::Cursor;

fn settings() -> Settings {
    Settings {
        model: "base".into(),
        languages: vec!["en".into(), "fr".into()],
        version: "2.0.0".into(),
        streaming: false,
        language: "auto".into(),
        initial_prompt: Some("Names".into()),
        no_speech_threshold: 0.6,
        silence_rms_threshold: 0.005,
    }
}

fn chunk(rate: u32, width: u8, channels: u16, bytes: &[u8]) -> Event {
    Event::new(
        "audio-chunk",
        json!({"rate":rate,"width":width,"channels":channels}),
        bytes.to_vec(),
    )
}

fn stop() -> Event {
    event("audio-stop", json!({}))
}

fn exchange(
    server: &Server<impl Fn(Request) -> Result<Transcript>>,
    events: &[Event],
) -> Vec<Event> {
    let mut input = vec![];
    for frame in events {
        frame.write(&mut input).unwrap();
    }
    let mut output = vec![];
    server.connection(Cursor::new(input), &mut output).unwrap();
    let mut cursor = Cursor::new(output);
    let mut result = vec![];
    while let Some(reply) = Event::read(&mut cursor).unwrap() {
        result.push(reply);
    }
    result
}

#[test]
fn streaming_discovery_language_reset_and_prompt_per_connection() {
    let server = Server::new(
        Settings {
            streaming: true,
            ..settings()
        },
        |request| {
            assert_eq!(request.audio, [0.5, -0.5]);
            assert_eq!(request.initial_prompt.as_deref(), Some("Names"));
            assert_eq!(request.no_speech_threshold, 0.6);
            assert!(!request.timestamps);
            Ok(format!(" {}! \n", request.language).into())
        },
    );
    for language in ["fr", "auto"] {
        let mut request = vec![event("describe", json!({}))];
        if language != "auto" {
            request.push(event("transcribe", json!({"language":language})));
        }
        request.extend([
            chunk(16000, 1, 1, &[0]),
            event("audio-start", json!({})),
            chunk(16000, 2, 1, &[0, 64, 0]),
            chunk(16000, 2, 1, &[192]),
            stop(),
            event("describe", json!({})),
        ]);
        let response = exchange(&server, &request);
        assert_eq!(response[0].kind, "info");
        let asr = &response[0].data["asr"][0];
        assert_eq!(asr["name"], "whisper-trt");
        assert_eq!(asr["supports_transcript_streaming"], true);
        assert_eq!(asr["models"][0]["languages"], json!(["en", "fr"]));
        let text = json!({"text":format!("{language}!")});
        assert_eq!(
            response[1..],
            [
                event("transcript-start", json!({"language":language})),
                event("transcript-chunk", text.clone()),
                event("transcript", text),
                event("transcript-stop", json!({}))
            ]
        );
    }
}

#[test]
fn worker_failure_is_not_a_voice_command() {
    let server = Server::new(settings(), |_| bail!("no execution context"));
    let response = exchange(&server, &[chunk(16000, 1, 1, &[255]), stop()]);
    assert_eq!(
        response,
        [
            event(
                "error",
                json!({"code":"RuntimeError","text":"no execution context"})
            ),
            event("transcript", json!({"text":""}))
        ]
    );
}

#[test]
fn quiet_utterance_bypasses_gpu_without_an_empty_stream_chunk() {
    let server = Server::new(
        Settings {
            streaming: true,
            ..settings()
        },
        |_| panic!("GPU called for silence"),
    );
    assert!(exchange(&server, &[stop()]).is_empty());
    let response = exchange(&server, &[chunk(16000, 2, 1, &[1, 0, 2, 0]), stop()]);
    assert_eq!(
        response,
        [
            event("transcript-start", json!({"language":"auto"})),
            event("transcript", json!({"text":""})),
            event("transcript-stop", json!({}))
        ]
    );
    let server = Server::new(
        Settings {
            silence_rms_threshold: 0.0,
            ..settings()
        },
        |_| Ok("enabled".to_owned().into()),
    );
    assert_eq!(
        exchange(&server, &[chunk(16000, 2, 1, &[0, 0]), stop()]),
        [event("transcript", json!({"text":"enabled"}))]
    );
}

#[test]
fn timestamps_are_opt_in_and_extend_the_final_transcript() {
    let server = Server::new(settings(), |request| {
        if !request.timestamps {
            return Ok("Hi there.".to_owned().into());
        }
        let segment = |start, end, text: &str| Segment {
            start,
            end,
            text: text.into(),
        };
        Ok(Transcript {
            text: "Hi there.".into(),
            timed: Some(Timed {
                language: "en".into(),
                segments: vec![segment(0.0, 0.5, "Hi"), segment(0.62, 1.2, "there.")],
            }),
        })
    });
    let ask = |data| {
        let loud = chunk(16000, 1, 1, &[255]);
        exchange(&server, &[event("transcribe", data), loud, stop()])
    };
    let plain = [event("transcript", json!({"text":"Hi there."}))];
    assert_eq!(ask(json!({"language":"en"})), plain);
    assert_eq!(ask(json!({"timestamps":false})), plain);
    assert_eq!(
        ask(json!({"timestamps":true})),
        [event(
            "transcript",
            json!({"text":"Hi there.", "language":"en", "segments":[
                {"start":0.0, "end":0.5, "text":"Hi"},
                {"start":0.62, "end":1.2, "text":"there."}
            ]})
        )]
    );
    // Silence still reports that the server understood the request.
    assert_eq!(
        exchange(
            &server,
            &[
                event("transcribe", json!({"timestamps":true})),
                chunk(16000, 1, 1, &[128]),
                stop()
            ]
        ),
        [event(
            "transcript",
            json!({"text":"", "language":"auto", "segments":[]})
        )]
    );
}

#[test]
fn silence_reports_the_language_the_model_would_use() {
    for (languages, hint, expected) in [
        (vec!["en", "fr"], "French", "fr"),
        (vec!["en", "fr"], "AUTO", "auto"),
        (vec!["en"], "fr", "en"),
        (vec!["en"], "auto", "en"),
    ] {
        let server = Server::new(
            Settings {
                languages: languages.into_iter().map(Into::into).collect(),
                ..settings()
            },
            |_| panic!("GPU called for silence"),
        );
        let request = json!({"language":hint, "timestamps":true});
        let silence = chunk(16000, 1, 1, &[128]);
        assert_eq!(
            exchange(&server, &[event("transcribe", request), silence, stop()]),
            [event(
                "transcript",
                json!({"text":"", "language":expected, "segments":[]})
            )]
        );
    }
}

#[test]
fn pcm_widths_and_split_stereo_frames() {
    for (width, pcm) in [
        (1, vec![0, 128, 192]),
        (2, vec![0, 128, 0, 0, 0, 64]),
        (3, vec![0, 0, 128, 0, 0, 0, 0, 0, 64]),
        (4, vec![0, 0, 0, 128, 0, 0, 0, 0, 0, 0, 0, 64]),
    ] {
        let mut audio = Audio::default();
        for b in pcm {
            audio.push(&chunk(16000, width, 1, &[b])).unwrap();
        }
        assert_eq!(audio.finish().unwrap().unwrap(), [-1.0, 0.0, 0.5]);
    }
    let mut audio = Audio::default();
    audio.push(&chunk(8000, 1, 2, &[0, 128, 128])).unwrap();
    audio.push(&chunk(8000, 1, 2, &[192])).unwrap();
    assert_eq!(audio.finish().unwrap().unwrap(), [-0.5, -0.25, 0.0, 0.25]);
}

#[test]
fn resampling_preserves_endpoints_and_rounds_to_even() {
    let mut audio = Audio::default();
    audio.push(&chunk(32000, 1, 1, &[0, 1, 2, 3, 192])).unwrap();
    assert_eq!(audio.finish().unwrap().unwrap(), [-1.0, 0.5]);
    let mut audio = Audio::default();
    audio
        .push(&chunk(44100, 2, 2, &vec![0; 44100 * 4]))
        .unwrap();
    assert_eq!(audio.finish().unwrap().unwrap().len(), 16000);
}

#[test]
fn only_one_window_is_retained() {
    let mut audio = Audio::default();
    audio.push(&chunk(16000, 1, 1, &vec![128; 480000])).unwrap();
    audio.push(&chunk(16000, 1, 1, &[255])).unwrap();
    assert_eq!(audio.finish().unwrap().unwrap(), vec![0.0; 480000]);
}

#[test]
fn malformed_audio_returns_a_protocol_error() {
    let server = Server::new(settings(), |_| panic!("GPU called with invalid audio"));
    for bad in [
        vec![chunk(0, 2, 1, &[])],
        vec![chunk(16000, 5, 2, &[])],
        vec![chunk(16000, 2, 1, &[0]), stop()],
        vec![chunk(16000, 2, 1, &[0, 0]), chunk(16000, 1, 1, &[0])],
    ] {
        let response = exchange(&server, &bad);
        assert_eq!(response.len(), 1);
        assert_eq!(response[0].kind, "error");
        assert_eq!(response[0].data["code"], "ValueError");
    }
}
