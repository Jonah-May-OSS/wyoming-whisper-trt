//! Blocking I/O for the Wyoming protocol's JSON header, detached data, and payload.
//!
//! A frame may contain a header of up to 64 KiB (including its newline),
//! detached JSON data of up to 1 MiB, and a binary payload of up to 16 MiB.

use std::io::{self, BufRead, Read, Write};

use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde_json::{json, Map, Value};

const WYOMING_VERSION: &str = "1.12.0";
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_DATA_BYTES: usize = 1024 * 1024;
const MAX_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;

/// A Wyoming protocol event.
#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub kind: String,
    /// JSON object containing the event's fields.
    pub data: Value,
    pub payload: Vec<u8>,
}

impl Event {
    /// Constructs an event with JSON object data and an optional binary payload.
    pub fn new(kind: &str, data: Value, payload: Vec<u8>) -> Self {
        Self {
            kind: kind.to_owned(),
            data,
            payload,
        }
    }

    /// Reads one frame, returning None at the end of the stream.
    ///
    /// A partial frame returns [io::ErrorKind::UnexpectedEof]. Invalid JSON,
    /// invalid fields, and frames exceeding the size limits return
    /// [io::ErrorKind::InvalidData].
    pub fn read(reader: &mut impl BufRead) -> io::Result<Option<Self>> {
        let mut header_line = Vec::new();
        reader
            .take((MAX_HEADER_BYTES + 1) as u64)
            .read_until(b'\n', &mut header_line)?;
        if header_line.is_empty() {
            return Ok(None);
        }
        if header_line.len() > MAX_HEADER_BYTES {
            return Err(invalid_data("Wyoming event header exceeds the size limit"));
        }
        if header_line.last() != Some(&b'\n') {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Wyoming event header is missing its terminating newline",
            ));
        }

        let mut header = parse_object(&header_line, "header")?;
        let Some(Value::String(kind)) = header.remove("type") else {
            return Err(invalid_data("Wyoming event type must be a string"));
        };
        let mut data = match header.remove("data") {
            None => Map::new(),
            Some(Value::Object(data)) => data,
            Some(_) => return Err(invalid_data("Wyoming event data must be a JSON object")),
        };
        let data_length = read_length(&header, "data_length", MAX_DATA_BYTES)?;
        let payload_length = read_length(&header, "payload_length", MAX_PAYLOAD_BYTES)?;

        if data_length > 0 {
            let mut detached_data = vec![0; data_length];
            reader.read_exact(&mut detached_data)?;
            data.extend(parse_object(&detached_data, "detached data")?);
        }

        let mut payload = vec![0; payload_length];
        reader.read_exact(&mut payload)?;
        Ok(Some(Self {
            kind,
            data: Value::Object(data),
            payload,
        }))
    }

    /// Writes and flushes one frame, using detached JSON for nonempty event data.
    ///
    /// Invalid data and frames exceeding the size limits return
    /// [io::ErrorKind::InvalidInput] before any bytes are written.
    pub fn write(&self, writer: &mut impl Write) -> io::Result<()> {
        if self.kind.len() > MAX_HEADER_BYTES {
            return Err(invalid_input("Wyoming event header exceeds the size limit"));
        }
        if self.payload.len() > MAX_PAYLOAD_BYTES {
            return Err(invalid_input(
                "Wyoming event payload exceeds the size limit",
            ));
        }
        let data = self
            .data
            .as_object()
            .ok_or_else(|| invalid_input("Wyoming event data must be a JSON object"))?;
        let data_bytes = if data.is_empty() {
            Vec::new()
        } else {
            serialize(&self.data, "detached data", MAX_DATA_BYTES)?
        };

        let mut header = Map::new();
        header.insert("type".to_owned(), json!(self.kind));
        header.insert("version".to_owned(), json!(WYOMING_VERSION));
        if !data_bytes.is_empty() {
            header.insert("data_length".to_owned(), json!(data_bytes.len()));
        }
        if !self.payload.is_empty() {
            header.insert("payload_length".to_owned(), json!(self.payload.len()));
        }
        let header_line = serialize(&Value::Object(header), "header", MAX_HEADER_BYTES - 1)?;

        writer.write_all(&header_line)?;
        writer.write_all(b"\n")?;
        writer.write_all(&data_bytes)?;
        writer.write_all(&self.payload)?;
        writer.flush()
    }
}

fn parse_object(bytes: &[u8], section: &str) -> io::Result<Map<String, Value>> {
    // Both sections are length-bounded by Event::read. Require one UTF-8
    // JSON object and reject ambiguous fields before accepting any lengths.
    let text = std::str::from_utf8(bytes)
        .map_err(|_| invalid_data(format!("invalid UTF-8 in Wyoming event {section}")))?;
    let object = text.trim_matches([' ', '\t', '\r', '\n']);
    if !object.starts_with('{') || !object.ends_with('}') {
        return Err(invalid_data(format!("expected a Wyoming {section} object")));
    }
    let mut parser = serde_json::Deserializer::from_str(object);
    let invalid = |error| invalid_data(format!("invalid Wyoming event {section}: {error}"));
    let fields = parser.deserialize_map(Fields).map_err(invalid)?;
    parser.end().map_err(invalid)?;
    Ok(fields)
}

struct Fields;

impl<'de> Visitor<'de> for Fields {
    type Value = Map<String, Value>;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a Wyoming object with unique fields")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        let mut fields = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if fields.contains_key(&key) {
                return Err(de::Error::custom("duplicate Wyoming field"));
            }
            fields.insert(key, map.next_value::<Value>()?);
        }
        Ok(fields)
    }
}

fn read_length(header: &Map<String, Value>, key: &str, limit: usize) -> io::Result<usize> {
    let length = match header.get(key) {
        None | Some(Value::Null) => return Ok(0),
        Some(value) => value.as_u64().ok_or_else(|| {
            invalid_data(format!("Wyoming event {key} must be a nonnegative integer"))
        })?,
    };
    if length > limit as u64 {
        return Err(invalid_data(format!(
            "Wyoming event {key} exceeds the size limit"
        )));
    }
    Ok(length as usize)
}

fn serialize(value: &Value, section: &str, limit: usize) -> io::Result<Vec<u8>> {
    let mut buffer = BoundedBuffer {
        bytes: Vec::new(),
        limit,
    };
    serde_json::to_writer(&mut buffer, value)
        .map_err(|error| invalid_input(format!("invalid Wyoming event {section}: {error}")))?;
    Ok(buffer.bytes)
}

struct BoundedBuffer {
    bytes: Vec<u8>,
    limit: usize,
}

impl Write for BoundedBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.limit - self.bytes.len() {
            return Err(invalid_input("exceeds the size limit"));
        }
        self.bytes.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn invalid_input(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

#[cfg(test)]
mod tests {
    use std::io::{BufReader, BufWriter, Cursor};

    use super::*;

    #[test]
    fn reads_consecutive_events_written_by_python_1_12_0() {
        // Captured from wyoming.event.write_event in the Wyoming 1.12.0 wheel.
        let wire = b"{\"type\": \"synthesize\", \"version\": \"1.12.0\", \"data_length\": 29}\n\
                     {\"text\": \"caf\xc3\xa9 \xe2\x80\x94 \xf0\x9f\x8e\x99\xef\xb8\x8f\"}\
                     {\"type\": \"audio-chunk\", \"version\": \"1.12.0\", \"data_length\": 42, \
                     \"payload_length\": 4}\n\
                     {\"rate\": 16000, \"width\": 2, \"channels\": 1}\x00\n\xff\x7f\
                     {\"type\": \"describe\", \"version\": \"1.12.0\"}\n";
        let mut reader = BufReader::with_capacity(3, &wire[..]);

        assert_eq!(
            Event::read(&mut reader).unwrap(),
            Some(Event::new(
                "synthesize",
                json!({"text": "café — 🎙️"}),
                vec![]
            ))
        );
        assert_eq!(
            Event::read(&mut reader).unwrap(),
            Some(Event::new(
                "audio-chunk",
                json!({"rate": 16000, "width": 2, "channels": 1}),
                vec![0, b'\n', 255, 127]
            ))
        );
        assert_eq!(
            Event::read(&mut reader).unwrap(),
            Some(Event::new("describe", json!({}), vec![]))
        );
        assert_eq!(Event::read(&mut reader).unwrap(), None);
    }

    #[test]
    fn merges_inline_and_detached_data() {
        let mut wire = &b"{\"type\":\"synthesize\",\"data\":{\"text\":\"old\",\"voice\":{}},\
                          \"data_length\":14,\"payload_length\":0}\n{\"text\":\"new\"}"[..];

        let event = Event::read(&mut wire).unwrap().unwrap();
        assert_eq!(event.data, json!({"text":"new", "voice": {}}));
        assert!(event.payload.is_empty());
        assert!(wire.is_empty());
    }

    #[test]
    fn reads_inline_data_with_absent_lengths() {
        let mut wire = &b"{\"type\":\"transcribe\",\"data\":{\"language\":\"en\"},\
                          \"data_length\":null}\r\n"[..];

        let event = Event::read(&mut wire).unwrap().unwrap();
        assert_eq!(event.data, json!({"language":"en"}));
        assert!(event.payload.is_empty());
    }

    #[test]
    fn writes_lengths_in_bytes_and_flushes() {
        let event = Event::new("test", json!({"text": "é"}), vec![0, b'\n', 255]);
        let mut writer = BufWriter::new(Vec::new());
        event.write(&mut writer).unwrap();
        assert!(writer.buffer().is_empty());

        let mut reader = Cursor::new(writer.get_ref());
        let mut header = String::new();
        reader.read_line(&mut header).unwrap();
        let header: Value = serde_json::from_str(&header).unwrap();
        assert_eq!(
            header,
            json!({
                "type": "test",
                "version": "1.12.0",
                "data_length": "{\"text\":\"é\"}".len(),
                "payload_length": 3,
            })
        );
        assert_eq!(
            &writer.get_ref()[reader.position() as usize..],
            b"{\"text\":\"\xc3\xa9\"}\x00\n\xff"
        );
        assert_eq!(
            Event::read(&mut writer.get_ref().as_slice()).unwrap(),
            Some(event)
        );
    }

    #[test]
    fn omits_empty_sections() {
        let mut wire = Vec::new();
        Event::new("describe", json!({}), vec![])
            .write(&mut wire)
            .unwrap();

        assert_eq!(wire, b"{\"type\":\"describe\",\"version\":\"1.12.0\"}\n");
    }

    #[test]
    fn distinguishes_clean_eof_from_partial_frames() {
        assert_eq!(Event::read(&mut &b""[..]).unwrap(), None);

        let partial_frames: &[&[u8]] = &[
            b"{\"type\":\"info\"}",
            b"{\"type\":\"info\",\"data_length\":4}\n{}",
            b"{\"type\":\"audio-chunk\",\"payload_length\":3}\n\x00\n",
        ];
        for mut wire in partial_frames.iter().copied() {
            assert_eq!(
                Event::read(&mut wire).unwrap_err().kind(),
                io::ErrorKind::UnexpectedEof
            );
        }
    }

    #[test]
    fn rejects_ambiguous_json_sections() {
        for mut wire in [
            &b"{\"type\":\"info\",\"type\":\"describe\"}\n"[..],
            &b"{\"type\":\"info\",\"data_length\":0,\"data_length\":2}\n{}"[..],
            &b"{\"type\":\"info\",\"data_length\":13}\n{\"a\":1,\"a\":2}"[..],
            &b"{\"type\":\"info\"}{}\n"[..],
            &b"{\"type\":\"info\",\"data_length\":4}\n{}{}"[..],
        ] {
            assert_eq!(
                Event::read(&mut wire).unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
        }
    }

    #[test]
    fn rejects_malformed_frames() {
        let malformed_frames: &[&[u8]] = &[
            b"\n",
            b"{\"type\":\"\xff\"}\n",
            b"[]\n",
            b"{}\n",
            b"{\"type\":42}\n",
            b"{\"type\":\"info\",\"data\":[]}\n",
            b"{\"type\":\"info\",\"data_length\":2}\n[]",
            b"{\"type\":\"info\",\"data_length\":2}\n}{",
            b"{\"type\":\"info\",\"data_length\":-1}\n",
            b"{\"type\":\"info\",\"data_length\":true}\n",
            b"{\"type\":\"info\",\"payload_length\":1.5}\n",
            b"{\"type\":\"info\",\"payload_length\":\"1\"}\n",
        ];
        for mut wire in malformed_frames.iter().copied() {
            assert_eq!(
                Event::read(&mut wire).unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
        }
    }

    #[test]
    fn bounds_reads() {
        let oversized_header = vec![b' '; MAX_HEADER_BYTES + 2];
        let mut wire = oversized_header.as_slice();
        assert_eq!(
            Event::read(&mut wire).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(wire, b" ");

        let lengths = [
            ("data_length", MAX_DATA_BYTES + 1),
            ("payload_length", MAX_PAYLOAD_BYTES + 1),
        ];
        for (key, length) in lengths {
            let header = format!("{{\"type\":\"info\",\"{key}\":{length}}}\n");
            assert_eq!(
                Event::read(&mut header.as_bytes()).unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
        }
    }

    #[test]
    fn bounds_writes_before_emitting_bytes() {
        let invalid_events = [
            Event::new("info", json!(null), vec![]),
            Event::new(&"é".repeat(MAX_HEADER_BYTES / 2), json!({}), vec![]),
            Event::new("info", json!({"text": "x".repeat(MAX_DATA_BYTES)}), vec![]),
            Event::new("info", json!({}), vec![0; MAX_PAYLOAD_BYTES + 1]),
        ];
        let mut wire = Vec::new();
        for event in invalid_events {
            assert_eq!(
                event.write(&mut wire).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
            assert!(wire.is_empty());
        }
    }
}
