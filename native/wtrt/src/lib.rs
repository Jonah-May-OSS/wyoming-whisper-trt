//! Read the version 1 checkpoints produced by `whisper_trt.ckpt`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Cursor};
use std::ops::Range;
use std::path::Path;

use memmap2::{Mmap, MmapOptions};
use serde::de::{self, value::MapAccessDeserializer, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};
use zip::{CompressionMethod, ZipArchive};

pub const FORMAT: &str = "whisper-trt-checkpoint";
pub const FORMAT_VERSION: u64 = 1;
const MANIFEST_NAME: &str = "manifest.json";
const MAX_MANIFEST_BYTES: u64 = 1 << 20;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("checkpoint file: {0}")]
    Io(#[from] io::Error),
    #[error("invalid checkpoint ZIP: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error(
        "legacy torch.save checkpoint; convert with the 1.5.0 checkpoint tool before upgrading"
    )]
    LegacyCheckpoint,
    #[error("invalid manifest.json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unexpected checkpoint format {0:?}")]
    UnsupportedFormat(String),
    #[error(
        "unsupported checkpoint format version {0} (reader supports version {FORMAT_VERSION})"
    )]
    UnsupportedVersion(u64),
    #[error("invalid manifest.json: {0}")]
    Manifest(String),
    #[error("missing ZIP member {0:?}")]
    MissingMember(String),
    #[error("invalid ZIP member {member:?}: {reason}")]
    InvalidMember {
        member: String,
        reason: &'static str,
    },
    #[error("engine {name:?}: manifest size {expected} differs from ZIP size {actual}")]
    EngineSize {
        name: String,
        expected: u64,
        actual: u64,
    },
    #[error("corrupt ZIP member {member:?}: CRC32 {actual:08x}, expected {expected:08x}")]
    Checksum {
        member: String,
        expected: u32,
        actual: u32,
    },
    #[error("unknown {kind} {name:?}")]
    UnknownName { kind: &'static str, name: String },
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Manifest {
    pub format: String,
    pub format_version: u64,
    pub meta: Map<String, Value>,
    #[serde(deserialize_with = "unique_entries")]
    pub engines: BTreeMap<String, EngineInfo>,
    #[serde(deserialize_with = "unique_entries")]
    pub arrays: BTreeMap<String, ArrayInfo>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct EngineInfo {
    pub file: String,
    pub size: u64,
    pub input_names: Vec<String>,
    pub output_names: Vec<String>,
    #[serde(default, deserialize_with = "optional_object")]
    pub input_flattener: Option<FlattenerInfo>,
    #[serde(default, deserialize_with = "optional_object")]
    pub output_flattener: Option<FlattenerInfo>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct FlattenerInfo {
    /// Schema in checkpoint JSON form, including the tuple and dict wrappers.
    pub schema: Value,
    pub size: u64,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct ArrayInfo {
    pub file: String,
    pub dtype: String,
    pub shape: Vec<u64>,
}

#[derive(Debug)]
struct Member {
    data: Range<usize>,
    crc32: u32,
}

enum Backing<'a> {
    Bytes(&'a [u8]),
    Mapped(Mmap),
}

impl Backing<'_> {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Backing::Bytes(bytes) => bytes,
            Backing::Mapped(map) => map,
        }
    }
}

/// A parsed checkpoint whose plans and arrays borrow directly from the archive.
pub struct Checkpoint<'a> {
    backing: Backing<'a>,
    manifest: Manifest,
    engines: BTreeMap<String, Member>,
    arrays: BTreeMap<String, Member>,
}

impl std::fmt::Debug for Checkpoint<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Checkpoint")
            .field("manifest", &self.manifest)
            .finish_non_exhaustive()
    }
}

impl Checkpoint<'static> {
    /// Open a file and keep a read-only memory map of it.
    ///
    /// # Safety
    /// No process may modify or truncate the underlying file while the returned
    /// checkpoint lives. Publishing a replacement by renaming a new file over
    /// the path leaves the original file's mapped contents intact.
    pub unsafe fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        let file = File::open(path)?;
        // SAFETY: The caller guarantees the mapped file remains immutable.
        let map = unsafe { MmapOptions::new().map(&file)? };
        Self::parse(Backing::Mapped(map))
    }
}

impl<'a> Checkpoint<'a> {
    /// Read a checkpoint from an existing immutable buffer.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, Error> {
        Self::parse(Backing::Bytes(bytes))
    }

    fn parse(backing: Backing<'a>) -> Result<Self, Error> {
        let bytes = backing.as_bytes();
        let mut zip = ZipArchive::new(Cursor::new(bytes))?;
        if zip.central_directory_start() > bytes.len() as u64 {
            return Err(Error::Zip(zip::result::ZipError::InvalidArchive(
                "central directory is outside the archive".into(),
            )));
        }
        if zip.index_for_name_raw(MANIFEST_NAME.as_bytes()).is_none()
            && zip
                .file_names_raw()
                .any(|name| name == b"data.pkl" || name.ends_with(b"/data.pkl"))
        {
            return Err(Error::LegacyCheckpoint);
        }
        // This also checks duplicate member names, ZIP64 local headers, and
        // payload ranges overlapping other entries or the central directory.
        zip.validate_header_consistency()?;

        let manifest_member = stored_member(&mut zip, MANIFEST_NAME)?;
        if manifest_member.data.len() as u64 > MAX_MANIFEST_BYTES {
            return Err(invalid_member(
                MANIFEST_NAME,
                "manifest must be at most 1 MiB",
            ));
        }
        let Object(manifest): Object<Manifest> =
            serde_json::from_slice(checked_bytes(bytes, MANIFEST_NAME, &manifest_member)?)?;
        if manifest.format != FORMAT {
            return Err(Error::UnsupportedFormat(manifest.format));
        }
        if manifest.format_version != FORMAT_VERSION {
            return Err(Error::UnsupportedVersion(manifest.format_version));
        }

        let mut engines = BTreeMap::new();
        for (name, info) in &manifest.engines {
            validate_name(name, &info.file, "engines", "engine")?;
            for flattener in [&info.input_flattener, &info.output_flattener]
                .into_iter()
                .flatten()
            {
                if !valid_schema(&flattener.schema) {
                    return Err(Error::Manifest(format!(
                        "engine {name:?} has an invalid flattener schema"
                    )));
                }
            }
            let member = stored_member(&mut zip, &info.file)?;
            let actual = member.data.len() as u64;
            if info.size != actual {
                return Err(Error::EngineSize {
                    name: name.clone(),
                    expected: info.size,
                    actual,
                });
            }
            engines.insert(name.clone(), member);
        }

        let mut arrays = BTreeMap::new();
        for (name, info) in &manifest.arrays {
            validate_name(name, &info.file, "arrays", "npy")?;
            arrays.insert(name.clone(), stored_member(&mut zip, &info.file)?);
        }

        Ok(Self {
            backing,
            manifest,
            engines,
            arrays,
        })
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Verify the plan's ZIP CRC32 and borrow the raw serialized bytes.
    pub fn engine_bytes(&self, name: &str) -> Result<&[u8], Error> {
        let member = self.engines.get(name).ok_or_else(|| Error::UnknownName {
            kind: "engine",
            name: name.to_owned(),
        })?;
        checked_bytes(
            self.backing.as_bytes(),
            &self.manifest.engines[name].file,
            member,
        )
    }

    /// Verify the array's ZIP CRC32 and borrow the complete `.npy` member.
    pub fn array_bytes(&self, name: &str) -> Result<&[u8], Error> {
        let member = self.arrays.get(name).ok_or_else(|| Error::UnknownName {
            kind: "array",
            name: name.to_owned(),
        })?;
        checked_bytes(
            self.backing.as_bytes(),
            &self.manifest.arrays[name].file,
            member,
        )
    }

    /// Verify ZIP payload CRC32s for all engines and arrays in the manifest.
    pub fn verify_all(&self) -> Result<(), Error> {
        for name in self.engines.keys() {
            self.engine_bytes(name)?;
        }
        for name in self.arrays.keys() {
            self.array_bytes(name)?;
        }
        Ok(())
    }
}

// Serde's derived struct deserializer accepts positional sequences. The
// checkpoint format requires JSON objects for the manifest and its entries.
struct Object<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor<T>(std::marker::PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for ObjectVisitor<T> {
            type Value = Object<T>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                T::deserialize(MapAccessDeserializer::new(map)).map(Object)
            }
        }

        deserializer.deserialize_map(ObjectVisitor(std::marker::PhantomData))
    }
}

fn optional_object<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Ok(Option::<Object<T>>::deserialize(deserializer)?.map(|Object(value)| value))
}

fn unique_entries<'de, D, T>(deserializer: D) -> Result<BTreeMap<String, T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct Entries<T>(std::marker::PhantomData<T>);

    impl<'de, T: Deserialize<'de>> Visitor<'de> for Entries<T> {
        type Value = BTreeMap<String, T>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an object with unique member names")
        }

        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
            let mut entries = BTreeMap::new();
            while let Some((name, Object(value))) = map.next_entry::<String, Object<T>>()? {
                match entries.entry(name) {
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        entry.insert(value);
                    }
                    std::collections::btree_map::Entry::Occupied(entry) => {
                        return Err(de::Error::custom(format_args!(
                            "duplicate name {:?}",
                            entry.key()
                        )));
                    }
                }
            }
            Ok(entries)
        }
    }

    deserializer.deserialize_map(Entries(std::marker::PhantomData))
}

fn validate_name(name: &str, file: &str, directory: &str, extension: &str) -> Result<(), Error> {
    if name.is_empty()
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-'))
    {
        return Err(Error::Manifest(format!(
            "invalid {directory} name {name:?}"
        )));
    }
    let expected = format!("{directory}/{name}.{extension}");
    if file != expected {
        return Err(Error::Manifest(format!(
            "{directory} entry {name:?}: expected member {expected:?}, got {file:?}"
        )));
    }
    Ok(())
}

fn valid_schema(schema: &Value) -> bool {
    match schema {
        Value::Null => true,
        Value::Number(number) => number.is_i64() || number.is_u64(),
        Value::Array(items) => items.iter().all(valid_schema),
        Value::Object(object) if object.len() == 1 => {
            if let Some(Value::Array(items)) = object.get("tuple") {
                items.iter().all(valid_schema)
            } else if let Some(Value::Object(items)) = object.get("dict") {
                items.values().all(valid_schema)
            } else {
                false
            }
        }
        _ => false,
    }
}

fn stored_member(zip: &mut ZipArchive<Cursor<&[u8]>>, name: &str) -> Result<Member, Error> {
    let data_end = zip.central_directory_start();
    let index = zip
        .index_for_name_raw(name.as_bytes())
        .ok_or_else(|| Error::MissingMember(name.to_owned()))?;
    let file = zip.by_index_raw(index)?;
    if file.compression() != CompressionMethod::Stored || file.encrypted() || !file.is_file() {
        return Err(invalid_member(
            name,
            "expected an uncompressed, unencrypted file",
        ));
    }
    if file.size() != file.compressed_size() {
        return Err(invalid_member(name, "stored and uncompressed sizes differ"));
    }
    let start = file
        .data_start()
        .ok_or_else(|| invalid_member(name, "missing payload offset"))?;
    let end = start
        .checked_add(file.size())
        .filter(|end| *end <= data_end)
        .ok_or_else(|| invalid_member(name, "payload extends beyond the ZIP data area"))?;
    // `data_end` is bounded by the slice length, so both offsets fit usize.
    Ok(Member {
        data: start as usize..end as usize,
        crc32: file.crc32(),
    })
}

fn invalid_member(name: &str, reason: &'static str) -> Error {
    Error::InvalidMember {
        member: name.to_owned(),
        reason,
    }
}

fn checked_bytes<'a>(bytes: &'a [u8], name: &str, member: &Member) -> Result<&'a [u8], Error> {
    let data = &bytes[member.data.clone()];
    let actual = crc32fast::hash(data);
    if actual != member.crc32 {
        return Err(Error::Checksum {
            member: name.to_owned(),
            expected: member.crc32,
            actual,
        });
    }
    Ok(data)
}
