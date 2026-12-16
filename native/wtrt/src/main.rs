use std::env;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;

use wtrt::Checkpoint;

fn print_info(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    // SAFETY: Checkpoint artifacts are published by renaming completed files
    // and the CLI's usage requires that the inspected file stay immutable.
    let checkpoint = unsafe { Checkpoint::open(path)? };
    checkpoint.verify_all()?;
    let mut stdout = io::stdout().lock();
    serde_json::to_writer_pretty(&mut stdout, checkpoint.manifest())?;
    writeln!(stdout)?;
    stdout.flush()?;
    Ok(())
}

fn main() -> ExitCode {
    const USAGE: &str = "Usage: wtrt info <checkpoint.wtrt>\nThe checkpoint file must remain unchanged during inspection.";
    let mut args = env::args_os().skip(1);
    match (args.next(), args.next(), args.next()) {
        (Some(help), None, None) if help == "--help" || help == "-h" => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        (Some(command), Some(path), None) if command == "info" => {
            let path = Path::new(&path);
            match print_info(path) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("wtrt: {}: {err}", path.display());
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
