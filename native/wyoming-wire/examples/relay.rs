//! Round-trip real clients' event streams for cross-language compatibility tests.
use std::io;
use wyoming_wire::Event;

fn main() -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    while let Some(event) = Event::read(&mut input)? {
        event.write(&mut output)?;
    }
    Ok(())
}
