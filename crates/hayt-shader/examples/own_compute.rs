//! Writes the envelope of a compute program of our own to standard output, for `tools/tests/own-compute.sh`:
//! `own_compute <program hash> [plain-edges] [typed-one]`.

use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let asked = |what: &str| args.iter().skip(2).any(|a| a == what);
    let (plain, one) = (asked("plain-edges"), asked("typed-one"));
    let Some(bytes) = args.get(1).and_then(|hash| hayt_shader::own_compute::payload(hash, plain, one)) else {
        let known: Vec<&str> = hayt_shader::own_compute::hashes().collect();
        eprintln!("usage: own_compute <{}> [plain-edges] [typed-one]", known.join("|"));
        std::process::exit(2);
    };
    std::io::stdout().write_all(&bytes).expect("write");
}
