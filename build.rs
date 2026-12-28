//! Keeps `libneat_ai_discovery` in memory once it is opened, on Linux (Issue #2662).
//!
//! Deno closes a library when the worker that opened it ends. Rust's standard
//! library leaves clean-up code to run as each thread that used it exits, and
//! that is after the close, so without this flag the thread can jump into code
//! that is no longer there and the whole process dies. The fault has only been
//! seen on Linux, so other targets are left alone.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo::rustc-cdylib-link-arg=-Wl,-z,nodelete");
    }
}
