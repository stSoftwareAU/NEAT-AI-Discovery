//! Issue #2662: the cdylib must stay mapped after the worker that opened it closes it.
//!
//! Rust leaves thread-local clean-up to run as a thread exits, which is after the
//! close, so an unmapped library can crash the process. Linux-only: `build.rs`
//! passes `-z nodelete` only there, and `/proc/self/maps` is Linux's.

#![cfg(target_os = "linux")]

use std::ffi::{CStr, CString};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

const LIBRARY: &str = "libneat_ai_discovery.so";

/// Whether `/proc/self/maps` lists a mapping of exactly `library`.
fn is_mapped(library: &Path) -> bool {
    let maps = std::fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
    let library = library.to_str().expect("library path is UTF-8");
    maps.lines().any(|line| {
        line.find('/')
            .is_some_and(|start| &line[start..] == library)
    })
}

/// The most recent `dlopen`/`dlsym` error text.
fn dl_error() -> String {
    // SAFETY: `dlerror` takes no arguments and returns null or a C string.
    let message = unsafe { libc::dlerror() };
    if message.is_null() {
        return "no dlerror text".to_string();
    }
    // SAFETY: a non-null `dlerror` result is NUL-terminated and copied at once.
    unsafe { CStr::from_ptr(message) }
        .to_string_lossy()
        .into_owned()
}

/// The library Cargo built for this test run.
///
/// Older Cargo leaves it beside the test binary in `deps`. Newer Cargo gives
/// each build its own `build/<package>/<hash>/out` folder, so take the newest.
fn built_library(test_binary: &Path) -> PathBuf {
    let beside = test_binary.with_file_name(LIBRARY);
    if beside.exists() {
        return beside;
    }
    let package = test_binary
        .ancestors()
        .nth(3)
        .expect("test binary is inside a target folder");
    std::fs::read_dir(package)
        .expect("read the package's build folder")
        .flatten()
        .map(|build| build.path().join("out").join(LIBRARY))
        .filter_map(|library| {
            let built = library.metadata().ok()?.modified().ok()?;
            Some((built, library))
        })
        .max()
        .unwrap_or_else(|| panic!("no {LIBRARY} beside {test_binary:?} or under {package:?}"))
        .1
}

#[test]
fn library_stays_mapped_after_the_worker_that_opened_it_ends() {
    let test_binary = std::env::current_exe().expect("path of the test binary");
    let library = built_library(&test_binary)
        .canonicalize()
        .expect("canonicalise the cdylib path");

    let opened = library.clone();
    let worker = std::thread::spawn(move || {
        let path = CString::new(opened.as_os_str().as_bytes()).expect("path has no NUL");
        // SAFETY: `path` is NUL-terminated and outlives the call.
        let handle = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        assert!(!handle.is_null(), "dlopen failed: {}", dl_error());

        // `is_analysis_active` is chosen because it registers no thread-local
        // destructor. glibc itself holds a library whose thread-local destructors
        // are pending, which would hide a missing flag (observed: after
        // `get_library_version` the unflagged library stays mapped).
        // SAFETY: `handle` is open and the symbol name is NUL-terminated.
        let symbol = unsafe { libc::dlsym(handle, c"is_analysis_active".as_ptr()) };
        assert!(!symbol.is_null(), "dlsym failed: {}", dl_error());
        // SAFETY: the export is declared as `extern "C" fn() -> i32`.
        let is_analysis_active =
            unsafe { std::mem::transmute::<*mut libc::c_void, extern "C" fn() -> i32>(symbol) };
        assert_eq!(is_analysis_active(), 0);
        assert!(
            is_mapped(&opened),
            "positive control: an open library must be listed in /proc/self/maps"
        );

        // SAFETY: `handle` came from `dlopen` and nothing borrowed from it is used again.
        let closed = unsafe { libc::dlclose(handle) };
        assert_eq!(closed, 0, "dlclose failed: {}", dl_error());
    });
    worker.join().expect("worker thread");

    assert!(
        is_mapped(&library),
        "Issue #2662: the library was unmapped by dlclose; it must be linked with `-z nodelete`"
    );
}
