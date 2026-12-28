## Summary

On Linux the Discovery library is now linked with `-Wl,-z,nodelete`, from a new
`build.rs`. Closing it, as Deno does when the worker that opened it ends, no
longer removes its code from memory, so Rust's thread-exit clean-up cannot jump
into code that is gone.

`deny.toml` also states `unmaintained = "all"`. That was not asked for, but
`./quality.sh` could not pass here without it (see Essential Design Decisions).

Closes #2662

## Spec

### Intent and Rationale

- Rust runs clean-up as each thread exits, which can be after the library is
  closed. Keeping the library mapped removes that hazard whatever order the
  host closes things in.
- This is the fix `neat-ai/build.rs` uses in stSoftwareAU/NEAT-AI#4517.

### Essential Design Decisions

- The flag is passed only when the target is Linux, and only to the `cdylib`.
- Accepted trade-off: a rebuilt library is picked up only by a new process, and
  the library's global state survives a close and reopen. `docs/FFI_API.md`
  says so.
- The test calls `is_analysis_active`, not `get_library_version`. After
  `get_library_version` the library stayed mapped even without the flag, so a
  test using it would pass on the unfixed code.
- `unmaintained = "all"` in `deny.toml` keeps the existing policy. cargo-deny
  0.22 narrowed that default to `workspace`, so the existing `chrono` ignore
  looked unused and the gate failed whatever the diff held. CI pins 0.20.2,
  whose documented default is already `all`.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@d234eb74807b — since
  2026-12-28T15:20:57Z (issue opened) — NOT verified by the worker. Checked by
  hand: Develop has no commit since the issue was opened, and the repository has
  no `INTENT.md` or earlier `build.rs`. Classification: **actionable**.
- The exit 139 crash was not reproduced with this library: 20 Deno stress runs
  on the unfixed build, 90 workers each, all exited 0. What was reproduced is
  its precondition, the library being unmapped when the worker ends.

## Evidence

No UI change. Library built from this branch, `readelf -d`:

```text
0x000000006ffffffb (FLAGS_1)            Flags: NOW NODELETE
```

A real Deno 2.9.9 worker that opened the library, called `is_analysis_active`
and was terminated, with `/proc/self/maps` read one second later (a manual
check, not committed):

| Build | Library still mapped |
| --- | --- |
| Without the flag | 0 of 3 runs |
| With the flag | 3 of 3 runs |

## Reproduction

- **symptom** — the library is removed from memory when the worker that opened it ends, which can then crash the process
- **status** — `verified` — the regression test was observed failing against the unfixed code (`the library was unmapped by dlclose`) and passing after the fix; this covers the unmapping, not the crash that can follow it
- **regression test** — `tests/issue_2662_library_stays_mapped.rs::library_stays_mapped_after_the_worker_that_opened_it_ends`

## Test Plan

- Added `tests/issue_2662_library_stays_mapped.rs`. A thread stands in for the
  worker: it opens the built library, calls it, checks it is mapped while open,
  closes it and ends. The test then checks the library is still in
  `/proc/self/maps`. It runs on Linux only.
- No existing test was edited. `tests/issue_1917_stale_advisory_suppression.rs`,
  which guards the `deny.toml` ignore, passes (5 tests).
- `./quality.sh`: passed on the final code.
- Not checked: macOS, where the link is unchanged, and `cargo deny` under CI's
  0.20.2, which could not be downloaded here.
