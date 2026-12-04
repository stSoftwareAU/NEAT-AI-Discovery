//! Tests for the native GPU admission gate (Issue #2588).
//!
//! Each test opens its own lifecycle so parallel tests cannot interfere.

use super::*;
use crate::analysis::gpu::analyzer::GpuAnalyzer;
use crate::config::{GpuMode, parse_gpu_mode};
use std::thread;

fn open() -> Arc<LifecycleEntry> {
    resolve_lifecycle(open_lifecycle()).expect("freshly opened lifecycle resolves")
}

/// Run `GpuAnalyzer::new()` on a thread scoped to `entry`, returning whether
/// the failure (if any) was a lifecycle refusal for `entry`.
fn analyzer_refused_for(err: &anyhow::Error, id: u64) -> bool {
    matches!(
        err.downcast_ref::<DiscoveryError>(),
        Some(DiscoveryError::GpuLifecycleClosed { lifecycle_id }) if *lifecycle_id == id
    )
}

fn spawn_analyzer(entry: Arc<LifecycleEntry>) -> thread::JoinHandle<anyhow::Result<()>> {
    thread::spawn(move || {
        let _scope = enter_lifecycle(Some(entry));
        GpuAnalyzer::new().map(|_| ())
    })
}

#[test]
fn parse_gpu_mode_recognised_values() {
    assert_eq!(parse_gpu_mode(None), GpuMode::Auto);
    assert_eq!(parse_gpu_mode(Some("")), GpuMode::Auto);
    assert_eq!(parse_gpu_mode(Some("auto")), GpuMode::Auto);
    assert_eq!(parse_gpu_mode(Some("on")), GpuMode::On);
    assert_eq!(parse_gpu_mode(Some(" ON ")), GpuMode::On);
    for raw in ["off", "OFF", " Off "] {
        assert_eq!(parse_gpu_mode(Some(raw)), GpuMode::Off, "{raw:?}");
    }
}

#[test]
fn parse_gpu_mode_unrecognised_fails_closed() {
    for raw in ["of", "0", "false", "disabled", "offf"] {
        assert_eq!(
            parse_gpu_mode(Some(raw)),
            GpuMode::Invalid(raw.to_string()),
            "{raw:?}"
        );
    }
}

#[test]
fn gpu_off_and_invalid_are_refused_without_counting() {
    let entry = open();
    assert_eq!(
        admit_with(&GpuMode::Off, Some(entry.clone()), "t").unwrap_err(),
        GpuAdmissionRefusal::GpuOff
    );
    assert_eq!(
        admit_with(&GpuMode::Invalid("x".into()), Some(entry.clone()), "t").unwrap_err(),
        GpuAdmissionRefusal::InvalidMode { value: "x".into() }
    );
    assert_eq!(entry.admitted_initialisations(), 0);
    assert_eq!(entry.in_flight_initialisations(), 0);
    assert_eq!(entry.driver_initialisations(), 0);

    let permit = admit_with(&GpuMode::Auto, Some(entry.clone()), "t").expect("auto admits");
    assert_eq!(entry.admitted_initialisations(), 1);
    assert_eq!(entry.in_flight_initialisations(), 1);
    drop(permit);
    assert_eq!(entry.in_flight_initialisations(), 0);
    teardown_lifecycle(entry.id(), 0).unwrap();
}

#[test]
fn unscoped_admission_is_allowed() {
    let permit = admit_with(&GpuMode::Auto, None, "t").expect("unscoped auto admits");
    assert!(
        permit.lifecycle.is_none(),
        "an unscoped admission must not be bound to any lifecycle"
    );
    // The mode switch still applies to unscoped callers.
    assert_eq!(
        admit_with(&GpuMode::Off, None, "t").unwrap_err(),
        GpuAdmissionRefusal::GpuOff
    );
}

#[test]
fn refusal_maps_to_typed_errors() {
    assert!(matches!(
        GpuAdmissionRefusal::GpuOff.into_discovery_error(),
        DiscoveryError::GpuUnavailable { .. }
    ));
    assert!(matches!(
        GpuAdmissionRefusal::InvalidMode { value: "x".into() }.into_discovery_error(),
        DiscoveryError::InvalidInput { .. }
    ));
    assert!(matches!(
        GpuAdmissionRefusal::LifecycleClosed { lifecycle_id: 3 }.into_discovery_error(),
        DiscoveryError::GpuLifecycleClosed { lifecycle_id: 3 }
    ));
}

/// The issue's acceptance test: an admission parked before teardown must be
/// refused once teardown has run, and no driver initialisation may start.
#[test]
fn teardown_while_admission_parked_refuses_driver_initialisation() {
    let entry = open();
    let id = entry.id();
    let (parked, release) = entry.park_next_admission();
    let worker = spawn_analyzer(entry.clone());

    parked.recv().expect("admission reached the gate");
    let report = teardown_lifecycle(id, 1000).expect("lifecycle was open");
    assert!(report.drained);
    assert_eq!(report.in_flight_initialisations, 0);
    release.send(()).unwrap();

    let err = worker.join().unwrap().expect_err("must be refused");
    assert!(analyzer_refused_for(&err, id), "unexpected error: {err:#}");
    assert_eq!(entry.driver_initialisations(), 0);
    assert_eq!(entry.refused_admissions(), 1);
}

#[test]
fn open_lifecycle_reaches_driver_initialisation() {
    let entry = open();
    let result = spawn_analyzer(entry.clone()).join().unwrap();
    if let Err(err) = &result {
        assert!(!analyzer_refused_for(err, entry.id()), "{err:#}");
    }
    assert!(entry.driver_initialisations() >= 1);
    teardown_lifecycle(entry.id(), 1000).unwrap();
}

#[test]
fn teardown_is_bounded_and_later_admissions_are_refused() {
    let entry = open();
    let permit = admit_with(&GpuMode::Auto, Some(entry.clone()), "t").unwrap();
    let report = teardown_lifecycle(entry.id(), 20).unwrap();
    assert!(!report.drained);
    assert_eq!(report.in_flight_initialisations, 1);
    assert!(matches!(
        admit_with(&GpuMode::Auto, Some(entry.clone()), "t"),
        Err(GpuAdmissionRefusal::LifecycleClosed { .. })
    ));
    drop(permit);
    assert_eq!(entry.in_flight_initialisations(), 0);
}

#[test]
fn teardown_waits_for_a_permit_released_later() {
    let entry = open();
    let id = entry.id();
    let permit = admit_with(&GpuMode::Auto, Some(entry), "t").unwrap();
    let waiter = thread::spawn(move || teardown_lifecycle(id, 60_000).unwrap());
    drop(permit);
    let report = waiter.join().unwrap();
    assert!(report.drained);
    assert_eq!(report.in_flight_initialisations, 0);
}

#[test]
fn concurrent_lifecycles_are_independent() {
    let a = open();
    let b = open();
    let (parked, release) = a.park_next_admission();
    let worker_a = spawn_analyzer(a.clone());
    parked.recv().unwrap();

    let result_b = spawn_analyzer(b.clone()).join().unwrap();
    if let Err(err) = &result_b {
        assert!(!analyzer_refused_for(err, b.id()), "{err:#}");
    }
    assert!(b.driver_initialisations() >= 1);

    assert!(teardown_lifecycle(a.id(), 1000).unwrap().drained);
    release.send(()).unwrap();
    let err = worker_a.join().unwrap().expect_err("A must be refused");
    assert!(analyzer_refused_for(&err, a.id()));
    assert_eq!(a.driver_initialisations(), 0);
    teardown_lifecycle(b.id(), 1000).unwrap();
}

#[test]
fn later_lifecycles_are_unaffected_by_earlier_teardown() {
    let a = open();
    let a_id = a.id();
    teardown_lifecycle(a_id, 0).unwrap();
    let c = open();
    assert_ne!(c.id(), a_id);
    assert!(admit_with(&GpuMode::Auto, Some(c), "t").is_ok());
    assert_eq!(
        resolve_lifecycle(a_id).unwrap_err(),
        GpuAdmissionRefusal::LifecycleClosed { lifecycle_id: a_id }
    );
    assert_eq!(
        teardown_lifecycle(a_id, 0).unwrap_err(),
        GpuAdmissionRefusal::LifecycleClosed { lifecycle_id: a_id }
    );
    assert!(teardown_lifecycle(u64::MAX, 0).is_err());
}

#[test]
fn enter_lifecycle_restores_previous_scope() {
    let outer = open();
    let inner = open();
    assert!(current_lifecycle().is_none());
    {
        let _o = enter_lifecycle(Some(outer.clone()));
        assert_eq!(current_lifecycle().unwrap().id(), outer.id());
        {
            let _i = enter_lifecycle(Some(inner.clone()));
            assert_eq!(current_lifecycle().unwrap().id(), inner.id());
        }
        assert_eq!(current_lifecycle().unwrap().id(), outer.id());
    }
    assert!(current_lifecycle().is_none());
}

/// Review of PR #2589: a teardown that lands after `analyze_all` passed its
/// initial availability check, but before a per-module check, must read as
/// `gpu_lifecycle_closed`, never as a permanent `GpuUnavailable`. The
/// per-module analyses call `require_available`, so this drives that guard
/// through a first admitted check, a teardown, then a second check.
#[test]
fn per_module_availability_check_after_teardown_is_lifecycle_closed_not_permanent() {
    let entry = open();
    let id = entry.id();
    let worker = thread::spawn(move || {
        let _scope = enter_lifecycle(Some(entry.clone()));
        // The caller's initial check is admitted (whatever the host's GPU says).
        if let Err(err) = GpuAnalyzer::require_available() {
            assert!(!analyzer_refused_for(&err, id), "{err:#}");
        }
        assert!(teardown_lifecycle(id, 1000).unwrap().drained);
        GpuAnalyzer::require_available()
    });
    let err = worker.join().unwrap().expect_err("must be refused");
    assert!(analyzer_refused_for(&err, id), "unexpected error: {err:#}");
    assert!(!matches!(
        err.downcast_ref::<DiscoveryError>(),
        Some(DiscoveryError::GpuUnavailable { .. })
    ));

    // The typed error survives the phase contexts added by the orchestration
    // and classifies as `gpu_lifecycle_closed` at the FFI boundary.
    let wrapped = err
        .context("failed during neuron analysis phase")
        .context("failed during analysis dispatch");
    assert_eq!(
        crate::ffi_types::classify_anyhow_error(&wrapped),
        crate::ffi_types::DiscoveryErrorKind::GpuLifecycleClosed
    );
}

/// A permit reserved before closure must not authorise a later driver start,
/// at any stage (Issue #2588).
#[test]
fn earlier_permit_does_not_authorise_a_start_after_closure() {
    for stage in [
        DriverStage::Instance,
        DriverStage::Adapter,
        DriverStage::Device,
    ] {
        let entry = open();
        let permit = admit_with(&GpuMode::Auto, Some(entry.clone()), "t").unwrap();
        permit
            .run_driver_step(stage, || ())
            .expect("start before closure is admitted");
        assert_eq!(entry.driver_initialisations(), 1);

        close_lifecycle(entry.id()).unwrap();
        let slot = permit.refusal_slot();
        assert!(matches!(
            permit.run_driver_step(stage, || ()),
            Err(GpuAdmissionRefusal::LifecycleClosed { lifecycle_id }) if lifecycle_id == entry.id()
        ));
        assert!(matches!(
            slot.take(),
            Some(GpuAdmissionRefusal::LifecycleClosed { .. })
        ));
        assert_eq!(
            entry.driver_initialisations(),
            1,
            "refused start not counted"
        );
        assert_eq!(entry.refused_admissions(), 1);
        assert_eq!(
            entry.in_flight_initialisations(),
            1,
            "permit still outstanding"
        );
        drop(permit);
        teardown_lifecycle(entry.id(), 0).unwrap();
    }
}

#[test]
fn unscoped_permit_always_starts() {
    let permit = admit_with(&GpuMode::Auto, None, "t").unwrap();
    let mut calls = 0;
    let returned = permit
        .run_driver_step(DriverStage::Instance, || {
            calls += 1;
            42
        })
        .unwrap();
    assert_eq!(returned, 42);
    assert_eq!(calls, 1, "the admitted operation must execute exactly once");
}

/// A refused driver start is returned typed and never cached as an answer.
#[test]
fn refused_driver_start_is_not_cached() {
    let cell = OnceLock::new();
    let serial = Mutex::new(());
    let entry = open();
    let permit = admit_with(&GpuMode::Auto, Some(entry.clone()), "t").unwrap();
    close_lifecycle(entry.id()).unwrap();
    let refused = cache_unless_refused(&cell, &serial, permit, |permit| {
        permit.run_driver_step(DriverStage::Instance, || ()).is_ok()
    });
    assert!(matches!(
        refused,
        Err(GpuAdmissionRefusal::LifecycleClosed { .. })
    ));
    assert!(cell.get().is_none(), "refusal must not be cached");

    let permit = admit_with(&GpuMode::Auto, None, "t").unwrap();
    assert_eq!(
        cache_unless_refused(&cell, &serial, permit, |_| false),
        Ok(false)
    );
    assert_eq!(cell.get(), Some(&false));
}
