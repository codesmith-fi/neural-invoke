use crate::physics::Vec3;
use crate::SimController;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_double, c_int};
use std::path::PathBuf;
use std::ptr;

/// Opaque C-ABI handle owning a `SimController`.
pub struct GdSimHandle {
    ctrl: SimController,
}

fn cstr_to_path(ptr: *const c_char) -> PathBuf {
    if ptr.is_null() {
        return PathBuf::from(".gravity_drift_runtime");
    }
    let s = unsafe { CStr::from_ptr(ptr) }.to_string_lossy();
    if s.trim().is_empty() {
        PathBuf::from(".gravity_drift_runtime")
    } else {
        PathBuf::from(s.as_ref())
    }
}

/// Creates a new simulation instance and seeds `nav_controller` v1 into `runtime_dir`.
/// Returns null on failure.
#[no_mangle]
pub extern "C" fn gd_sim_create(runtime_dir: *const c_char, attract_mode: c_int) -> *mut GdSimHandle {
    let dir = cstr_to_path(runtime_dir);
    match SimController::new(dir, attract_mode != 0) {
        Ok(ctrl) => Box::into_raw(Box::new(GdSimHandle { ctrl })),
        Err(err) => {
            eprintln!("[gravity_drift_core] gd_sim_create failed: {err}");
            ptr::null_mut()
        }
    }
}

/// Destroys a simulation handle created by `gd_sim_create`.
#[no_mangle]
pub extern "C" fn gd_sim_destroy(handle: *mut GdSimHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

/// Advances the simulation by `dt` seconds. Returns 0 on success, non-zero on error.
#[no_mangle]
pub extern "C" fn gd_sim_step(handle: *mut GdSimHandle, dt: c_double) -> c_int {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    match h.ctrl.step(dt) {
        Ok(()) => 0,
        Err(err) => {
            eprintln!("[gravity_drift_core] gd_sim_step error: {err}");
            -2
        }
    }
}

/// Injects a gravity well at `(x, y, z)` with given `mass` and `radius`.
#[no_mangle]
pub extern "C" fn gd_sim_inject_well(
    handle: *mut GdSimHandle,
    x: c_double,
    y: c_double,
    z: c_double,
    mass: c_double,
    radius: c_double,
) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.ctrl.inject_well(Vec3::new(x, y, z), mass, radius);
    }
}

/// Injects a well at a dramatic preset location ahead of the ship.
#[no_mangle]
pub extern "C" fn gd_sim_inject_well_auto(handle: *mut GdSimHandle) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.ctrl.inject_well_auto();
    }
}

/// Removes all active gravity wells.
#[no_mangle]
pub extern "C" fn gd_sim_clear_wells(handle: *mut GdSimHandle) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.ctrl.clear_wells();
    }
}

/// Enables or disables automatic Attract/Demo mode.
#[no_mangle]
pub extern "C" fn gd_sim_set_attract(handle: *mut GdSimHandle, enabled: c_int) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.ctrl.set_attract_mode(enabled != 0);
    }
}

/// Pauses or resumes the simulation.
#[no_mangle]
pub extern "C" fn gd_sim_set_paused(handle: *mut GdSimHandle, paused: c_int) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.ctrl.set_paused(paused != 0);
    }
}

/// Resets the simulation back to clean `nav_controller` v1 at start.
#[no_mangle]
pub extern "C" fn gd_sim_reset(handle: *mut GdSimHandle, keep_attract: c_int) -> c_int {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    match h.ctrl.reset(keep_attract != 0) {
        Ok(()) => 0,
        Err(err) => {
            eprintln!("[gravity_drift_core] gd_sim_reset error: {err}");
            -2
        }
    }
}

/// Serializes the current `SimSnapshot` to a newly allocated UTF-8 JSON C-string.
/// Caller MUST free the returned pointer with `gd_sim_free_string`.
#[no_mangle]
pub extern "C" fn gd_sim_snapshot_json(handle: *const GdSimHandle) -> *mut c_char {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return ptr::null_mut();
    };
    let snap = h.ctrl.snapshot();
    match serde_json::to_string(&snap) {
        Ok(json) => CString::new(json)
            .map(CString::into_raw)
            .unwrap_or(ptr::null_mut()),
        Err(_) => ptr::null_mut(),
    }
}

/// Frees a C-string returned by `gd_sim_snapshot_json`.
#[no_mangle]
pub extern "C" fn gd_sim_free_string(s: *mut c_char) {
    if !s.is_null() {
        unsafe {
            drop(CString::from_raw(s));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn ffi_lifecycle_and_snapshot_roundtrip() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("gd_ffi_test_{nanos}"));
        let dir_c = CString::new(dir.to_string_lossy().as_ref()).unwrap();

        let h = gd_sim_create(dir_c.as_ptr(), 0);
        assert!(!h.is_null());

        assert_eq!(gd_sim_step(h, 0.016), 0);
        gd_sim_inject_well(h, 520.0, 220.0, 0.0, 4_500_000.0, 30.0);
        assert_eq!(gd_sim_step(h, 0.016), 0);

        let json_ptr = gd_sim_snapshot_json(h);
        assert!(!json_ptr.is_null());
        let json_str = unsafe { CStr::from_ptr(json_ptr) }.to_str().unwrap();
        let val: serde_json::Value = serde_json::from_str(json_str).expect("valid snapshot JSON");
        assert_eq!(val["cell_version"], 1);
        assert_eq!(val["wells"].as_array().unwrap().len(), 1);
        gd_sim_free_string(json_ptr);

        gd_sim_destroy(h);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
