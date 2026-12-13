//! Python module of the ripper: archives, live renderers and exports backed by the Rust core.

use pyo3::create_exception;
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict};

use dualrip_core::open::OpenError;

mod ctr;
mod dse;
mod export;
mod live;
mod sbin;
mod sdat;
mod sdfd;

create_exception!(_core, Boot9RequiredError, PyRuntimeError, "An encrypted 3DS ROM was opened without a boot ROM file");

/// Returns the Python exception of an opening failure.
fn open_error(error: OpenError) -> PyErr {
    let text = error.to_string();
    match error {
        OpenError::Io { .. } => PyOSError::new_err(text),
        OpenError::NeedsBoot9 { .. } => Boot9RequiredError::new_err(text),
        OpenError::Boot9 { .. } => PyRuntimeError::new_err(text),
        _ => PyValueError::new_err(text),
    }
}

/// Returns a ValueError carrying the text of any error.
fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// Returns interleaved stereo samples as a writable int16 array of shape (frames, 2).
fn stereo_array(py: Python<'_>, samples: &[i16]) -> PyResult<Py<PyAny>> {
    let bytes: Vec<u8> = samples.iter().flat_map(|value| value.to_le_bytes()).collect();
    let buffer = PyByteArray::new(py, &bytes);
    let numpy = py.import("numpy")?;
    let flat = numpy.call_method1("frombuffer", (buffer, numpy.getattr("int16")?))?;
    Ok(flat.call_method1("reshape", (-1, 2))?.unbind())
}

/// Returns the data as a bytes object.
fn bytes(py: Python<'_>, data: &[u8]) -> Py<PyAny> {
    PyBytes::new(py, data).into_any().unbind()
}

/// Returns a dict built from string pairs.
fn string_dict<'py>(py: Python<'py>, pairs: &[(&str, &str)]) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (key, value) in pairs {
        dict.set_item(key, value)?;
    }
    Ok(dict)
}

/// Module entry point, registering every class and function of the core bindings.
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("Boot9RequiredError", py.get_type::<Boot9RequiredError>())?;
    m.add("FIN_BYTE", PyBytes::new(py, &[0xFF]))?;
    m.add(
        "CTR_KIND_LABEL",
        string_dict(py, &[("sequence", "seq"), ("wave", "wsd"), ("stream", "strm"), ("request", "req"), ("event", "evt"), ("wem", "wem")])?,
    )?;
    m.add(
        "CTR_KIND_TITLE",
        string_dict(
            py,
            &[
                ("seq", "Sequence sound (CSEQ)"),
                ("wsd", "Wave sound (CWSD)"),
                ("strm", "Stream (BCSTM)"),
                ("req", "Sound effect (SREQ)"),
                ("evt", "Event (BNK)"),
                ("wem", "Wave (WEM)"),
            ],
        )?,
    )?;
    m.add("DSE_KIND_LABEL", string_dict(py, &[("seq", "Music sequence (SMDL)"), ("sfx", "Sound effect (SEDL)"), ("stream", "Stream (SADL)")])?)?;
    sdat::register(m)?;
    ctr::register(m)?;
    dse::register(m)?;
    sbin::register(m)?;
    sdfd::register(m)?;
    live::register(m)?;
    export::register(m)?;
    Ok(())
}
