//! Build script of the Python module.

fn main() {
    // macOS links an extension module with the interpreter's symbols left to the process that loads it
    pyo3_build_config::add_extension_module_link_args();
}
