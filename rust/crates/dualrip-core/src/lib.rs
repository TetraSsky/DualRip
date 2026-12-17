//! Crate root: declares the sound format and engine modules.

pub mod bankmap;
pub mod cancel;
pub mod channels;
pub mod choices;
pub mod convert;
pub mod ctr;
pub mod dse;
pub mod export;
pub mod inflate;
pub mod lle;
pub mod lle3ds;
pub mod nds;
pub mod open;
pub mod period;
pub mod pytext;
pub mod sbin;
pub mod sdat;
pub mod sdfd;
pub mod sha256;
pub mod trackmix;
pub mod wav;
pub mod wwise;

#[cfg(test)]
mod tests {
    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_send<T: Send>() {}

    #[test]
    fn shared_and_moved_types_are_thread_safe() {
        assert_send_sync::<crate::sdat::Sdat>();
        assert_send_sync::<crate::ctr::csar::Csar>();
        assert_send_sync::<crate::ctr::archive::CtrArchive>();
        assert_send_sync::<crate::dse::archive::Archive>();
        assert_send_sync::<crate::lle::SoundProgram>();
        assert_send_sync::<crate::lle3ds::CtrProgram>();
        assert_send::<crate::lle::render::LleRenderer>();
        assert_send::<crate::sdat::render::LiveRenderer>();
    }
}

/// Returns bytes from start to end, clamped to the data length.
pub(crate) fn slice(data: &[u8], start: usize, end: usize) -> &[u8] {
    let end = end.min(data.len());
    data.get(start.min(end)..end).unwrap_or(&[])
}
