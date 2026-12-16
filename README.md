<div align="center">
    <img src="icon.ico" alt="DualRip Logo" width="120">
    <h1>DualRip</h1>
    <p><strong>Rips Nintendo DS sound effects (SSAR) & music (SSEQ) from <code>sound_data.sdat</code>, and Nintendo 3DS sounds (CSEQ sequences, CWSD wave sounds, BCSTM streams) from CSAR archives, to WAV by emulating each console's sound driver.</strong></p>
    <p><strong>CLI + GUI</strong></p>
  
[![Download](https://img.shields.io/github/v/release/tetrassky/dualrip?style=flat-square&logo=github&logoColor=white&label=Download)](https://github.com/TetraSsky/DualRip/releases)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python&logoColor=white&label=Python)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/numpy-1.25%2B-blue?style=flat-square&logo=numpy&logoColor=white&label=NumPy)](https://pypi.org/project/numpy/)
[![Rust](https://img.shields.io/badge/Rust-stable-blue?style=flat-square&logo=rust&logoColor=white&label=Rust)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square&logoColor=white&label=License)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey?style=flat-square&logoColor=white&label=Platform)](#)
[![Status](https://img.shields.io/badge/Status-Active-success?style=flat-square&logoColor=white&label=Status)](#)

[What you get](#what-you-get) · [Screenshots](#screenshots) · [Usage](#usage) · [Dynamic bank slots](#dynamic-bank-slots-nds) · [Credits](#credits) · [Code](#code) · [Requirements](#requirements) · [Build](#build)
</div>

<br>

## What you get

- One loop iteration per sound or song, full release envelopes, native rests preserved.
- Loop points in `manifest.csv` and embedded in the WAV as a `smpl` chunk.
- Export format set in Settings (or `--format`): WAV, LWAV (the same file under a looping extension), BCWAV or STRM (16-bit PCM, loop in the header), so players that read looping headers can repeat and fade the loop.
- Sequences whose random draws pick a path or an instrument (a voice line among several, a footstep among five) export one file per way they can play (`NAME_v0.wav`, `NAME_v1.wav`..., like the `NAME_c0-1.wav` layers of multi-channel streams), and list each way as a variant `v0`, `v1`... to play on its own. DS and 3DS, on the engine and on the game's own driver alike. Draws that only vary a volume, a pitch or a timing stay random.
- Channel oscilloscope under the player (View > Channels, Ctrl+L): one scope per hardware voice or per sequence track, with mute and solo applied in the engine's own mix, and Export channels... writing one file per voice or track with only it in the mix. Every format: DS and 3DS sequences on the engine and on the game's driver, DSE, SDFD, Wwise events, SREQ requests, and streams and samples by file channel.
- 3DS streams decode bit-exact: BCSTM, and for games without a CSAR archive the MCA streams and the MCA sound effect waves packed in ARC containers. Sequences and wave sounds render through the same raw-export policy as NDS.
- 3DS games built on Wwise (soundbank version 72 and AKPK packages) open as events, banks and streams; each event renders the way the engine plays it, one file per variant.
- DS games with SDFD sound data play through the ROM's own ARM7 sound driver, located by the shape of its code: music, jingles and effects by block, with the variants the loaded level and the music branch give them.
- DS games with sample bank files (a count, an offset table and headed PCM or IMA-ADPCM samples) export each sample, looped where the game's own engine loops it: the decisions are read from the ARM9 program, found by the shape of its code.
- Raw samples: every wave as its archive stores it, before any instrument's pitch, volume or envelope, listed under each SDAT wave archive (SWAR), under Samples for SDFD sound data, under each DSE sample bank (SWDL) and under each 3DS wave archive (CWAR), played and exported one WAV each with its own channels and its loop (`SWAR/<archive>/000.wav`, `SAMPLES/<block>/000.wav`, `SWDL/<bank>/000.wav`, `CWAR/WAR_000/000.wav`, or `--samples`). Waves nothing plays are listed too, marked "in no bank" (DSE: "in no preset", 3DS: "in no bank or wave sound"): for SDFD the samples are read from the block's own layout, so those no instrument points to are found as well. Capcom SNDB banks (`SNDB/<bank>`), Wwise media (`WBNK/<bank>`, `WPCK/<package>`) and BIN bank entries are already listed as stored, one sound per wave.
- Multi-channel 3DS streams keep their stereo layers apart: one WAV per layer (`_c0-1`, `_c2-3`, ...), a single multichannel WAV, or both.
- Every sequenced format (NDS effects and music, 3DS sequences, DSE music and effects) previews live: exact length and loop points first, then synthesis on demand with instant seek.

## Screenshots

Every format shares the same browser: picker, tree, details panel, player and export dialog. The screenshots below show the features that differ.

A ROM can hold dozens of SDATs: pick one or more archives (Ctrl/Shift-click for multiple):

![Multi-SDAT import](docs/multi-sdat-import.png)

Open several archives at once; each keeps its own branch:

![Archive layout](docs/per-sdat-preview.png)

Browse the archives and preview any sound effect with the built-in player: seek, pause, and loop when the sound has its own loop points:

![Sound effect preview](docs/archive-preview.png)

Music sequences preview live with a full-length seek bar, their own loop points and the bank they resolve to:

![Music preview](docs/music-preview.png)

`View > Channels` (`Ctrl+L`) opens one scope per hardware voice, with a level meter and mute/solo applied in the engine's own mix:

![Channel oscilloscope](docs/channel-scopes.png)

Random choices in a sequence (a voice line, an instrument, a path) are listed as variants (`v1`, `v2`...) and each one plays and exports on its own:

![Sequence variants](docs/sequence-variants.png)

Multi-channel 3DS streams keep their stereo layers apart (`c0-1`, `c2-3`, ...); each layer plays and exports on its own:

![3DS stream layers](docs/3ds-streams.png)

Batch export writes a per-entry log with loop points and per-layer options. Settings picks the export format (WAV, LWAV, BCWAV, STRM), the bank map, the 3DS group variant and the boot ROM:

<table>
  <tr>
    <td width="55%"><img src="docs/export-dialog.png" width="100%" alt="Batch export"></td>
    <td width="45%"><img src="docs/settings.png" width="100%" alt="Settings"></td>
  </tr>
  <tr>
    <td align="center"><em>Batch export: per-entry log, loop points, per-layer files</em></td>
    <td align="center"><em>Settings: export format, bank map, 3DS group variant, boot ROM</em></td>
  </tr>
</table>

## Usage

```
DualRip-cli --file sound_data.sdat --archive all --out MyRip
DualRip-cli --file sound_data.sdat --sequence all --out MyMusic
DualRip-cli --file game.nds --archive-index 0 --archive all --out MyRip
DualRip-cli --file game.cia --folder all --out MyRip
DualRip-cli --file game.3ds --list
```

| Option | Effect |
|---|---|
| `--file PATH` | path to a `.sdat`, a `.nds` ROM, a 3DS ROM (`.cia`/`.3ds`) or a `.bcsar` archive |
| `--archive-index N` | when `--file` holds several SDATs/CSARs, pick one (0 = first). Omit to list them. |
| `--archive N` | NDS: rip one SSAR archive, or `all` (default when no `--sequence`) |
| `--sequence N...` | NDS: rip these SSEQ music indices, or `all` (into an `SSEQ/` subfolder) |
| `--stream N...` | NDS: rip these STRM streams, or `all` (into a `STRM/` subfolder, at each stream's native rate) |
| `--samples` | Every wave as its archive stores it, one WAV each (SDAT wave archives into `SWAR/`, SDFD blocks into `SAMPLES/`, DSE sample banks into `SWDL/`, 3DS wave archives into `CWAR/`) |
| `--folder NAME...` | 3DS: rip these CSAR folders (see `--list`), or `all` (default) |
| `--list` | list archives/folders and exit without ripping |
| `--rate N` | sample rate (default 44100) |
| `--only I J...` | only these entry/sound indices |
| `--bank-map "4=32+33"` | NDS only: override bank resolution |
| `--group NAME` | 3DS only: pick the per-group variant whose label contains `NAME` (the error lists the candidates) |
| `--group-all` | 3DS only: for an ambiguous sound, write one file per candidate group (`NAME__GROUP.wav`) instead of failing |
| `--stream-mode MODE` | 3DS only: `multiple` (one WAV per stereo layer, default), `single` (one WAV with every channel in order) or `both` |
| `--format FORMAT` | `wav` (default), `lwav`, `bcwav` or `strm`: file format of the exported sounds, the last three keeping the loop where looping players read it |
| `--layer N...` | 3DS only: export only these stereo layers (`0` = `c0-1`, `1` = `c2-3`, ...) of the selected streams |
| `--boot9 PATH` | 3DS only: path to the console's boot ROM dump (only required for encrypted ROMs) |

GUI: open a `.sdat`/`.nds` or a 3DS `.cia`/`.3ds`/`.bcsar`, browse/filter, double-click to preview any sound effect or music track (seek, pause, loop on its own loop points), Ctrl/Shift-select sound effects, archives, sequences or 3DS folders and export. Files with several SDATs/CSARs let you pick several at once via the selection dialog. A multi-channel 3DS stream also lists its stereo layers (`c0-1`, `c2-3`, ...), each playable and exportable on its own.

## Dynamic bank slots (NDS)

Some games leave bank slots null in the SDAT and fill them at runtime.
DualRip resolves these automatically (family-affinity + coverage ranking).
The resolution shows up in the manifest (`4->33`), `--bank-map` overrides it.

## Multi-channel streams (3DS)

A 3DS stream can carry more than two channels, and each stereo pair is an independent layer of the same track (menu themes add a layer per screen, courses ship alternate mixes). DualRip exposes them as `c0-1`, `c2-3`, ... under the stream, plays them separately and exports what you select :
- selecting the stream exports every layer,
- selecting layers exports only those,
- the export dialog offers `One file per layer`, `One multichannel file` (all layers in one WAV, channel order `c0, c1, c2, ...`) or `Both`.

Layers are never mixed: the file's channels are the data, a mix would be a choice the game makes per screen. Most players keep only the first pair of a multichannel WAV. A DAW shows every channel, and one layer can be extracted with `ffmpeg -i stream.wav -filter_complex "pan=stereo|c0=c2|c1=c3" layer.wav`.

3DS CBNK banks don't have this null-slot mechanism, but the same file can exist in several per-group variants (the ROM ships one variant per course or sound set). DualRip never guesses between them: the sound is reported as ambiguous with the list of candidate groups, and `--group NAME` (CLI) or the `3DS group variant` field in Settings picks one. `--group-all` (CLI) or the matching export checkbox writes one file per candidate group instead.

## Credits

The DS engine is a port of the FeOS Sound System (fincs), via Naram Qashat's
NCSF player ([in_xsf](https://github.com/CyberBotX/in_xsf)). Tables from
Nintendo NNS driver disassembly. Adds two behaviors missing upstream:
note-wait on endless notes (voice chaining) and portamento sweep on tied notes.
The 3DS CSEQ renderer is a separate, self-contained implementation.

## Code

```
rust/crates/dualrip-core/src/sdat/     SDAT, SWAR/SWAV, SBNK, STRM parsing and the DS sequencer/channel/render (loose .sdat, or a ROM whose driver is not found)
rust/crates/dualrip-core/src/nds.rs    NDS ROM extraction
rust/crates/dualrip-core/src/lle/      the ROM's own ARM7 sound driver run by an ARMv4T interpreter (DS renders), and the ARM CPU both consoles share
rust/crates/dualrip-core/src/ctr/      CSAR/CSEQ/CBNK/CWAR/CWSD/BCSTM/MCA/ARC, 3DS ROM extraction and the CSEQ sequencer/channel/render
rust/crates/dualrip-core/src/wwise/    Wwise soundbanks, AKPK packages, WEM decoding and event rendering
rust/crates/dualrip-core/src/sdfd/     SDFD sound data: blocks, sounds, banks, samples and their variants
rust/crates/dualrip-core/src/sbin/     sample bank files and the engine's loop decisions
rust/crates/dualrip-core/src/lle3ds/   the game's own 3DS sound library run on an ARMv6K + VFP interpreter, with a DSP computed from its protocol (3DS sequence renders)
rust/crates/dualrip-core/src/dse/      SMDL/SEDL/SWDL/SADL, GFSA containers and the DSE synthesis
rust/crates/dualrip-core/src/bankmap.rs  static patch scan + auto bank resolution
rust/crates/dualrip-core/src/export.rs   WAV/manifest, single renders and batch exports
rust/crates/dualrip-cli/               command line (DualRip-cli)
rust/crates/dualrip-py/                Python module dualrip._core used by the GUI
dualrip/gui/                           GUI (PySide6)
```

The whole engine is Rust. The `dualrip-core` crate parses, renders and exports, the command line is a thin binary over it, and the GUI reaches it through the `dualrip._core` module, so both frontends write the same files. Nothing outside `dualrip/gui/` imports Qt.

A DS sound found in a ROM is rendered by the game's own ARM7 sound driver (`lle/`): DualRip runs the driver code and mixes the sound registers it writes, so nothing about the driver's behaviour is guessed. A loose `.sdat`, or a ROM whose driver is not found, falls back to the engine in `sdat/`.

A 3DS sequence found in a ROM is rendered the same way by the game's own sound library (`lle3ds/`): its ARM11 code (nw::snd, nn::snd) runs under a small kernel, and DualRip computes the DSP's audio frames from what the code writes to it, at the DSP's 32728 Hz. The library's entry points are found in the game's code itself. A loose `.bcsar`, or a game whose sound library is not found, falls back to the engine in `ctr/`.

`cargo test --workspace` (in `rust/`) runs the core's unit tests. Golden tests in `tests/test_golden.py` pin the renders bit-for-bit through the Python module, one gate per format: `DUALRIP_TEST_SDAT` (DS), `DUALRIP_TEST_CTR` (3DS sequences, streams and layers, `DUALRIP_TEST_BOOT9` when the image is encrypted), `DUALRIP_TEST_STRM` and `DUALRIP_TEST_STRM_PCM8` (DS streams, PCM16 and PCM8), `DUALRIP_TEST_DSE` (DS without an SDAT). Each part skips itself when its variable is unset, so a bare run stays green.

## Requirements

<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python&logoColor=white" alt="Python"></a>
<a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-stable-blue?style=flat-square&logo=rust&logoColor=white" alt="Rust"></a>
<a href="https://pypi.org/project/numpy/"><img src="https://img.shields.io/badge/numpy-1.25%2B-blue?style=flat-square&logo=numpy&logoColor=white" alt="NumPy"></a>
<a href="https://pypi.org/project/PySide6/"><img src="https://img.shields.io/badge/PySide6-6.0%2B-blue?style=flat-square&logo=PySide6&logoColor=white" alt="PySide6"></a>
<a href="https://pypi.org/project/sounddevice/"><img src="https://img.shields.io/badge/sounddevice-0.4%2B-blue?style=flat-square&logo=sounddevice&logoColor=white" alt="sounddevice"></a>

Decrypted `.cia`/`.3ds` files and loose `.bcsar` archives open with no extra requirement an encrypted ROM additionally needs the console's boot ROM dump (`boot9.bin`), set in Settings (GUI or passed with `--boot9` (CLI). No game data included.

## Build

```
pip install -r requirements.txt pyinstaller
python tools/build_core.py        # builds the dualrip._core module with cargo
pyinstaller dualrip.spec          # dualrip_linux.spec / dualrip_macos.spec elsewhere
cargo build --release -p dualrip-cli --manifest-path rust/Cargo.toml
```

The GUI is a one-file build that bundles Python, PySide6, the Rust module and the icon. The command line is a single native binary (`rust/target/release/DualRip-cli`), with no Python, Qt or audio device. `build_exe.bat` / `build_linux.sh` / `build_macos.sh` run the same steps per platform and leave both in `dist/`.
`pip install .[gui]` also works from source, with a Rust toolchain installed.
Linux needs `libportaudio2` and the Qt xcb libs installed on the build machine (see the `apt-get` step in `.github/workflows/release.yml`).
Pre-built binaries for Windows, Linux and macOS are available on the releases page.
