//! Channel view of a render: the mono signal each voice or track adds to the mix, and the channels left out of it.
//!
//! A renderer that carries a view taps every voice as it mixes, under the voice's number or its track's, and leaves the muted ones out.
//! Only the mix changes: what the sequence does and how the render ends stay those of the whole sound.

/// What a channel is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Unit {
    /// A hardware voice, by its number.
    #[default]
    Voices,
    /// A track of the sequence, the sum of the voices it plays.
    Tracks,
}

impl Unit {
    /// Returns the unit of a name, voices for anything but "tracks".
    pub fn parse(name: &str) -> Unit {
        if name.eq_ignore_ascii_case("tracks") {
            Unit::Tracks
        } else {
            Unit::Voices
        }
    }
}

/// What played on a channel last: its track and its program, -1 when unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Owner {
    /// Track that played.
    pub track: i32,
    /// Program it played with.
    pub program: i32,
}

impl Default for Owner {
    fn default() -> Owner {
        Owner { track: -1, program: -1 }
    }
}

/// Taps of a whole render, one sample in every step kept for the scope.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Recorded {
    /// Output frames per kept sample.
    pub step: usize,
    /// Kept samples of each channel, by number.
    pub taps: Vec<Vec<i16>>,
    /// What played on each channel last, by number.
    pub owners: Vec<Owner>,
}

/// Recording of the taps of every block.
#[derive(Debug, Clone, Default)]
struct History {
    /// Output frames per kept sample.
    step: usize,
    /// Frames recorded so far, kept or not.
    frames: usize,
    /// Kept samples of each channel, by number.
    taps: Vec<Vec<i16>>,
}

/// Channels of a render: their taps of the last block, what plays on them, and the ones left out of the mix.
#[derive(Debug, Clone, Default)]
pub struct Channels {
    /// What a channel is.
    pub unit: Unit,
    /// Channels left out of the mix, by number.
    pub muted: Vec<bool>,
    /// Mono samples each channel added to the last block, by number.
    pub taps: Vec<Vec<i16>>,
    /// What played on each channel last, by number.
    pub owners: Vec<Owner>,
    /// Frames of the last block.
    frames: usize,
    /// Taps of every block so far, for a render kept whole.
    history: Option<History>,
    /// Last track each voice played for, by voice, -1 before any.
    voice_tracks: Vec<i32>,
}

impl Channels {
    /// Returns a view of the given unit with the given channels muted.
    pub fn new(unit: Unit, muted: Vec<bool>) -> Channels {
        Channels { unit, muted, ..Channels::default() }
    }

    /// Returns a view that also records the taps of every block, one sample in every step.
    pub fn recording(unit: Unit, muted: Vec<bool>, step: usize) -> Channels {
        Channels { history: Some(History { step: step.max(1), ..History::default() }), ..Channels::new(unit, muted) }
    }

    /// Records the taps of the last block when recording.
    fn keep(&mut self) {
        let Some(history) = self.history.as_mut() else { return };
        if history.taps.len() < self.taps.len() {
            let kept = history.frames.div_ceil(history.step);
            history.taps.resize(self.taps.len(), vec![0; kept]);
        }
        let first = (history.step - history.frames % history.step) % history.step;
        for (n, held) in history.taps.iter_mut().enumerate() {
            let tap = self.taps.get(n);
            held.extend((first..self.frames).step_by(history.step).map(|k| tap.map_or(0, |t| t.get(k).copied().unwrap_or(0))));
        }
        history.frames += self.frames;
        self.frames = 0;
    }

    /// Returns the taps recorded over the whole render, None when not recording.
    pub fn recorded(&mut self) -> Option<Recorded> {
        self.keep();
        let history = self.history.as_ref()?;
        Some(Recorded { step: history.step, taps: history.taps.clone(), owners: self.owners.clone() })
    }

    /// Starts a block of n frames, recording the last one's taps first when recording.
    pub fn begin(&mut self, n: usize) {
        self.keep();
        self.frames = n;
        for tap in self.taps.iter_mut() {
            tap.clear();
            tap.resize(n, 0);
        }
    }

    /// Drops the taps of the last block, a block whose output is held back.
    pub fn discard(&mut self) {
        self.frames = 0;
    }

    /// Sets the taps of the last block as laid out in the output, each channel's samples of equal length.
    pub fn set_block(&mut self, taps: Vec<Vec<i16>>) {
        self.frames = taps.first().map_or(0, Vec::len);
        self.taps = taps;
    }

    /// Returns the channel number of a voice playing for a track, or None for a track view and a voice of no track.
    pub fn number(&self, voice: usize, track: i32) -> Option<usize> {
        match self.unit {
            Unit::Voices => Some(voice),
            Unit::Tracks => usize::try_from(track).ok(),
        }
    }

    /// Returns true when the channel is in the mix.
    pub fn heard(&self, number: Option<usize>) -> bool {
        !number.is_some_and(|n| self.muted.get(n).copied().unwrap_or(false))
    }

    /// Adds the stereo block of a voice to its channel's tap and records what played.
    pub fn tap(&mut self, number: Option<usize>, owner: Owner, left: &[i64], right: &[i64]) {
        let Some(n) = number else { return };
        if self.taps.len() <= n {
            self.taps.resize_with(n + 1, Vec::new);
            self.owners.resize(n + 1, Owner::default());
            for tap in self.taps.iter_mut() {
                tap.resize(self.frames, 0);
            }
        }
        self.owners[n] = owner;
        let tap = &mut self.taps[n];
        for (k, (l, r)) in left.iter().zip(right).enumerate().take(tap.len()) {
            tap[k] = (i64::from(tap[k]) + (l + r) / 2).clamp(-32768, 32767) as i16;
        }
    }

    /// Adds the stereo block of a voice to its channel's tap and returns true when it goes into the mix.
    ///
    /// A voice whose track is no longer known, a note in its release, stays with the last track it played for.
    pub fn take(&mut self, voice: usize, owner: Owner, left: &[i64], right: &[i64]) -> bool {
        if self.voice_tracks.len() <= voice {
            self.voice_tracks.resize(voice + 1, -1);
        }
        let mut owner = owner;
        if owner.track >= 0 {
            self.voice_tracks[voice] = owner.track;
        } else {
            owner.track = self.voice_tracks[voice];
        }
        let number = self.number(voice, owner.track);
        self.tap(number, owner, left, right);
        self.heard(number)
    }
}

impl Recorded {
    /// Returns an empty recording keeping one sample in every step.
    pub fn new(step: usize) -> Recorded {
        Recorded { step: step.max(1), ..Recorded::default() }
    }

    /// Adds the whole stereo signal of a voice to its channel, from the sound's first frame.
    pub fn add(&mut self, number: usize, owner: Owner, left: &[f64], right: &[f64]) {
        if self.taps.len() <= number {
            self.taps.resize(number + 1, Vec::new());
            self.owners.resize(number + 1, Owner::default());
        }
        self.owners[number] = owner;
        let kept = left.len().div_ceil(self.step);
        let tap = &mut self.taps[number];
        if tap.len() < kept {
            tap.resize(kept, 0);
        }
        for (k, value) in tap.iter_mut().enumerate().take(kept) {
            let at = k * self.step;
            let mono = (left[at] + right.get(at).copied().unwrap_or(0.0)) / 2.0;
            *value = (f64::from(*value) + mono).round().clamp(-32768.0, 32767.0) as i16;
        }
    }

    /// Pads every channel to the same count of kept samples.
    pub fn even(&mut self) {
        let kept = self.taps.iter().map(Vec::len).max().unwrap_or(0);
        for tap in self.taps.iter_mut() {
            tap.resize(kept, 0);
        }
    }
}

/// Returns true when channel number is muted.
pub fn is_muted(muted: &[bool], number: usize) -> bool {
    muted.get(number).copied().unwrap_or(false)
}

/// Output frames per kept sample of a recording at a rate, about 8000 kept samples a second.
pub fn recording_step(rate: u32) -> usize {
    (rate as usize / 8000).max(1)
}

/// Returns the taps of a sound whose channels are those of its file, one sample in every step, and silences the muted channels.
pub fn file_channels(channels: &mut [Vec<i16>], muted: &[bool], step: usize) -> Recorded {
    let step = step.max(1);
    let taps = channels.iter().map(|samples| samples.iter().step_by(step).copied().collect()).collect();
    for (k, samples) in channels.iter_mut().enumerate() {
        if muted.get(k).copied().unwrap_or(false) {
            samples.iter_mut().for_each(|v| *v = 0);
        }
    }
    Recorded { step, taps, owners: vec![Owner::default(); channels.len()] }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_voice_taps_its_number_and_a_track_view_sums_by_track() {
        let mut voices = Channels::new(Unit::Voices, vec![false, true]);
        voices.begin(2);
        let owner = Owner { track: 3, program: 7 };
        assert!(voices.take(0, owner, &[100, 200], &[100, 0]));
        assert!(!voices.take(1, owner, &[10, 10], &[10, 10]));
        assert_eq!(voices.taps[0], vec![100, 100]);
        assert_eq!(voices.owners[1], owner);

        let mut tracks = Channels::new(Unit::Tracks, Vec::new());
        tracks.begin(1);
        tracks.take(0, owner, &[10], &[10]);
        tracks.take(5, owner, &[20], &[20]);
        assert_eq!(tracks.taps[3], vec![30]);
    }

    #[test]
    fn a_recording_keeps_one_sample_in_every_step_across_blocks() {
        let mut view = Channels::recording(Unit::Voices, Vec::new(), 2);
        let owner = Owner::default();
        view.begin(3);
        view.take(0, owner, &[0, 10, 20], &[0, 10, 20]);
        view.begin(3);
        view.take(0, owner, &[30, 40, 50], &[30, 40, 50]);
        // a channel first heard in the second block has its first samples silent
        view.take(1, owner, &[1, 1, 1], &[1, 1, 1]);
        let recorded = view.recorded().unwrap();
        assert_eq!(recorded.taps[0], vec![0, 20, 40]);
        assert_eq!(recorded.taps[1], vec![0, 0, 1]);
    }

    #[test]
    fn a_muted_file_channel_is_silenced_after_being_tapped() {
        let mut channels = vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]];
        let recorded = file_channels(&mut channels, &[false, true], 2);
        assert_eq!(recorded.taps, vec![vec![1, 3], vec![5, 7]]);
        assert_eq!(channels[1], vec![0; 4]);
    }

    #[test]
    fn a_releasing_voice_stays_with_its_last_track() {
        let mut tracks = Channels::new(Unit::Tracks, vec![false, true]);
        tracks.begin(1);
        assert!(!tracks.take(4, Owner { track: 1, program: 0 }, &[1], &[1]));
        // the voice no longer tells its track
        assert!(!tracks.take(4, Owner::default(), &[1], &[1]));
    }

    #[test]
    fn a_voice_of_no_track_stays_in_the_mix_of_a_track_view() {
        let mut tracks = Channels::new(Unit::Tracks, vec![true; 16]);
        tracks.begin(1);
        assert!(tracks.take(0, Owner::default(), &[1], &[1]));
    }
}
