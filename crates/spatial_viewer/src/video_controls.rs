//! Video playback clocks, per-video volume and mute, and the rules for when
//! a video's control strip — play/pause, a timeline, the elapsed/total time
//! and a speaker button with a volume popup — is shown. The strip itself
//! (drawing, placement, where a press landed) lives in `video_strip`.
//!
//! A video's strip is shown while any of these hold, whether or not the
//! video has been started, and whether it plays or is paused:
//! - the video is selected;
//! - one of its sliders is being dragged;
//! - the pointer moved over the video within the last
//!   `VIDEO_CONTROLS_AUTO_HIDE_SECONDS` (hovering the strip itself keeps it
//!   revealed).
//!
//! Merely showing a strip starts nothing: a video gets its clock and decode
//! pipelines on the first play or seek. Clocks outlive their strips, so a
//! video keeps playing after its strip hides and any number of videos can
//! play at once. Play state is the user's intent and only play/pause changes
//! it — a seek keeps it, and a slider drag merely holds the clock still until
//! release.
//!
//! A playing clock runs on wall-clock time and follows its video's sound: it
//! waits while the sound starts, then eases toward where the sound has got
//! to, so picture and sound stay together through frame hitches and output
//! clock drift. A video without sound runs on wall-clock time alone. Every
//! start — the first play, a resume, a seek, a loop wrap — also waits for
//! the picture to show the clock's frame, and the sound is held back until
//! then, so both begin together however long the picture's decode takes to
//! land.
//!
//! How a file plays — volume, mute, tracks, delays, speed, looping — lives
//! in [`MediaSettings`], keyed by file, and is read here every frame. The
//! speaker button toggles mute, and hovering it opens the volume popup,
//! which lingers briefly after the pointer leaves both so a diagonal move
//! onto it does not close it.
//!
//! While the app remembers playback positions, each started video's
//! position is recorded as it plays (see [`remember_playback_positions`])
//! and the video opens there next time, unless it was left near its end.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::window::{CursorMoved, PrimaryWindow};
use spatial_viewer_ui::{
    Action, AudioSettings, ControlInput, PauseMenuState, PlaybackSettings,
    RenderResolutionSettings, UiInputCapture,
};

use crate::audio_stream::{
    AudioClock, AudioClockSample, AudioPlaybackState, SoundChoice, SoundTrack,
};
use crate::axis_gizmo::cursor_over_axis_gizmo;
use crate::components::Components;
use crate::folders::BillboardHover;
use crate::image_loading::{ImageLoadingState, MediaBillboard, BILLBOARD_VIDEO_TEXTURE_SIDE};
use crate::image_morph::{ImageMorph, MORPH_CHANNEL};
use crate::manual_spacing::{cursor_world_ray, nearest_billboard_hit, SelectionState};
use crate::media_probe::{MediaProbe, MediaProbes};
use crate::media_settings::{MediaSettings, VideoFileSettings};
use crate::tier_classifier::BillboardTierStore;
use crate::video_stream::{PlaybackPosition, VideoPlaybackState};
use crate::video_strip::{nearest_strip_hit, VideoStripHitQuery};
use crate::video_texture::{VideoFrameTexture, VideoFrameUploads};
use crate::{ExplorerScene, FlyCamera, RightDragCursorState};

/// How long a strip stays revealed after the pointer last moved over its
/// video. Only pointer motion reveals, so flying past videos with a still
/// cursor never flashes strips up.
pub(crate) const VIDEO_CONTROLS_AUTO_HIDE_SECONDS: f32 = 2.0;

/// Seconds one J/L press seeks the selected videos.
pub(crate) const VIDEO_KEYBOARD_SEEK_SECONDS: f32 = 5.0;

/// Fraction of the slider track width the pointer must cross, measured from
/// where it grabbed the knob, before a knob drag starts moving playback.
/// Keeps a click on the knob from being read as a scrub.
pub(crate) const VIDEO_CONTROLS_DRAG_DEADZONE_NORMALIZED: f32 = 0.015;

/// Shortest length a video plays as, so its timeline stays usable.
const MIN_VIDEO_DURATION_SECONDS: f32 = 1.0;

/// Positions this close to a video's start or end are not remembered: a
/// video left there opens at the start next time.
const VIDEO_RESUME_START_MARGIN_SECONDS: f32 = 1.0;
const VIDEO_RESUME_END_MARGIN_SECONDS: f32 = 5.0;
/// A playing video's remembered position is refreshed this often, so a
/// crash loses at most this much; pausing, unloading and exiting record it
/// exactly.
const VIDEO_RESUME_REFRESH_SECONDS: f32 = 5.0;

/// How long the volume popup stays open after the pointer leaves both it
/// and the speaker button.
const VIDEO_VOLUME_POPUP_LINGER_SECONDS: f32 = 0.35;

/// Seconds over which a playing clock closes the gap to its sound. Long
/// enough to smooth the steps in which the output device consumes sound,
/// short enough that drift never builds up.
const VIDEO_AUDIO_FOLLOW_SECONDS: f32 = 0.3;
/// A gap to the sound larger than this is closed at once instead of eased.
const VIDEO_AUDIO_RESYNC_SECONDS: f32 = 0.25;
/// Longest a starting clock waits for its picture. Past it the clock and its
/// sound start regardless, so a decode that never lands (a stalled ffmpeg)
/// leaves the picture behind instead of silencing the whole video.
const VIDEO_PICTURE_WAIT_MAX_SECONDS: f32 = 2.0;

/// One video's playback clock. Lives in `VideoControlsState` from the first
/// play or seek until the video's billboard unloads.
pub(crate) struct VideoPlaybackClock {
    /// The video's file.
    path: Arc<str>,
    /// What the video's settings are kept under.
    settings_key: Arc<str>,
    /// The media revision the clock runs for.
    primary_rev: u64,
    pub(crate) time_seconds: f32,
    duration_seconds: f32,
    /// Whether `duration_seconds` is the file's, or a stand-in until its
    /// probe tells (see [`VideoControlsState::learn_durations`]). A clock
    /// of unknown length records no position: it cannot tell a position
    /// worth reopening at from one near the end.
    duration_known: bool,
    /// Play intent. Only play/pause changes it: seeks keep it, and a slider
    /// drag holds the clock still without touching it (see
    /// [`VideoControlsState::clock_advancing`]).
    playing: bool,
    /// Bumped on every discontinuous time change — a seek, a scrub step or a
    /// loop wrap — so the sound restarts at the new time.
    pub(crate) seek_generation: u64,
    /// Seconds of playback the clock has waited for its picture since it
    /// last started — creation, a resume, a seek, a loop wrap — until the
    /// picture shows the clock's frame or the wait gives up (see
    /// `VIDEO_PICTURE_WAIT_MAX_SECONDS`). The clock holds still meanwhile,
    /// and its sound is held with it (see [`AudioClockSample::picture_ready`]).
    picture_wait_seconds: Option<f32>,
}

impl VideoPlaybackClock {
    fn matches(&self, billboard: &MediaBillboard) -> bool {
        self.settings_key == billboard.settings_key
            && self.path == billboard.path
            && self.primary_rev == billboard.primary_rev
    }

    /// A paused clock at `start_seconds`. A video of unknown length plays as
    /// one second until its length is learned, and keeps its start time
    /// until then rather than clamping it to that stand-in.
    fn new(
        path: Arc<str>,
        settings_key: Arc<str>,
        primary_rev: u64,
        duration_seconds: Option<f32>,
        start_seconds: f32,
    ) -> Self {
        let start_seconds = start_seconds.max(0.0);
        Self {
            path,
            settings_key,
            primary_rev,
            time_seconds: duration_seconds
                .map_or(start_seconds, |duration| start_seconds.min(duration)),
            duration_seconds: duration_seconds.unwrap_or(1.0),
            duration_known: duration_seconds.is_some(),
            playing: false,
            seek_generation: 0,
            picture_wait_seconds: Some(0.0),
        }
    }

    pub(crate) fn learn_duration(&mut self, duration_seconds: f32) {
        self.duration_seconds = duration_seconds;
        self.duration_known = true;
        self.time_seconds = self.time_seconds.min(duration_seconds);
    }

    pub(crate) fn time_seconds(&self) -> f32 {
        self.time_seconds
    }

    pub(crate) fn normalized_time(&self) -> f32 {
        if self.duration_seconds > 0.0 {
            (self.time_seconds / self.duration_seconds).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// The video's end, once its length is known; the stand-in length of
    /// an unknown one must not clamp, stop or wrap its clock.
    pub(crate) fn end_seconds(&self) -> Option<f32> {
        self.duration_known.then_some(self.duration_seconds)
    }

    fn awaiting_picture(&self) -> bool {
        self.picture_wait_seconds.is_some()
    }

    /// Holds the clock, from its next step, until its picture is ready.
    fn await_picture(&mut self) {
        self.picture_wait_seconds = Some(0.0);
    }

    pub(crate) fn seek_to(&mut self, time_seconds: f32) {
        let end = self.end_seconds().unwrap_or(f32::INFINITY);
        self.time_seconds = time_seconds.clamp(0.0, end);
        self.seek_generation += 1;
        self.await_picture();
    }

    fn at_end(&self) -> bool {
        self.end_seconds()
            .is_some_and(|end| self.time_seconds >= end)
    }

    /// Moves the clock `delta_seconds` of video time on. Past the end a
    /// looping video starts over, and any other stops at the end.
    fn advance(&mut self, delta_seconds: f32, looping: bool) {
        self.time_seconds += delta_seconds;
        let Some(end) = self.end_seconds() else {
            return;
        };
        if self.time_seconds <= end {
            return;
        }
        if looping {
            self.time_seconds %= end.max(0.001);
            self.seek_generation += 1;
            self.await_picture();
        } else {
            self.time_seconds = end;
            self.playing = false;
        }
    }

    /// Advances a playing clock by `delta_seconds` of wall-clock time, at
    /// the file's speed, as its sound directs, once its picture shows the
    /// frame it started at or the wait for it gives up.
    fn follow(
        &mut self,
        delta_seconds: f32,
        settings: &VideoFileSettings,
        audio: AudioClock,
        picture_ready: bool,
    ) {
        if let Some(waited_seconds) = self.picture_wait_seconds {
            let waited_seconds = waited_seconds + delta_seconds;
            if !picture_ready && waited_seconds < VIDEO_PICTURE_WAIT_MAX_SECONDS {
                self.picture_wait_seconds = Some(waited_seconds);
                return;
            }
            self.picture_wait_seconds = None;
        }
        let video_delta = delta_seconds * settings.speed;
        match audio {
            AudioClock::Prerolling => {}
            AudioClock::Free => self.advance(video_delta, settings.looping),
            AudioClock::Playing(audio_seconds) => {
                let gap = audio_seconds - (self.time_seconds + video_delta);
                let correction = if gap.abs() > VIDEO_AUDIO_RESYNC_SECONDS {
                    1.0
                } else {
                    (delta_seconds / VIDEO_AUDIO_FOLLOW_SECONDS).min(1.0)
                };
                self.advance(video_delta + gap * correction, settings.looping);
            }
        }
    }

    /// The position worth reopening the video at; `None` near either end.
    fn resume_point(&self) -> Option<f32> {
        (self.time_seconds >= VIDEO_RESUME_START_MARGIN_SECONDS
            && self.time_seconds <= self.duration_seconds - VIDEO_RESUME_END_MARGIN_SECONDS)
            .then_some(self.time_seconds)
    }

    /// Records where the video is, exactly, as where to reopen it.
    fn remember_position(&self, settings: &mut MediaSettings) {
        if self.duration_known {
            let resume_seconds = self.resume_point();
            settings.update(&self.settings_key, |video| {
                video.resume_seconds = resume_seconds
            });
        }
    }
}

/// Where a slider press landed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ScrubGrab {
    /// On the track, at this normalized position: playback jumps there at
    /// once and follows the pointer from then on.
    Track(f32),
    /// On the knob, at this normalized track position: once the pointer
    /// leaves the deadzone around the grab point, playback follows its
    /// motion with the knob keeping its offset under the pointer, so neither
    /// a click nor the start of a drag jumps playback to the pointer.
    Knob(f32),
}

/// The two sliders on a video's strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StripSlider {
    Timeline,
    Volume,
}

/// A live slider drag. At most one exists, since it follows the held left
/// button.
#[derive(Clone, Debug)]
struct SliderDrag {
    image_id: usize,
    /// What the video's settings are kept under: its volume is a setting.
    path: Arc<str>,
    slider: StripSlider,
    /// Normalized knob position minus pointer position at the grab.
    pointer_offset: f32,
    /// Where a knob grab happened, until the pointer leaves the deadzone.
    deadzone_origin: Option<f32>,
}

/// What a control strip displays for one video.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VideoStripStatus {
    pub normalized_time: f32,
    pub playing: bool,
    pub time_label: String,
    /// Volume slider position; 0 while muted.
    pub volume: f32,
    pub muted: bool,
    pub volume_popup_open: bool,
}

/// The video whose volume popup the pointer last hovered, and how long the
/// popup has left before it closes. At most one exists: it follows the
/// pointer.
#[derive(Clone, Copy, Debug)]
struct VolumePopupHover {
    image_id: usize,
    remaining_seconds: f32,
}

#[derive(Resource, Default)]
pub(crate) struct VideoControlsState {
    clocks: HashMap<usize, VideoPlaybackClock>,
    /// Seconds each hover-revealed strip has left before it hides.
    reveal_seconds: HashMap<usize, f32>,
    volume_popup: Option<VolumePopupHover>,
    drag: Option<SliderDrag>,
}

impl VideoControlsState {
    pub(crate) fn clock_mut(&mut self, image_id: usize) -> &mut VideoPlaybackClock {
        self.clocks.get_mut(&image_id).expect("started video")
    }

    pub(crate) fn clock(&self, image_id: usize) -> Option<&VideoPlaybackClock> {
        self.clocks.get(&image_id)
    }

    /// The video's clock, created paused at `start_seconds` the first time.
    /// Only [`start_video`] calls this, alongside starting the decode
    /// pipelines.
    #[cfg(test)]
    fn start_clock(
        &mut self,
        image_id: usize,
        path: &Arc<str>,
        duration_seconds: Option<f32>,
        start_seconds: f32,
    ) -> &mut VideoPlaybackClock {
        self.start_keyed_clock(image_id, path, path, 0, duration_seconds, start_seconds)
    }

    /// [`Self::start_clock`] for an item whose settings are kept under
    /// `settings_key` and whose media is at revision `primary_rev`.
    pub(crate) fn start_keyed_clock(
        &mut self,
        image_id: usize,
        path: &Arc<str>,
        settings_key: &Arc<str>,
        primary_rev: u64,
        duration_seconds: Option<f32>,
        start_seconds: f32,
    ) -> &mut VideoPlaybackClock {
        self.clocks.entry(image_id).or_insert_with(|| {
            VideoPlaybackClock::new(
                path.clone(),
                settings_key.clone(),
                primary_rev,
                duration_seconds,
                start_seconds,
            )
        })
    }

    /// Videos with a live clock, whether or not their strip is shown.
    pub(crate) fn clock_count(&self) -> usize {
        self.clocks.len()
    }

    /// Video whose timeline the held left button is dragging, if any.
    pub(crate) fn scrubbing_video(&self) -> Option<usize> {
        self.drag
            .as_ref()
            .filter(|drag| drag.slider == StripSlider::Timeline)
            .map(|drag| drag.image_id)
    }

    /// The slider the held left button is dragging, if any.
    pub(crate) fn dragged_slider(&self) -> Option<(usize, StripSlider)> {
        self.drag.as_ref().map(|drag| (drag.image_id, drag.slider))
    }

    /// Opens the video's volume popup, or keeps it open, for another
    /// `VIDEO_VOLUME_POPUP_LINGER_SECONDS`.
    pub(crate) fn hover_volume(&mut self, image_id: usize) {
        self.volume_popup = Some(VolumePopupHover {
            image_id,
            remaining_seconds: VIDEO_VOLUME_POPUP_LINGER_SECONDS,
        });
    }

    /// The popup is hovered (or recently was), or its slider is dragged.
    pub(crate) fn volume_popup_open(&self, image_id: usize) -> bool {
        self.volume_popup
            .is_some_and(|popup| popup.image_id == image_id)
            || self.dragged_slider() == Some((image_id, StripSlider::Volume))
    }

    /// The clock moves at playback rate: it is playing and no slider drag is
    /// holding it.
    pub(crate) fn clock_advancing(&self, image_id: usize) -> bool {
        self.scrubbing_video() != Some(image_id)
            && self.clock(image_id).is_some_and(|clock| clock.playing)
    }

    /// Whether the video's control strip belongs on screen; see the module
    /// docs for the rules.
    pub(crate) fn strip_shown(&self, image_id: usize, selected: bool) -> bool {
        selected
            || self.reveal_seconds.contains_key(&image_id)
            || self
                .drag
                .as_ref()
                .is_some_and(|drag| drag.image_id == image_id)
    }

    /// Reveals the video's strip for another `VIDEO_CONTROLS_AUTO_HIDE_SECONDS`.
    pub(crate) fn reveal(&mut self, image_id: usize) {
        self.reveal_seconds
            .insert(image_id, VIDEO_CONTROLS_AUTO_HIDE_SECONDS);
    }

    /// What the video's strip shows, given how its file plays. A video not
    /// started yet shows where it will open (see
    /// [`VideoFileSettings::opening_seconds`]).
    pub(crate) fn strip_status(
        &self,
        image_id: usize,
        unstarted_duration_seconds: f32,
        remember_position: bool,
        settings: &VideoFileSettings,
    ) -> VideoStripStatus {
        let muted = settings.silent();
        let (normalized_time, playing, time_label) = match self.clock(image_id) {
            Some(clock) => (
                clock.normalized_time(),
                clock.playing,
                format_video_time_label(clock.time_seconds, clock.duration_seconds),
            ),
            None => {
                let opening_seconds = settings.opening_seconds(remember_position);
                (
                    (opening_seconds / unstarted_duration_seconds).clamp(0.0, 1.0),
                    false,
                    format_video_time_label(opening_seconds, unstarted_duration_seconds),
                )
            }
        };
        VideoStripStatus {
            normalized_time,
            playing,
            time_label,
            volume: if muted { 0.0 } else { settings.volume },
            muted,
            volume_popup_open: self.volume_popup_open(image_id),
        }
    }

    pub(crate) fn toggle_playing(&mut self, image_id: usize) {
        if let Some(playing) = self.clock(image_id).map(|clock| !clock.playing) {
            self.set_playing(image_id, playing);
        }
    }

    /// Playing a video that stopped at its end starts it over.
    pub(crate) fn set_playing(&mut self, image_id: usize, playing: bool) {
        if let Some(clock) = self.clocks.get_mut(&image_id) {
            if playing && !clock.playing {
                if clock.at_end() {
                    clock.seek_to(0.0);
                }
                clock.await_picture();
            }
            clock.playing = playing;
        }
    }

    pub(crate) fn seek_by(&mut self, image_id: usize, delta_seconds: f32) {
        if let Some(clock) = self.clocks.get_mut(&image_id) {
            let time_seconds = clock.time_seconds + delta_seconds;
            clock.seek_to(time_seconds);
        }
    }

    /// Starts a timeline drag on a started video. Playback intent is
    /// untouched: the clock just holds still until [`Self::end_slider_drag`].
    pub(crate) fn begin_scrub(&mut self, image_id: usize, grab: ScrubGrab) {
        let Some(clock) = self.clocks.get_mut(&image_id) else {
            return;
        };
        let (pointer_offset, deadzone_origin) = match grab {
            ScrubGrab::Track(normalized) => {
                clock.seek_to(clock.duration_seconds * normalized.clamp(0.0, 1.0));
                (0.0, None)
            }
            ScrubGrab::Knob(normalized) => {
                let normalized = normalized.clamp(0.0, 1.0);
                (clock.normalized_time() - normalized, Some(normalized))
            }
        };
        self.drag = Some(SliderDrag {
            image_id,
            path: clock.settings_key.clone(),
            slider: StripSlider::Timeline,
            pointer_offset,
            deadzone_origin,
        });
    }

    /// Sets the volume of the video in file `path` from a press on its
    /// volume slider, unmuting it, and keeps following the pointer. Needs
    /// no clock: a volume set before the video starts applies once it does.
    pub(crate) fn begin_volume_drag(
        &mut self,
        image_id: usize,
        path: &Arc<str>,
        normalized: f32,
        settings: &mut MediaSettings,
    ) {
        settings.update(path, |video| video.set_volume(normalized));
        self.drag = Some(SliderDrag {
            image_id,
            path: path.clone(),
            slider: StripSlider::Volume,
            pointer_offset: 0.0,
            deadzone_origin: None,
        });
    }

    /// Follows the dragging pointer's normalized position along the dragged
    /// slider.
    pub(crate) fn drag_slider_to(&mut self, normalized: f32, settings: &mut MediaSettings) {
        let Some(drag) = self.drag.as_mut() else {
            return;
        };
        if let Some(origin) = drag.deadzone_origin {
            if (normalized - origin).abs() < VIDEO_CONTROLS_DRAG_DEADZONE_NORMALIZED {
                return;
            }
            drag.deadzone_origin = None;
        }
        let position = (normalized + drag.pointer_offset).clamp(0.0, 1.0);
        match drag.slider {
            StripSlider::Timeline => {
                let Some(clock) = self.clocks.get_mut(&drag.image_id) else {
                    return;
                };
                let time_seconds = clock.duration_seconds * position;
                if (time_seconds - clock.time_seconds).abs() > f32::EPSILON {
                    clock.seek_to(time_seconds);
                }
            }
            StripSlider::Volume => settings.update(&drag.path, |video| video.set_volume(position)),
        }
    }

    /// Releases the slider; a playing video resumes from where it was left.
    /// A released volume slider's popup lingers as if just hovered, rather
    /// than closing under the pointer.
    pub(crate) fn end_slider_drag(&mut self) {
        if let Some(drag) = self.drag.take() {
            if drag.slider == StripSlider::Volume {
                self.hover_volume(drag.image_id);
            }
        }
    }

    /// Moves every playing clock `delta_seconds` of wall-clock time forward,
    /// at its file's speed, as the sound `audio_clock` reports for it
    /// directs, once `shows_frame_at` says its video shows the frame for the
    /// clock's time.
    fn advance_clocks(
        &mut self,
        delta_seconds: f32,
        settings: &MediaSettings,
        audio_clock: impl Fn(usize, u64) -> AudioClock,
        shows_frame_at: impl Fn(usize, f32) -> bool,
    ) {
        let scrubbing = self.scrubbing_video();
        for (&image_id, clock) in &mut self.clocks {
            if clock.playing && scrubbing != Some(image_id) {
                let audio = audio_clock(image_id, clock.seek_generation);
                let picture_ready = shows_frame_at(image_id, clock.time_seconds);
                clock.follow(
                    delta_seconds,
                    &settings.video(&clock.settings_key),
                    audio,
                    picture_ready,
                );
            }
        }
    }

    /// Records where every started video is, exactly, as where to reopen it.
    fn remember_positions(&self, settings: &mut MediaSettings) {
        for (_, clock) in self.clock_per_file() {
            clock.remember_position(settings);
        }
    }

    /// One started clock per file, the one with the lowest image id: a file
    /// a catalog shows twice has one remembered position, and the two
    /// clocks must not take turns overwriting it.
    fn clock_per_file(&self) -> impl Iterator<Item = (usize, &VideoPlaybackClock)> {
        let mut per_file: HashMap<&str, (usize, &VideoPlaybackClock)> = HashMap::new();
        for (&image_id, clock) in &self.clocks {
            per_file
                .entry(&clock.settings_key)
                .and_modify(|kept| {
                    if image_id < kept.0 {
                        *kept = (image_id, clock);
                    }
                })
                .or_insert((image_id, clock));
        }
        per_file.into_values()
    }

    /// Gives clocks started before their length was known the length their
    /// file's probe found.
    fn learn_durations(&mut self, probes: &MediaProbes) {
        for clock in self.clocks.values_mut() {
            if clock.duration_known {
                continue;
            }
            let probed = probes
                .info(&clock.settings_key)
                .and_then(|info| info.duration_seconds);
            if let Some(duration_seconds) = probed {
                clock.learn_duration(duration_seconds.max(MIN_VIDEO_DURATION_SECONDS));
            }
        }
    }

    pub(crate) fn tick_reveals(&mut self, delta_seconds: f32) {
        self.reveal_seconds.retain(|_, remaining| {
            *remaining -= delta_seconds;
            *remaining > 0.0
        });
        if let Some(popup) = self.volume_popup.as_mut() {
            popup.remaining_seconds -= delta_seconds;
            if popup.remaining_seconds <= 0.0 {
                self.volume_popup = None;
            }
        }
    }

    /// Drops the playback state held for a video whose billboard unloaded;
    /// how its file plays is kept in [`MediaSettings`].
    fn forget(&mut self, image_id: usize) {
        self.clocks.remove(&image_id);
        self.reveal_seconds.remove(&image_id);
        if self
            .drag
            .as_ref()
            .is_some_and(|drag| drag.image_id == image_id)
        {
            self.drag = None;
        }
        if self
            .volume_popup
            .is_some_and(|popup| popup.image_id == image_id)
        {
            self.volume_popup = None;
        }
    }
}

/// Marks every part of a control strip that is hit tested or updated per
/// video, naming the video it belongs to.
#[derive(Component, Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum VideoControlsOwner {
    Billboard(usize),
    Morph,
}

/// Starting playback touches the clock and both decode pipelines at once;
/// bundled so every entry point (strip presses, the keyboard) starts a video
/// the same way.
#[derive(SystemParam)]
pub(crate) struct VideoPlaybackControl<'w> {
    controls: ResMut<'w, VideoControlsState>,
    video_playback: ResMut<'w, VideoPlaybackState>,
    audio_playback: ResMut<'w, AudioPlaybackState>,
    probes: ResMut<'w, MediaProbes>,
    media_settings: ResMut<'w, MediaSettings>,
    playback_settings: Res<'w, PlaybackSettings>,
    scene: Res<'w, ExplorerScene>,
    components: Option<ResMut<'w, Components>>,
}

impl VideoPlaybackControl<'_> {
    /// Whether nothing can play for want of FFmpeg, which the user is then
    /// told.
    pub(crate) fn lacks_ffmpeg(&mut self) -> bool {
        let components = self.components.as_deref_mut();
        components.is_some_and(Components::stops_video)
    }

    pub(crate) fn state(&self) -> &VideoControlsState {
        &self.controls
    }

    /// The controls together with the per-file settings a volume change
    /// writes.
    pub(crate) fn state_and_settings(&mut self) -> (&mut VideoControlsState, &mut MediaSettings) {
        (&mut self.controls, &mut self.media_settings)
    }

    pub(crate) fn media_settings_mut(&mut self) -> &mut MediaSettings {
        &mut self.media_settings
    }

    /// Starts the video (see [`start_video`]), then hands back the state so
    /// the caller can act on its clock.
    pub(crate) fn started(&mut self, billboard: &MediaBillboard) -> &mut VideoControlsState {
        start_video(
            VideoStart {
                controls: &mut self.controls,
                video_playback: &mut self.video_playback,
                audio_playback: Some(&mut *self.audio_playback),
                probes: &mut self.probes,
                media_settings: &self.media_settings,
                remember_position: self.playback_settings.remember_position,
            },
            billboard,
            self.scene.max_texture_side,
        );
        &mut self.controls
    }
}

/// Everything starting a video touches.
pub(crate) struct VideoStart<'a> {
    pub controls: &'a mut VideoControlsState,
    pub video_playback: &'a mut VideoPlaybackState,
    pub audio_playback: Option<&'a mut AudioPlaybackState>,
    pub probes: &'a mut MediaProbes,
    pub media_settings: &'a MediaSettings,
    pub remember_position: bool,
}

/// Ensures the video has a clock — paused where it was left when positions
/// are remembered, else at 0:00 — a probe of its file, and running decode
/// pipelines. Every entry point that starts a video goes through here.
pub(crate) fn start_video(start: VideoStart, billboard: &MediaBillboard, max_texture_side: u32) {
    let image_id = billboard.image_id;
    match start.controls.clock(image_id) {
        Some(clock) if clock.matches(billboard) => return,
        // The host replaced the media: what played is not what plays now.
        Some(_) => start.controls.forget(image_id),
        None => {}
    }
    start
        .probes
        .request(&billboard.settings_key, Path::new(&*billboard.path));
    // The catalog's length, else the probe's if the file was probed before.
    let duration_seconds = billboard
        .duration_seconds
        .or_else(|| {
            start
                .probes
                .info(&billboard.settings_key)
                .and_then(|info| info.duration_seconds)
        })
        .map(|duration| duration.max(MIN_VIDEO_DURATION_SECONDS));
    start.video_playback.activate_revision(
        image_id,
        &*billboard.path,
        billboard.primary_rev,
        max_texture_side.min(BILLBOARD_VIDEO_TEXTURE_SIDE),
    );
    if let Some(audio_playback) = start.audio_playback {
        audio_playback.activate_revision(image_id, &*billboard.path, billboard.primary_rev);
    }
    let start_seconds = start
        .media_settings
        .video(&billboard.settings_key)
        .opening_seconds(start.remember_position);
    start.controls.start_keyed_clock(
        image_id,
        &billboard.path,
        &billboard.settings_key,
        billboard.primary_rev,
        duration_seconds,
        start_seconds,
    );
}

/// What a video billboard's still frame — the one it shows while it has no
/// playing frame — is decoded at.
#[derive(SystemParam)]
pub(crate) struct VideoStillTimes<'w> {
    controls: Res<'w, VideoControlsState>,
    media_settings: Res<'w, MediaSettings>,
    playback_settings: Res<'w, PlaybackSettings>,
}

impl VideoStillTimes<'_> {
    /// Where the video's clock stands, else where it will open, so the
    /// still shows the frame playback continues from.
    pub(crate) fn still_seconds(&self, image_id: usize, settings_key: &str) -> f32 {
        self.controls.clock(image_id).map_or_else(
            || {
                self.media_settings
                    .video(settings_key)
                    .opening_seconds(self.playback_settings.remember_position)
            },
            VideoPlaybackClock::time_seconds,
        )
    }
}

/// Optional variant of [`VideoStillTimes`] for systems that also run in
/// minimal unit-test worlds without video playback resources.
#[derive(SystemParam)]
pub(crate) struct OptionalVideoStillTimes<'w> {
    controls: Option<Res<'w, VideoControlsState>>,
    media_settings: Option<Res<'w, MediaSettings>>,
    playback_settings: Option<Res<'w, PlaybackSettings>>,
}

impl OptionalVideoStillTimes<'_> {
    pub(crate) fn still_seconds(&self, image_id: usize, settings_key: &str) -> f32 {
        if let Some(clock) = self.controls.as_deref().and_then(|c| c.clock(image_id)) {
            return clock.time_seconds();
        }
        let remember = self
            .playback_settings
            .as_deref()
            .is_some_and(|p| p.remember_position);
        self.media_settings
            .as_deref()
            .map_or(0.0, |m| m.video(settings_key).opening_seconds(remember))
    }
}

/// Playback length of a video billboard; an unknown duration plays as one
/// second rather than breaking the slider.
pub(crate) fn video_duration_seconds(billboard: &MediaBillboard) -> f32 {
    billboard
        .duration_seconds
        .unwrap_or(1.0)
        .max(MIN_VIDEO_DURATION_SECONDS)
}

/// Whether a billboard gets a control strip this frame. Hidden billboards
/// (sliced away or behind the camera) never do.
pub(crate) fn video_strip_wanted(
    controls: &VideoControlsState,
    selection: &SelectionState,
    billboard: &MediaBillboard,
    visibility: &Visibility,
) -> bool {
    billboard.is_video
        && *visibility != Visibility::Hidden
        && controls.strip_shown(
            billboard.image_id,
            selection.is_selected(billboard.image_id),
        )
}

/// Stops the videos whose billboards unloaded, recording where they were
/// left first, and those with neither a picture nor a sound to play, which
/// playing them again then gives another try.
pub(crate) fn clear_stale_video_controls(
    mut controls_state: ResMut<VideoControlsState>,
    mut video_playback: ResMut<VideoPlaybackState>,
    mut audio_playback: ResMut<AudioPlaybackState>,
    playback_settings: Res<PlaybackSettings>,
    mut media_settings: ResMut<MediaSettings>,
    billboard_query: Query<&MediaBillboard>,
) {
    if controls_state.clocks.is_empty() && controls_state.reveal_seconds.is_empty() {
        return;
    }
    let existing: HashMap<_, _> = billboard_query
        .iter()
        .map(|billboard| (billboard.image_id, billboard))
        .collect();
    let stale: Vec<_> =
        controls_state
            .clocks
            .iter()
            .filter(|(id, clock)| {
                existing
                    .get(id)
                    .is_none_or(|billboard| !clock.matches(billboard))
                    || (video_playback.has_failed(**id) && !audio_playback.may_sound(**id))
            })
            .map(|(&id, _)| id)
            .chain(
                controls_state.reveal_seconds.keys().copied().filter(|id| {
                    !controls_state.clocks.contains_key(id) && !existing.contains_key(id)
                }),
            )
            .collect();
    for image_id in stale {
        if let (true, Some(clock)) = (
            playback_settings.remember_position,
            controls_state.clock(image_id),
        ) {
            clock.remember_position(&mut media_settings);
        }
        controls_state.forget(image_id);
        video_playback.deactivate(image_id);
        audio_playback.deactivate(image_id);
    }
}

/// Ends a slider drag once the left button is released (or the pause menu
/// opens), before the strip reads this frame's pointer.
pub(crate) fn release_slider_drag(
    input: ControlInput,
    pause_menu: Res<PauseMenuState>,
    mut controls_state: ResMut<VideoControlsState>,
    mut morph: ResMut<ImageMorph>,
) {
    if pause_menu.paused || !input.pressed(Action::Select) {
        controls_state.end_slider_drag();
        if let Some(video) = morph.video_mut() {
            video.controls.end_slider_drag();
        }
    }
}

/// Counts down hover reveals and reveals the video under a moving pointer,
/// or under the look crosshair while the view is dragged. Only the nearest
/// billboard under the pointer counts, so an image in front of a video
/// shields it, and a strip in front of a video shields it too: hovering a
/// strip is handled by the strip.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reveal_hovered_videos(
    time: Res<Time>,
    right_drag: Res<RightDragCursorState>,
    mut cursor_moved: MessageReader<CursorMoved>,
    pause_menu: Res<PauseMenuState>,
    ui_capture: Res<UiInputCapture>,
    render_resolution: Res<RenderResolutionSettings>,
    scene: Res<ExplorerScene>,
    mut controls_state: ResMut<VideoControlsState>,
    window_query: Query<&Window, With<PrimaryWindow>>,
    camera_query: Query<(&Camera, &GlobalTransform), With<FlyCamera>>,
    billboards: Query<(&MediaBillboard, &GlobalTransform, &Visibility)>,
    strip_parts: VideoStripHitQuery,
    mut morph: ResMut<ImageMorph>,
) {
    controls_state.tick_reveals(time.delta_secs());
    // A look drag sweeps the scene under the parked pointer, which moves it
    // over the scene as much as moving the pointer does.
    let pointer_moved = cursor_moved.read().count() > 0 || right_drag.look_dragging();
    if !pointer_moved || pause_menu.paused || ui_capture.blocks_world_clicks() {
        return;
    }
    let Ok(window) = window_query.single() else {
        return;
    };
    if cursor_over_axis_gizmo(window) {
        return;
    }
    let Ok((camera, camera_global)) = camera_query.single() else {
        return;
    };
    let Some((ray_origin, ray_direction)) =
        cursor_world_ray(window, camera, camera_global, &render_resolution)
    else {
        return;
    };
    if let Some(video) = morph.video_mut() {
        video.controls.reveal(MORPH_CHANNEL);
        return;
    }
    let Some(hit) = nearest_billboard_hit(
        ray_origin,
        ray_direction,
        scene.billboard_world_size,
        &billboards,
    ) else {
        return;
    };
    if nearest_strip_hit(ray_origin, ray_direction, &strip_parts, Some(hit.distance)).is_some() {
        return;
    }
    let image_id = hit.image_id;
    let is_video = billboards
        .iter()
        .any(|(billboard, _, _)| billboard.image_id == image_id && billboard.is_video);
    if is_video {
        controls_state.reveal(image_id);
    }
}

/// YouTube-style keys for the video under the pointer, or else the selected
/// videos: K plays/pauses them (pausing all when any is playing), J and L
/// seek back and forward. Space is taken by flying up.
pub(crate) fn handle_video_keyboard(
    input: ControlInput,
    pause_menu: Res<PauseMenuState>,
    selection: Res<SelectionState>,
    hover: Res<BillboardHover>,
    billboards: Query<&MediaBillboard>,
    mut playback: VideoPlaybackControl,
    mut morph: ResMut<ImageMorph>,
) {
    if pause_menu.paused {
        return;
    }
    let toggle = input.just_pressed(Action::PlayPause);
    let seek_steps = i32::from(input.just_pressed(Action::SeekForward))
        - i32::from(input.just_pressed(Action::SeekBack));
    if !toggle && seek_steps == 0 {
        return;
    }
    if let Some(video) = morph.video_mut() {
        video.controls.reveal(MORPH_CHANNEL);
        if toggle {
            video.controls.toggle_playing(MORPH_CHANNEL);
        }
        if seek_steps != 0 {
            video.controls.seek_by(
                MORPH_CHANNEL,
                seek_steps as f32 * VIDEO_KEYBOARD_SEEK_SECONDS,
            );
        }
        return;
    }
    let hovered_video = billboards
        .iter()
        .find(|billboard| billboard.is_video && hover.image_id() == Some(billboard.image_id));
    let selected_videos: Vec<&MediaBillboard> = match hovered_video {
        Some(hovered) => vec![hovered],
        None => billboards
            .iter()
            .filter(|billboard| billboard.is_video && selection.is_selected(billboard.image_id))
            .collect(),
    };
    if !selected_videos.is_empty() && playback.lacks_ffmpeg() {
        return;
    }
    if toggle {
        let any_playing = selected_videos.iter().any(|billboard| {
            playback
                .state()
                .clock(billboard.image_id)
                .is_some_and(|clock| clock.playing)
        });
        for billboard in &selected_videos {
            playback
                .started(billboard)
                .set_playing(billboard.image_id, !any_playing);
        }
    }
    if seek_steps != 0 {
        let delta_seconds = seek_steps as f32 * VIDEO_KEYBOARD_SEEK_SECONDS;
        for billboard in &selected_videos {
            playback
                .started(billboard)
                .seek_by(billboard.image_id, delta_seconds);
        }
    }
}

/// Runs on real time: virtual time drops whatever a long frame exceeds its
/// maximum delta by, which the sound playing on regardless never does.
pub(crate) fn advance_video_clocks(
    real_time: Res<Time<Real>>,
    pause_menu: Res<PauseMenuState>,
    audio_playback: Res<AudioPlaybackState>,
    video_playback: Res<VideoPlaybackState>,
    probes: Res<MediaProbes>,
    media_settings: Res<MediaSettings>,
    mut controls_state: ResMut<VideoControlsState>,
) {
    controls_state.learn_durations(&probes);
    if !pause_menu.paused {
        controls_state.advance_clocks(
            real_time.delta_secs(),
            &media_settings,
            |image_id, seek_generation| audio_playback.clock(image_id, seek_generation),
            |image_id, time_seconds| video_playback.shows_frame_at(image_id, time_seconds),
        );
    }
}

/// Keeps every video's audio sink following its clock: advancing starts
/// sound at the current position, pausing (a slider drag and the pause menu
/// included) silences it, and a seek, a loop wrap or new track settings
/// restart it at the new time.
pub(crate) fn sync_video_audio(
    controls_state: Res<VideoControlsState>,
    pause_menu: Res<PauseMenuState>,
    audio_settings: Res<AudioSettings>,
    probes: Res<MediaProbes>,
    media_settings: Res<MediaSettings>,
    mut audio_playback: ResMut<AudioPlaybackState>,
) {
    audio_playback.set_master_volume(audio_settings.volume());
    let controls = &*controls_state;
    audio_playback.follow_locations(controls.clocks.iter().filter_map(|(&image_id, clock)| {
        let path = Path::new(&*clock.path);
        let info = probes.info(&clock.settings_key)?;
        Some((image_id, info.audio_location(path)))
    }));
    audio_playback.sync(controls.clocks.iter().map(|(&image_id, clock)| {
        let settings = media_settings.video(&clock.settings_key);
        AudioClockSample {
            image_id,
            time_seconds: clock.time_seconds,
            playing: controls.clock_advancing(image_id) && !pause_menu.paused,
            seek_generation: clock.seek_generation,
            picture_ready: !clock.awaiting_picture(),
            gain: settings.output_gain(),
            play_until_seconds: None,
            sound: if clock.path.is_empty()
                && matches!(probes.get(&clock.settings_key), Some(MediaProbe::Failed))
            {
                SoundChoice::Silent
            } else {
                sound_choice(probes.get(&clock.settings_key), &settings)
            },
        }
    }));
}

/// The sound a file's settings pick, once its probe says what it holds.
pub(crate) fn sound_choice(
    probe: Option<&MediaProbe>,
    settings: &VideoFileSettings,
) -> SoundChoice {
    let track = |stream_index| {
        SoundChoice::Track(SoundTrack {
            stream_index,
            delay_seconds: settings.audio_delay_seconds(),
            speed: settings.speed,
        })
    };
    match probe {
        None | Some(MediaProbe::Pending) => SoundChoice::Pending,
        // Unprobed, ffmpeg picks a track, and finds none if there is none.
        Some(MediaProbe::Failed) => track(None),
        Some(MediaProbe::Ready(info)) => match settings.audio_track(info) {
            Some(audio) => track(Some(audio.stream_index)),
            None => SoundChoice::Silent,
        },
    }
}

/// Keeps each started video's remembered position current while the app
/// remembers positions: exactly once it stops moving, and every
/// `VIDEO_RESUME_REFRESH_SECONDS` of playback while it plays.
pub(crate) fn remember_playback_positions(
    controls_state: Res<VideoControlsState>,
    playback_settings: Res<PlaybackSettings>,
    mut media_settings: ResMut<MediaSettings>,
) {
    if !playback_settings.remember_position {
        return;
    }
    for (image_id, clock) in controls_state.clock_per_file() {
        if !clock.duration_known {
            continue;
        }
        let resume_seconds = clock.resume_point();
        let remembered = media_settings.video(&clock.settings_key).resume_seconds;
        let stale = match (remembered, resume_seconds) {
            (Some(remembered), Some(current)) if controls_state.clock_advancing(image_id) => {
                (current - remembered).abs() >= VIDEO_RESUME_REFRESH_SECONDS
            }
            (remembered, current) => remembered != current,
        };
        if stale {
            media_settings.update(&clock.settings_key, |video| {
                video.resume_seconds = resume_seconds
            });
        }
    }
}

/// Records every started video's exact position as the app closes, before
/// the settings are written (see `save_media_settings_on_exit`).
pub(crate) fn remember_positions_on_exit(
    mut exit: MessageReader<AppExit>,
    controls_state: Res<VideoControlsState>,
    playback_settings: Res<PlaybackSettings>,
    mut media_settings: ResMut<MediaSettings>,
) {
    if exit.read().count() > 0 && playback_settings.remember_position {
        controls_state.remember_positions(&mut media_settings);
    }
}

/// Writes each playing video's frame for its clock into its billboard's
/// [`VideoFrameTexture`] (see [`crate::video_texture`]). The material is
/// pointed at a new texture, along with the first frame written into it,
/// only when the billboard's surface does not draw one of the frame's size;
/// later frames overwrite it in place.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_video_playback_frame(
    mut commands: Commands,
    controls: Res<VideoControlsState>,
    probes: Res<MediaProbes>,
    media_settings: Res<MediaSettings>,
    mut video_playback: ResMut<VideoPlaybackState>,
    mut billboard_query: Query<(Entity, &mut MediaBillboard, Option<&mut VideoFrameTexture>)>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut frame_uploads: ResMut<VideoFrameUploads>,
    mut loading: Option<ResMut<ImageLoadingState>>,
    mut tiers: ResMut<BillboardTierStore>,
    mut held_size: Local<Option<(usize, UVec2)>>,
) {
    // New bounds move the strip, and with it a slider that is read off a held
    // pointer. They wait until it is let go of, which needs no new frame.
    let dragged = controls.dragged_slider().map(|(image_id, _)| image_id);
    let released = held_size.take_if(|(image_id, _)| dragged != Some(*image_id));
    if controls.clocks.is_empty() {
        return;
    }
    for (entity, mut billboard, frame_texture) in &mut billboard_query {
        let image_id = billboard.image_id;
        if let Some((_, size)) = released.filter(|(released, _)| *released == image_id) {
            billboard.source_size = Some(size);
        }
        let Some(clock) = controls.clocks.get(&image_id) else {
            continue;
        };
        let Some(probe) = probes.get(&clock.settings_key) else {
            continue;
        };
        let subtitles = probe.info().and_then(|info| {
            media_settings
                .video(&clock.settings_key)
                .subtitle_burn(info)
        });
        let Some(frame) = video_playback.take_frame_for_time(
            image_id,
            PlaybackPosition {
                time_seconds: clock.time_seconds,
                advancing: controls.clock_advancing(image_id),
            },
            probe,
            subtitles,
        ) else {
            continue;
        };
        let at_target = video_playback.shows_frame_at(image_id, clock.time_seconds);
        let assets = &mut billboard.surface_assets;
        let drawn_texture = frame_texture.and_then(|frame_texture| {
            let texture = assets.texture_handle.as_ref()?;
            frame_texture
                .is(texture, frame.side)
                .then_some((texture, frame_texture))
        });
        let (texture, refresh_geometry) = match drawn_texture {
            Some((texture, mut frame_texture)) => {
                let refresh =
                    frame_texture.needs_geometry_refresh(clock.seek_generation, at_target);
                (texture.clone(), refresh)
            }
            None => {
                let Some(material) = assets
                    .material_handle
                    .as_ref()
                    .and_then(|material_handle| materials.get_mut(material_handle))
                else {
                    continue;
                };
                let (frame_texture, texture) = VideoFrameTexture::reserve(
                    &images,
                    frame.side,
                    at_target.then_some(clock.seek_generation),
                );
                material.base_color_texture = Some(texture.clone());
                assets.texture_handle = Some(texture.clone());
                // Playback frames already include their letterbox padding.
                // A cropped poster's child transform would shrink them twice.
                if let Some(surface) = assets.entity {
                    commands.entity(surface).insert(Transform::IDENTITY);
                }
                commands.entity(entity).insert(frame_texture);
                let frame_bytes = frame.side as usize * frame.side as usize * 4;
                if let Some(loading) = loading.as_deref_mut() {
                    loading.update_resident_video_texture(
                        image_id,
                        texture.clone(),
                        frame_bytes,
                        &mut images,
                    );
                }
                tiers.set_resident_hero_bytes(image_id, frame_bytes);
                (texture, true)
            }
        };
        let video = probe.info().and_then(|info| info.video.as_ref());
        let probed_size = video.map(|video| UVec2::new(video.width, video.height));
        // Transparency of the video's own cannot be told from padding, so the
        // bounds of a stream with an alpha channel only follow a seek. They
        // would chase whatever moves in it otherwise.
        let picture_size = if video.is_some_and(|video| video.opaque) {
            frame.opaque_stream_picture_size(probed_size)
        } else if refresh_geometry {
            frame.video_picture_size(probed_size)
        } else {
            None
        };
        if let Some(size) = picture_size {
            if dragged == Some(image_id) {
                *held_size = Some((image_id, size));
            } else if billboard.source_size != Some(size) {
                billboard.source_size = Some(size);
            }
        }
        frame_uploads.queue(&texture, frame);
    }
}

/// Where the ray crosses `transform`'s local XY plane, in local coordinates.
/// `None` when the ray runs along the plane or away from it.
pub(crate) fn ray_plane_hit(
    ray_origin: Vec3,
    ray_direction: Vec3,
    transform: &GlobalTransform,
) -> Option<Vec2> {
    let inverse = transform.to_matrix().inverse();
    let local_origin = inverse.transform_point3(ray_origin);
    let local_direction = inverse.transform_vector3(ray_direction);
    if local_direction.z.abs() <= f32::EPSILON {
        return None;
    }
    let local_distance = -local_origin.z / local_direction.z;
    if local_distance < 0.0 {
        return None;
    }
    let local_hit = (local_origin + local_direction * local_distance).truncate();
    // A degenerate (zero-scale) transform has no inverse; its NaNs would
    // slip through every comparison a caller makes.
    local_hit.is_finite().then_some(local_hit)
}

/// Where the ray crosses the rectangle with `half_extents` in `transform`'s
/// local XY plane: the world distance along the ray and the local hit point.
pub(crate) fn ray_rect_hit(
    ray_origin: Vec3,
    ray_direction: Vec3,
    transform: &GlobalTransform,
    half_extents: Vec2,
) -> Option<(f32, Vec2)> {
    let local_hit = ray_plane_hit(ray_origin, ray_direction, transform)?;
    if local_hit.x.abs() > half_extents.x || local_hit.y.abs() > half_extents.y {
        return None;
    }
    let world_hit = transform.transform_point(local_hit.extend(0.0));
    Some(((world_hit - ray_origin).length(), local_hit))
}

pub(crate) fn format_video_time_label(elapsed_seconds: f32, duration_seconds: f32) -> String {
    format!(
        "{} / {}",
        format_seconds_mmss(elapsed_seconds),
        format_seconds_mmss(duration_seconds)
    )
}

pub(crate) fn format_seconds_mmss(seconds: f32) -> String {
    let total_seconds = seconds.max(0.0).round() as u64;
    let hours = total_seconds / 3600;
    let minutes = (total_seconds % 3600) / 60;
    let secs = total_seconds % 60;
    if hours > 0 {
        format!("{hours}:{minutes:02}:{secs:02}")
    } else {
        format!("{minutes}:{secs:02}")
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::media_probe::{MediaInfo, MediaTrack};

    const VIDEO: usize = 7;
    const PATH: &str = "clip.mp4";

    fn path() -> Arc<str> {
        PATH.into()
    }

    fn state_with_playing_video() -> VideoControlsState {
        let mut state = VideoControlsState::default();
        state.start_clock(VIDEO, &path(), Some(10.0), 0.0).playing = true;
        state
    }

    /// The folder of rotated clips, or `None` where they cannot be played.
    fn rotation_fixtures() -> Option<PathBuf> {
        if !["ffmpeg", "ffprobe"].into_iter().all(|program| {
            std::process::Command::new(program)
                .arg("-version")
                .output()
                .is_ok_and(|output| output.status.success())
        }) {
            eprintln!("Skipping video playback test without ffmpeg and ffprobe");
            return None;
        }
        bevy::tasks::AsyncComputeTaskPool::get_or_init(|| {
            bevy::tasks::TaskPoolBuilder::new().num_threads(2).build()
        });
        Some(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/video-rotation"))
    }

    /// An app that plays the clip at `path` on the billboard it returns, which
    /// the catalog lists at 320x180.
    fn app_playing(path: PathBuf, probed: bool, duration_seconds: f32) -> (App, Entity) {
        use crate::image_loading::BillboardSurfaceAssets;
        use crate::media_probe::receive_media_probes;

        let key: Arc<str> = path.to_str().unwrap().into();
        let duration = Some(duration_seconds);
        let mut probes = MediaProbes::default();
        let missing = path.with_file_name("unreadable.mp4");
        probes.request(&key, if probed { &path } else { &missing });
        let mut controls = VideoControlsState::default();
        controls.start_clock(VIDEO, &key, duration, 0.0);
        let mut playback = VideoPlaybackState::default();
        playback.activate(VIDEO, path, 128);
        let mut app = App::new();
        app.insert_resource(probes)
            .insert_resource(controls)
            .insert_resource(playback)
            .insert_resource(MediaSettings::in_memory())
            .init_resource::<VideoFrameUploads>()
            .init_resource::<BillboardTierStore>()
            .init_resource::<Assets<Image>>()
            .init_resource::<Assets<StandardMaterial>>()
            .add_systems(
                Update,
                (receive_media_probes, apply_video_playback_frame).chain(),
            );

        let world = app.world_mut();
        let material = world
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial::default());
        let poster_crop = Transform::from_scale(Vec3::new(1.0, 0.5625, 1.0));
        let surface = world.spawn(poster_crop).id();
        let billboard = world
            .spawn(MediaBillboard {
                image_id: VIDEO,
                point_key: None,
                primary_rev: 0,
                settings_key: key.clone(),
                path: key,
                is_video: true,
                duration_seconds: duration,
                source_size: Some(UVec2::new(320, 180)),
                texture_side: 128,
                surface_assets: BillboardSurfaceAssets {
                    entity: Some(surface),
                    material_handle: Some(material),
                    texture_handle: None,
                },
            })
            .id();
        (app, billboard)
    }

    /// The part of the last frame the billboard was given that has a picture.
    fn picture_in_frame(world: &World, billboard: Entity) -> (URect, u32) {
        let billboard = world.get::<MediaBillboard>(billboard).unwrap();
        let texture = billboard.surface_assets.texture_handle.as_ref().unwrap();
        let (pixels, side) = world
            .resource::<VideoFrameUploads>()
            .queued_pixels(texture)
            .unwrap();
        let picture = crate::media_decode::DecodedImage::video_letterboxed(side, pixels.to_vec())
            .atlas_content
            .expect("a fixture frame has visible pixels");
        (picture, side)
    }

    /// Checks the picking bounds and the control strip against the pixels of
    /// the last frame.
    fn assert_bounds_fit_the_frame(world: &World, billboard: Entity, name: &str) {
        use crate::video_strip_layout::{place_strip_on_picture, STRIP_HEIGHT};

        let (picture, side) = picture_in_frame(world, billboard);
        let picture_extents = picture.size().as_vec2() / side as f32;
        let billboard = world.get::<MediaBillboard>(billboard).unwrap();
        let half_extents = billboard.content_half_extents(2.0);
        assert_eq!(half_extents, picture_extents, "playback frame for {name}");
        let hit = |x, y| {
            ray_rect_hit(
                Vec3::new(x, y, 1.0),
                Vec3::NEG_Z,
                &GlobalTransform::IDENTITY,
                half_extents,
            )
            .is_some()
        };
        let landscape = picture.width() > picture.height();
        assert_eq!(hit(0.8, 0.0), landscape);
        assert_eq!(hit(0.0, 0.8), !landscape);
        let strip = place_strip_on_picture(&Transform::IDENTITY, half_extents);
        let strip_bottom =
            strip.transform.translation.y - STRIP_HEIGHT * 0.5 * strip.transform.scale.y;
        assert!((strip_bottom + picture_extents.y).abs() < 1e-4);
        assert!(strip.width * strip.transform.scale.x <= 2.0 * picture_extents.x + 1e-4);
    }

    #[test]
    fn display_matrix_keeps_playback_picking_and_strip_on_the_picture() {
        use std::time::{Duration, Instant};

        let Some(fixtures) = rotation_fixtures() else {
            return;
        };
        for (name, probed, first, after_seek) in [
            ("0", true, (320, 180), None),
            ("90", true, (180, 320), None),
            ("180", true, (320, 180), None),
            ("270", true, (180, 320), None),
            ("sei-90", true, (180, 320), None),
            ("sei-270", true, (180, 320), None),
            ("two-tracks", true, (180, 320), None),
            ("two-tracks", false, (72, 128), None),
            ("seek", true, (640, 360), Some((96, 128))),
        ] {
            let path = fixtures.join(format!("video-{name}.mp4"));
            let duration = if after_seek.is_some() { 4.0 } else { 1.0 };
            let (mut app, billboard) = app_playing(path, probed, duration);

            for (generation, (width, height)) in
                std::iter::once(first).chain(after_seek).enumerate()
            {
                if generation == 1 {
                    app.world_mut()
                        .resource_mut::<VideoControlsState>()
                        .seek_by(VIDEO, 2.2);
                }
                let deadline = Instant::now() + Duration::from_secs(10);
                while app
                    .world()
                    .get::<VideoFrameTexture>(billboard)
                    .is_none_or(|texture| {
                        texture.geometry_seek_generation != Some(generation as u64)
                    })
                {
                    app.update();
                    assert!(Instant::now() < deadline, "no playback frame for {name}");
                    std::thread::sleep(Duration::from_millis(2));
                }
                let world = app.world();
                let shown = world.get::<MediaBillboard>(billboard).unwrap();
                let surface = shown.surface_assets.entity.unwrap();
                assert_eq!(world.get::<Transform>(surface), Some(&Transform::IDENTITY));
                assert_eq!(shown.source_size, Some(UVec2::new(width, height)), "{name}");
                assert_bounds_fit_the_frame(world, billboard, name);
            }
        }
    }

    /// Plays the clip until `end_seconds`, half a frame at a time and each only
    /// once its frame is there.
    fn play_to(app: &mut App, end_seconds: f32, mut each_step: impl FnMut(&mut World, f32)) {
        use std::time::{Duration, Instant};

        let settings = MediaSettings::in_memory();
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            app.update();
            let world = app.world_mut();
            let mut controls = world.resource_mut::<VideoControlsState>();
            let clock = controls.clock_mut(VIDEO);
            clock.playing = true;
            let seconds = clock.time_seconds;
            each_step(world, seconds);
            world.resource_scope(|world, mut controls: Mut<VideoControlsState>| {
                let playback = world.resource::<VideoPlaybackState>();
                if playback.shows_frame_at(VIDEO, seconds) {
                    if seconds >= end_seconds {
                        controls.clock_mut(VIDEO).playing = false;
                    } else {
                        let shown = |_, _| true;
                        controls.advance_clocks(0.1, &settings, |_, _| AudioClock::Free, shown);
                    }
                }
            });
            let clock = app.world().resource::<VideoControlsState>().clock(VIDEO);
            if !clock.unwrap().playing {
                return;
            }
            assert!(Instant::now() < deadline, "stuck at {seconds} s");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn playing_into_another_picture_shape_moves_picking_and_strip_along() {
        let Some(fixtures) = rotation_fixtures() else {
            return;
        };
        let (mut app, billboard) = app_playing(fixtures.join("video-seek.mp4"), true, 4.0);
        let mut shapes = Vec::new();
        play_to(&mut app, 3.0, |world, seconds| {
            if world.get::<VideoFrameTexture>(billboard).is_some() {
                assert_bounds_fit_the_frame(world, billboard, &format!("{seconds} s"));
                let shape = picture_in_frame(world, billboard).0.size();
                if shapes.last() != Some(&shape) {
                    shapes.push(shape);
                }
            }
        });
        assert_eq!(shapes, [UVec2::new(128, 72), UVec2::new(96, 128)]);
        let controls = app.world().resource::<VideoControlsState>();
        assert_eq!(controls.clocks[&VIDEO].seek_generation, 0, "nothing seeked");
    }

    #[test]
    fn a_held_slider_stays_put_until_it_is_let_go_of() {
        use crate::video_strip_layout::{place_strip_on_picture, StripLayout};

        let Some(fixtures) = rotation_fixtures() else {
            return;
        };
        let (mut app, billboard) = app_playing(fixtures.join("video-seek.mp4"), true, 4.0);
        // Where the volume slider is with the current bounds, along its length.
        let volume_slider = |world: &World| {
            let shown = world.get::<MediaBillboard>(billboard).unwrap();
            let half_extents = shown.content_half_extents(2.0);
            let strip = place_strip_on_picture(&Transform::IDENTITY, half_extents);
            let layout = StripLayout {
                width: strip.width,
                label_width: 80.0,
                volume_popup_upward: strip.volume_popup_upward,
            };
            [0.0, 1.0].map(|end| {
                let end = layout.volume().at(end).extend(0.0);
                strip.transform.transform_point(end).y
            })
        };
        let source_size = |app: &App| {
            let shown = app.world().get::<MediaBillboard>(billboard).unwrap();
            shown.source_size
        };
        let release = |app: &mut App| {
            app.world_mut()
                .resource_mut::<VideoControlsState>()
                .end_slider_drag();
            app.update();
        };
        let landscape = Some(UVec2::new(640, 360));
        let portrait = Some(UVec2::new(96, 128));

        play_to(&mut app, 1.0, |_, _| {});
        assert_eq!(source_size(&app), landscape);
        let [bottom, top] = volume_slider(app.world());
        let pointer = bottom + (top - bottom) * 0.3;
        let mut settings = MediaSettings::in_memory();
        let path: Arc<str> = path();
        app.world_mut()
            .resource_mut::<VideoControlsState>()
            .begin_volume_drag(VIDEO, &path, 0.3, &mut settings);
        play_to(&mut app, 3.0, |world, seconds| {
            let [bottom, top] = volume_slider(world);
            world
                .resource_mut::<VideoControlsState>()
                .drag_slider_to((pointer - bottom) / (top - bottom), &mut settings);
            let volume = settings.video(&path).volume;
            assert!((volume - 0.3).abs() < 1e-4, "{volume} at {seconds} s");
        });
        assert_eq!(source_size(&app), landscape);
        // The clip stands still now, so nothing but the release changes it.
        release(&mut app);
        assert_eq!(source_size(&app), portrait);
        assert_bounds_fit_the_frame(app.world(), billboard, "a released volume");

        // A held timeline seeks to the other shape, and back.
        let show = |app: &mut App| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            loop {
                app.update();
                let world = app.world();
                let clock = world.resource::<VideoControlsState>().clock(VIDEO).unwrap();
                let playback = world.resource::<VideoPlaybackState>();
                if playback.shows_frame_at(VIDEO, clock.time_seconds) {
                    return picture_in_frame(world, billboard).0.size();
                }
                assert!(std::time::Instant::now() < deadline);
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        };
        for (end, shown, released) in [(0.7, (96, 128), portrait), (0.1, (128, 72), landscape)] {
            let mut controls = app.world_mut().resource_mut::<VideoControlsState>();
            controls.begin_scrub(VIDEO, ScrubGrab::Track(0.1));
            assert_eq!(show(&mut app), UVec2::new(128, 72));
            assert_eq!(source_size(&app), portrait);
            let mut controls = app.world_mut().resource_mut::<VideoControlsState>();
            controls.drag_slider_to(end, &mut settings);
            assert_eq!(show(&mut app), shown.into());
            assert_eq!(source_size(&app), portrait);
            release(&mut app);
            assert_eq!(source_size(&app), released);
        }
    }

    #[test]
    fn a_band_in_a_transparent_video_is_not_taken_for_its_shape() {
        if rotation_fixtures().is_none() {
            return;
        }
        let folder = crate::ffmpeg_pipe::test_support::TempDirGuard::new("alpha-band");
        let clip = folder.path().join("band.mov");
        // Full at first, then only a band across the middle. It is not scaled,
        // so the band keeps hard edges.
        let picture = "color=black@0:s=128x72:r=5:d=2,format=argb,\
            drawbox=w=128:h=72:color=red@1:t=fill:replace=1:enable='lt(t,1)',\
            drawbox=y=24:w=128:h=24:color=red@1:t=fill:replace=1:enable='gte(t,1)'";
        let made = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", picture, "-c:v", "qtrle"])
            .arg(&clip)
            .status()
            .unwrap();
        assert!(made.success());
        let (mut app, billboard) = app_playing(clip, true, 2.0);
        let mut shapes = Vec::new();
        play_to(&mut app, 1.6, |world, seconds| {
            if world.get::<VideoFrameTexture>(billboard).is_some() {
                let shown = world.get::<MediaBillboard>(billboard).unwrap();
                assert_eq!(shown.source_size, Some(UVec2::new(128, 72)), "{seconds} s");
                let shape = picture_in_frame(world, billboard).0.size();
                if shapes.last() != Some(&shape) {
                    shapes.push(shape);
                }
            }
        });
        assert_eq!(shapes, [UVec2::new(128, 72), UVec2::new(128, 24)]);
    }

    #[test]
    fn poster_arrival_keeps_playing_and_primary_replacement_clears_the_clock() {
        use crate::image_loading::{BillboardPoint, BillboardSurfaceAssets};

        let mut point = BillboardPoint {
            semantic_target_eligible: false,
            image_id: VIDEO,
            path: path(),
            display_face_path: Some(path()),
            point_key: Some("clip".into()),
            status: spatial_api::PointStatus::Ready,
            position: Vec3::ZERO,
            metric_position: None,
            scale: 1.0,
            score: None,
            is_query: false,
            is_video: true,
            duration_seconds: Some(10.0),
            source_size: None,
            coordinate_labels: [None, None, None],
            media_rev: 1,
            primary_rev: 1,
            tile: None,
        };
        let mut billboard = MediaBillboard {
            image_id: VIDEO,
            point_key: point.point_key.clone(),
            primary_rev: point.primary_rev,
            settings_key: point.settings_key(),
            path: point.path.clone(),
            is_video: true,
            duration_seconds: point.duration_seconds,
            source_size: None,
            texture_side: 128,
            surface_assets: BillboardSurfaceAssets::default(),
        };
        let mut controls = VideoControlsState::default();
        controls
            .start_keyed_clock(
                VIDEO,
                &billboard.path,
                &billboard.settings_key,
                billboard.primary_rev,
                Some(10.0),
                2.0,
            )
            .playing = true;
        let mut app = App::new();
        app.insert_resource(controls)
            .init_resource::<VideoPlaybackState>()
            .insert_resource(AudioPlaybackState::without_output())
            .insert_resource(MediaSettings::in_memory())
            .insert_resource(PlaybackSettings {
                remember_position: false,
            })
            .add_systems(Update, clear_stale_video_controls);

        point.media_rev += 1;
        point.display_face_path = Some("poster.jpg".into());
        billboard.update_media(&point);
        let entity = app.world_mut().spawn(billboard).id();
        app.update();
        let clock = app
            .world()
            .resource::<VideoControlsState>()
            .clock(VIDEO)
            .unwrap();
        assert!(clock.playing);
        assert_eq!(clock.time_seconds(), 2.0);

        point.media_rev += 1;
        point.primary_rev += 1;
        point.display_face_path = Some(path());
        app.world_mut()
            .get_mut::<MediaBillboard>(entity)
            .unwrap()
            .update_media(&point);
        app.update();
        assert!(app
            .world()
            .resource::<VideoControlsState>()
            .clock(VIDEO)
            .is_none());
    }

    #[test]
    fn a_video_with_nothing_to_play_stops_and_can_be_tried_again() {
        use std::time::{Duration, Instant};

        bevy::tasks::AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        let folder = crate::ffmpeg_pipe::test_support::TempDirGuard::new("nothing_to_play");
        let path = folder.path().join("clip.mp4");
        std::fs::write(&path, b"not a video").unwrap();
        let (mut app, billboard) = app_playing(path, true, 4.0);
        app.insert_resource(AudioPlaybackState::without_output())
            .insert_resource(PlaybackSettings {
                remember_position: false,
            })
            .add_systems(
                Update,
                clear_stale_video_controls.after(apply_video_playback_frame),
            );
        for _ in 0..2 {
            let (path, key) = {
                let billboard = app.world().get::<MediaBillboard>(billboard).unwrap();
                (billboard.path.clone(), billboard.settings_key.clone())
            };
            app.world_mut()
                .resource_mut::<VideoPlaybackState>()
                .activate(VIDEO, &*path, 128);
            let mut controls = app.world_mut().resource_mut::<VideoControlsState>();
            controls.start_clock(VIDEO, &key, Some(4.0), 0.0);
            controls.set_playing(VIDEO, true);
            let started = |app: &App| {
                let controls = app.world().resource::<VideoControlsState>();
                controls.clock(VIDEO).is_some()
            };
            let deadline = Instant::now() + Duration::from_secs(20);
            while started(&app) {
                assert!(Instant::now() < deadline, "still said to play");
                app.update();
                std::thread::sleep(Duration::from_millis(2));
            }
            for _ in 0..5 {
                app.update();
            }
            assert!(!started(&app));
            let playback = app.world().resource::<VideoPlaybackState>();
            assert_eq!(playback.stream_count(), 0);
            assert!(!playback.has_failed(VIDEO), "the next try starts anew");
            let billboard = app.world().get::<MediaBillboard>(billboard).unwrap();
            assert!(billboard.surface_assets.texture_handle.is_none());
        }
    }

    fn free_run(state: &mut VideoControlsState, settings: &MediaSettings, seconds: f32) {
        state.advance_clocks(seconds, settings, |_, _| AudioClock::Free, |_, _| true);
    }

    fn time(state: &VideoControlsState) -> f32 {
        state.clock(VIDEO).expect("started").time_seconds
    }

    #[test]
    fn format_seconds_mmss_pads_and_rounds() {
        assert_eq!(format_seconds_mmss(0.0), "0:00");
        assert_eq!(format_seconds_mmss(5.4), "0:05");
        assert_eq!(format_seconds_mmss(65.6), "1:06");
        assert_eq!(format_seconds_mmss(-3.0), "0:00");
    }

    #[test]
    fn format_seconds_mmss_includes_hours_when_needed() {
        assert_eq!(format_seconds_mmss(3661.0), "1:01:01");
    }

    #[test]
    fn format_video_time_label_joins_elapsed_and_total() {
        assert_eq!(format_video_time_label(12.0, 65.0), "0:12 / 1:05");
    }

    #[test]
    fn seeking_keeps_playing_and_bumps_the_seek_generation() {
        let mut state = state_with_playing_video();
        state.seek_by(VIDEO, 4.0);
        let clock = state.clock(VIDEO).expect("started");
        assert!(clock.playing);
        assert_eq!(clock.time_seconds, 4.0);
        assert_eq!(clock.seek_generation, 1);

        state.seek_by(VIDEO, -10.0);
        assert_eq!(time(&state), 0.0);
    }

    #[test]
    fn a_track_scrub_holds_the_clock_and_resumes_on_release() {
        let mut settings = MediaSettings::in_memory();
        let mut state = state_with_playing_video();
        state.begin_scrub(VIDEO, ScrubGrab::Track(0.5));
        assert_eq!(time(&state), 5.0);
        assert!(!state.clock_advancing(VIDEO));

        free_run(&mut state, &settings, 1.0);
        state.drag_slider_to(0.25, &mut settings);
        let clock = state.clock(VIDEO).expect("started");
        assert_eq!(clock.time_seconds, 2.5);
        assert!(clock.playing);

        state.end_slider_drag();
        assert!(state.clock_advancing(VIDEO));
        free_run(&mut state, &settings, 1.0);
        assert_eq!(time(&state), 3.5);
    }

    #[test]
    fn a_knob_grab_keeps_its_offset_and_only_seeks_past_the_deadzone() {
        let mut settings = MediaSettings::in_memory();
        let mut state = state_with_playing_video();
        state.seek_by(VIDEO, 5.0);
        // Grabbed off-center, to the right of the knob at 0.5.
        let grab = 0.53;
        state.begin_scrub(VIDEO, ScrubGrab::Knob(grab));
        state.drag_slider_to(grab, &mut settings);
        state.drag_slider_to(
            grab + VIDEO_CONTROLS_DRAG_DEADZONE_NORMALIZED * 0.5,
            &mut settings,
        );
        assert_eq!(time(&state), 5.0);

        state.drag_slider_to(grab + 0.1, &mut settings);
        assert!((time(&state) - 6.0).abs() < 1e-4);
        // Past the deadzone, even tiny motions follow the pointer.
        state.drag_slider_to(grab + 0.101, &mut settings);
        assert!((time(&state) - 6.01).abs() < 1e-4);
    }

    #[test]
    fn a_loop_wrap_counts_as_a_seek() {
        let settings = MediaSettings::in_memory();
        let mut state = state_with_playing_video();
        free_run(&mut state, &settings, 10.5);
        let clock = state.clock(VIDEO).expect("started");
        assert!((clock.time_seconds - 0.5).abs() < 1e-4);
        assert_eq!(clock.seek_generation, 1);
    }

    #[test]
    fn without_looping_a_video_stops_at_its_end_and_play_starts_it_over() {
        let mut settings = MediaSettings::in_memory();
        settings.update(&path(), |video| video.looping = false);
        let mut state = state_with_playing_video();
        free_run(&mut state, &settings, 10.5);
        let clock = state.clock(VIDEO).expect("started");
        assert_eq!(clock.time_seconds, 10.0);
        assert!(!clock.playing);
        assert_eq!(clock.seek_generation, 0);

        state.toggle_playing(VIDEO);
        let clock = state.clock(VIDEO).expect("started");
        assert!(clock.playing);
        assert_eq!(clock.time_seconds, 0.0);
        assert_eq!(clock.seek_generation, 1);
    }

    #[test]
    fn a_faster_video_runs_its_clock_faster() {
        let mut settings = MediaSettings::in_memory();
        settings.update(&path(), |video| video.speed = 1.5);
        let mut state = state_with_playing_video();
        free_run(&mut state, &settings, 2.0);
        assert!((time(&state) - 3.0).abs() < 1e-4);
    }

    #[test]
    fn a_playing_clock_waits_for_its_sound_then_eases_toward_it() {
        let settings = MediaSettings::in_memory();
        let mut state = state_with_playing_video();
        let shown = |_, _| true;
        state.advance_clocks(1.0, &settings, |_, _| AudioClock::Prerolling, shown);
        assert_eq!(time(&state), 0.0);

        // A small gap closes over the follow period, not in one frame.
        let frame = 0.016;
        state.advance_clocks(frame, &settings, |_, _| AudioClock::Playing(0.1), shown);
        let eased = time(&state);
        assert!(eased > frame && eased < 0.1);

        // A gap past the resync limit closes at once, without a seek.
        state.advance_clocks(frame, &settings, |_, _| AudioClock::Playing(4.0), shown);
        let clock = state.clock(VIDEO).expect("started");
        assert!((clock.time_seconds - 4.0).abs() < 1e-4);
        assert_eq!(clock.seek_generation, 0);
    }

    #[test]
    fn every_start_waits_for_the_picture_but_a_running_clock_does_not() {
        let settings = MediaSettings::in_memory();
        let mut state = state_with_playing_video();
        let step = 0.5;
        let run = |state: &mut VideoControlsState, shown: bool| {
            state.advance_clocks(step, &settings, |_, _| AudioClock::Free, |_, _| shown);
        };
        let picture_ready =
            |state: &VideoControlsState| !state.clock(VIDEO).expect("started").awaiting_picture();
        run(&mut state, false);
        assert_eq!(time(&state), 0.0);
        assert!(!picture_ready(&state));
        run(&mut state, true);
        assert_eq!(time(&state), 0.5);
        assert!(picture_ready(&state));

        // A frame landing late mid-playback does not hold the clock.
        run(&mut state, false);
        assert_eq!(time(&state), 1.0);

        // A seek waits again, and so does a resume.
        state.seek_by(VIDEO, 1.0);
        run(&mut state, false);
        assert_eq!(time(&state), 2.0);
        run(&mut state, true);
        state.set_playing(VIDEO, false);
        state.set_playing(VIDEO, true);
        assert!(!picture_ready(&state));
        run(&mut state, true);
        assert_eq!(time(&state), 3.0);

        // A picture that never lands holds the clock only so long.
        state.seek_by(VIDEO, 1.0);
        let steps_within_limit = (VIDEO_PICTURE_WAIT_MAX_SECONDS / step) as usize - 1;
        for _ in 0..steps_within_limit {
            run(&mut state, false);
        }
        assert_eq!(time(&state), 4.0);
        run(&mut state, false);
        assert!(picture_ready(&state));
        assert_eq!(time(&state), 4.5);
    }

    #[test]
    fn strips_show_for_selected_scrubbed_or_recently_hovered_videos() {
        let mut state = VideoControlsState::default();
        // An untouched poster shows when selected or hovered.
        assert!(!state.strip_shown(VIDEO, false));
        assert!(state.strip_shown(VIDEO, true));

        // Started, playing or paused, it follows the same rules.
        state.start_clock(VIDEO, &path(), Some(10.0), 0.0);
        for playing in [false, true] {
            state.set_playing(VIDEO, playing);
            assert!(!state.strip_shown(VIDEO, false));
            assert!(state.strip_shown(VIDEO, true));
            state.reveal(VIDEO);
            assert!(state.strip_shown(VIDEO, false));
            state.tick_reveals(VIDEO_CONTROLS_AUTO_HIDE_SECONDS);
            assert!(!state.strip_shown(VIDEO, false));
        }
        state.begin_scrub(VIDEO, ScrubGrab::Knob(0.0));
        assert!(state.strip_shown(VIDEO, false));
    }

    #[test]
    fn a_volume_drag_follows_the_pointer_without_holding_the_clock() {
        let mut settings = MediaSettings::in_memory();
        let mut state = state_with_playing_video();
        state.begin_volume_drag(VIDEO, &path(), 0.4, &mut settings);
        assert_eq!(settings.video(PATH).volume, 0.4);
        assert!(state.clock_advancing(VIDEO));
        assert!(state.strip_shown(VIDEO, false));
        state.drag_slider_to(1.3, &mut settings);
        assert_eq!(settings.video(PATH).volume, 1.0);
        state.drag_slider_to(0.8, &mut settings);
        state.end_slider_drag();

        // The volume belongs to the file, whatever id a catalog reload gives
        // its video.
        state.forget(VIDEO);
        let renumbered = VIDEO + 1;
        state.start_clock(renumbered, &path(), Some(10.0), 0.0);
        let status = state.strip_status(renumbered, 10.0, true, &settings.video(PATH));
        assert_eq!(status.volume, 0.8);
    }

    #[test]
    fn a_muted_strip_shows_the_level_at_zero() {
        let state = state_with_playing_video();
        let mut video = VideoFileSettings::default();
        video.set_volume(0.6);
        video.toggle_mute();
        let status = state.strip_status(VIDEO, 10.0, true, &video);
        assert!(status.muted);
        assert_eq!(status.volume, 0.0);
    }

    #[test]
    fn the_volume_popup_lingers_after_hover_and_stays_open_while_dragged() {
        let mut settings = MediaSettings::in_memory();
        let mut state = state_with_playing_video();
        state.hover_volume(VIDEO);
        let status = state.strip_status(VIDEO, 10.0, true, &VideoFileSettings::default());
        assert!(status.volume_popup_open);
        state.tick_reveals(VIDEO_VOLUME_POPUP_LINGER_SECONDS * 0.5);
        assert!(state.volume_popup_open(VIDEO));
        state.tick_reveals(VIDEO_VOLUME_POPUP_LINGER_SECONDS);
        assert!(!state.volume_popup_open(VIDEO));

        state.begin_volume_drag(VIDEO, &path(), 0.5, &mut settings);
        state.tick_reveals(VIDEO_VOLUME_POPUP_LINGER_SECONDS * 2.0);
        assert!(state.volume_popup_open(VIDEO));
        assert!(!state.volume_popup_open(VIDEO + 1));
        // Released, it lingers like a hover instead of closing at once.
        state.end_slider_drag();
        assert!(state.volume_popup_open(VIDEO));
        state.tick_reveals(VIDEO_VOLUME_POPUP_LINGER_SECONDS);
        assert!(!state.volume_popup_open(VIDEO));
    }

    #[test]
    fn positions_near_either_end_are_not_worth_resuming() {
        let mut state = state_with_playing_video();
        let resume_point =
            |state: &VideoControlsState| state.clock(VIDEO).expect("started").resume_point();
        assert_eq!(resume_point(&state), None);
        state.seek_by(VIDEO, 3.0);
        assert_eq!(resume_point(&state), Some(3.0));
        state.seek_by(VIDEO, 4.0);
        assert_eq!(resume_point(&state), None);
    }

    #[test]
    fn remembered_positions_are_recorded_and_cleared() {
        let mut settings = MediaSettings::in_memory();
        let mut state = state_with_playing_video();
        state.seek_by(VIDEO, 3.0);
        state.remember_positions(&mut settings);
        assert_eq!(settings.video(PATH).resume_seconds, Some(3.0));

        state.seek_by(VIDEO, -3.0);
        state.remember_positions(&mut settings);
        assert_eq!(settings.video(PATH).resume_seconds, None);

        // A reopened video starts where it was remembered.
        let mut reopened = VideoControlsState::default();
        reopened.start_clock(VIDEO, &path(), Some(10.0), 4.5);
        assert_eq!(time(&reopened), 4.5);
    }

    #[test]
    fn an_unstarted_strip_shows_where_the_video_will_open() {
        let state = VideoControlsState::default();
        let video = VideoFileSettings {
            resume_seconds: Some(4.0),
            ..VideoFileSettings::default()
        };
        let status = state.strip_status(VIDEO, 10.0, true, &video);
        assert_eq!(status.normalized_time, 0.4);
        assert_eq!(status.time_label, "0:04 / 0:10");
        assert!(!status.playing);

        let forgetting = state.strip_status(VIDEO, 10.0, false, &video);
        assert_eq!(forgetting.normalized_time, 0.0);
        assert_eq!(forgetting.time_label, "0:00 / 0:10");
    }

    #[test]
    fn a_video_of_unknown_length_keeps_its_position_until_the_length_is_known() {
        let mut settings = MediaSettings::in_memory();
        settings.update(&path(), |video| video.resume_seconds = Some(300.0));
        let mut state = VideoControlsState::default();
        state.start_clock(VIDEO, &path(), None, 300.0);
        assert_eq!(time(&state), 300.0);
        // Playing and seeking before the length is known keep the position.
        state.toggle_playing(VIDEO);
        state.seek_by(VIDEO, 2.0);
        free_run(&mut state, &settings, 0.5);
        assert_eq!(time(&state), 302.5);
        state.seek_by(VIDEO, -2.5);
        // Unknown length: nothing is recorded over the remembered position.
        state.remember_positions(&mut settings);
        assert_eq!(settings.video(PATH).resume_seconds, Some(300.0));

        state
            .clocks
            .get_mut(&VIDEO)
            .expect("started")
            .learn_duration(1440.0);
        assert_eq!(time(&state), 300.0);
        state.seek_by(VIDEO, 12.0);
        state.remember_positions(&mut settings);
        assert_eq!(settings.video(PATH).resume_seconds, Some(312.0));
    }

    #[test]
    fn a_file_shown_twice_is_remembered_by_its_first_clock() {
        let mut settings = MediaSettings::in_memory();
        let mut state = VideoControlsState::default();
        state.start_clock(VIDEO + 1, &path(), Some(10.0), 6.0);
        state.start_clock(VIDEO, &path(), Some(10.0), 3.0);
        state.remember_positions(&mut settings);
        assert_eq!(settings.video(PATH).resume_seconds, Some(3.0));
    }

    #[test]
    fn sound_follows_the_chosen_track_once_the_file_is_probed() {
        let track = |stream_index, default| MediaTrack {
            stream_index,
            kind_index: stream_index - 1,
            codec: "aac".to_owned(),
            language: None,
            title: None,
            default,
        };
        let info = MediaInfo {
            video: None,
            audio_tracks: vec![track(1, false), track(2, true)],
            subtitle_tracks: Vec::new(),
            duration_seconds: None,
            size_bytes: None,
            start_seconds: 0.0,
            playback: None,
        };
        let probe = MediaProbe::Ready(Arc::new(info));
        let mut settings = VideoFileSettings::default();
        assert_eq!(sound_choice(None, &settings), SoundChoice::Pending);
        let stream_index = |choice| match choice {
            SoundChoice::Track(track) => track.stream_index,
            _ => panic!("expected a track, got {choice:?}"),
        };
        assert_eq!(stream_index(sound_choice(Some(&probe), &settings)), Some(2));
        settings.audio_track = Some(1);
        settings.audio_delay_ms = 250;
        let SoundChoice::Track(chosen) = sound_choice(Some(&probe), &settings) else {
            panic!("expected a track");
        };
        assert_eq!(chosen.stream_index, Some(1));
        assert_eq!(chosen.delay_seconds, 0.25);
        assert_eq!(
            stream_index(sound_choice(Some(&MediaProbe::Failed), &settings)),
            None
        );

        let silent = MediaProbe::Ready(Arc::new(MediaInfo {
            video: None,
            audio_tracks: Vec::new(),
            subtitle_tracks: Vec::new(),
            duration_seconds: None,
            size_bytes: None,
            start_seconds: 0.0,
            playback: None,
        }));
        assert_eq!(sound_choice(Some(&silent), &settings), SoundChoice::Silent);
    }

    #[test]
    fn a_degenerate_rect_is_never_hit() {
        let collapsed = GlobalTransform::from(Transform::from_scale(Vec3::new(0.0, 1.0, 1.0)));
        assert!(ray_rect_hit(Vec3::Z, Vec3::NEG_Z, &collapsed, Vec2::splat(0.5)).is_none());
        let unit = GlobalTransform::IDENTITY;
        assert!(ray_rect_hit(Vec3::Z, Vec3::NEG_Z, &unit, Vec2::splat(0.5)).is_some());
    }

    #[test]
    fn toggling_play_needs_a_started_clock() {
        let mut state = VideoControlsState::default();
        state.toggle_playing(VIDEO);
        assert!(state.clock(VIDEO).is_none());

        state.start_clock(VIDEO, &path(), Some(10.0), 0.0);
        state.toggle_playing(VIDEO);
        assert!(state.clock(VIDEO).expect("started").playing);
    }

    #[test]
    fn forgetting_a_video_drops_its_clock_reveal_and_scrub() {
        let mut state = state_with_playing_video();
        state.reveal(VIDEO);
        state.hover_volume(VIDEO);
        state.begin_scrub(VIDEO, ScrubGrab::Knob(0.0));
        state.forget(VIDEO);
        assert!(state.clock(VIDEO).is_none());
        assert!(!state.strip_shown(VIDEO, false));
        assert!(!state.volume_popup_open(VIDEO));
        assert_eq!(state.scrubbing_video(), None);
    }
}
