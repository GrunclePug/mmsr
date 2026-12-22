//! A bounded queue of camera-relative fits. Keep the source frames until
//! shown, so changing the projection or catalog costs no seek or lost frame.

use std::{
    collections::VecDeque,
    io::{BufRead, BufReader, Read},
    path::PathBuf,
    process::Command,
    sync::Arc,
    time::{Duration, Instant},
};

use bevy::prelude::*;
use crossbeam_channel::{bounded, Receiver, Sender, TryRecvError};
use spatial_morph::{Framing, Target, VideoFit, View};

use super::{
    run::{Item, Viewpoint},
    thumbnails::{content_of, Thumbnails},
};
use crate::{
    audio_stream::{AudioClock, AudioClockSample, AudioPlaybackState},
    ffmpeg_pipe::{spawn_ffmpeg_stream_with_stderr, FfmpegStream, StreamEnd, StreamItem},
    media_decode::{
        atlas_content_geometry, letterbox_filter, DecodedImage, MediaLocation, VideoStart,
    },
    media_probe::{MediaInfo, MediaProbe},
    media_settings::VideoFileSettings,
    video_controls::{sound_choice, VideoControlsState},
};

const LOOKAHEAD: usize = 3;
const SIDE: u32 = 256;
const FAILED: &str = "Video playback failed. Check the file and FFmpeg installation.";

#[derive(Clone)]
pub(crate) struct Clip {
    pub path: PathBuf,
    pub start: VideoStart,
    pub size: UVec2,
    pub settings_key: Arc<str>,
    pub info: Arc<MediaInfo>,
    pub pixel_aspect: f32,
    pub passthrough: [&'static str; 2],
}

struct Frame {
    target: Arc<Target>,
    seconds: f64,
}

type Frames = FfmpegStream<Frame>;

/// The framecrc muxer writes one timing record for each raw frame. Consume
/// the two pipes independently so neither fills while the other is read.
fn timestamps(reader: impl Read, sender: Sender<f64>) -> String {
    let mut time_base = None;
    let mut reader = BufReader::new(reader);
    let mut line = String::new();
    loop {
        line.clear();
        match reader.by_ref().take(4096).read_line(&mut line) {
            Ok(0) | Err(_) => break,
            _ => {}
        }
        if let Some(scale) = line.strip_prefix("#tb 0: ") {
            time_base = scale
                .trim()
                .split_once('/')
                .and_then(|(n, d)| Some(n.parse::<f64>().ok()? / d.parse::<f64>().ok()?));
        } else if let Some(base) = time_base {
            if let Some(pts) = line
                .strip_prefix("0,")
                .and_then(|line| line.split(',').nth(1)?.trim().parse::<f64>().ok())
            {
                if sender.send(pts * base).is_err() {
                    break;
                }
            }
        }
    }
    String::new()
}

/// Probe once while choosing a target, off the viewer thread. Old FFmpeg
/// lacks fps_mode and recent releases have removed vsync.
pub(super) fn passthrough_args() -> [&'static str; 2] {
    static ARGS: std::sync::OnceLock<[&str; 2]> = std::sync::OnceLock::new();
    *ARGS.get_or_init(|| {
        let mut command = Command::new("ffmpeg");
        command.args(["-fps_mode", "passthrough", "-version"]);
        let deadline = Instant::now() + Duration::from_secs(5);
        if crate::ffmpeg_pipe::run_command_bounded(command, 0, deadline)
            .is_ok_and(|output| output.status.success())
        {
            ["-fps_mode", "passthrough"]
        } else {
            ["-vsync", "0"]
        }
    })
}

impl Clip {
    fn location(&self) -> MediaLocation {
        MediaLocation::SingleVideo(self.path.clone(), self.start)
    }

    pub fn display_size(&self) -> UVec2 {
        UVec2::new(
            ((self.size.x as f32 * self.pixel_aspect).round() as u32).max(1),
            self.size.y,
        )
    }

    pub(super) fn play(
        &self,
        framing: Framing,
        max_fps: f32,
        audio: &AudioPlaybackState,
    ) -> Result<Playback, &'static str> {
        let mut audio = audio.independent_player();
        audio.activate_revision(CHANNEL, &self.path, 0);
        audio.follow_locations([(CHANNEL, self.location())]);
        Ok(Playback::new(
            self.clone(),
            self.decode(0.0)?,
            framing,
            max_fps,
            audio,
        ))
    }

    fn decode(&self, start: f32) -> Result<Frames, &'static str> {
        // Start at the preceding keyframe, retaining file-relative PTS.
        // An accurate input seek would lose a frame held across the seek.
        // FFmpeg can zero a transport stream at the first picture even
        // when the audio starts earlier. Subtract the file origin ourselves.
        let origin = self.start.origin();
        let mut args: Vec<std::ffi::OsString> = vec!["-copyts".into()];
        if start > 0.0 {
            args.extend([
                std::ffi::OsString::from("-ss"),
                format!("{start:.6}").into(),
                "-noaccurate_seek".into(),
            ]);
        }
        args.extend(["-threads", "2"].map(std::ffi::OsString::from));
        args.extend(self.location().input_arguments());
        args.extend([
            std::ffi::OsString::from("-map"),
            "0:V:0".into(),
            "-an".into(),
            "-sn".into(),
            "-dn".into(),
            "-filter_threads".into(),
            "1".into(),
            "-vf".into(),
            letterbox_filter(SIDE).into(),
            self.passthrough[0].into(),
            self.passthrough[1].into(),
            "-enc_time_base".into(),
            "1:1000000".into(),
            "-c:v".into(),
            "rawvideo".into(),
            "-pix_fmt".into(),
            "rgba".into(),
            "-f".into(),
            "tee".into(),
            "[f=framecrc:flush_packets=1]pipe:2|[f=rawvideo:flush_packets=1]pipe:1".into(),
        ]);
        let size = self.size;
        let pixel_aspect = self.pixel_aspect;
        let (times, timestamps_rx) = bounded(LOOKAHEAD + 1);
        let frames = spawn_ffmpeg_stream_with_stderr(
            "morph-video".into(),
            args,
            (SIDE * SIDE * 4) as usize,
            1,
            move |rgba| {
                let seconds = timestamps_rx.recv_timeout(Duration::from_secs(1)).ok()? - origin;
                let mut image = DecodedImage::video_letterboxed(SIDE, rgba);
                let (crop, displayed) = atlas_content_geometry(&image, Some(size));
                image.content = crop;
                let (pixels, dimensions) = content_of(&image);
                let aspect = if displayed == size {
                    pixel_aspect
                } else {
                    pixel_aspect.recip()
                };
                let target =
                    Target::from_rgba(&pixels, dimensions.x as usize, dimensions.y as usize)
                        .expect("fixed-size FFmpeg frame")
                        .with_pixel_aspect(aspect);
                Some(Frame {
                    target: Arc::new(target),
                    seconds,
                })
            },
            move |stderr| timestamps(stderr, times),
        )
        .map_err(|_| FAILED)?;
        Ok(frames)
    }
}

/// The morph owns its controls and sound. A catalog item with the same
/// number (even the target itself) has a separate clock and sink.
pub(crate) const CHANNEL: usize = 0;

pub(crate) struct Playback {
    pub clip: Clip,
    pub controls: VideoControlsState,
    audio: AudioPlaybackState,
    generation: u64,
    seek_from: f32,
    seek_candidate: Option<Frame>,
    frames: Frames,
    framing: Framing,
    period: f32,
    min_period: f32,
    shown_for: f32,
    frame_time: f32,
    pending: VecDeque<Frame>,
    worker: Option<Worker>,
    end: Option<StreamEnd>,
    current: Option<Frame>,
    positions: Option<Vec<Vec3>>,
    pub number: u64,
}

#[derive(Clone, Copy)]
pub(super) struct Step {
    pub seconds: f32,
    pub settings: VideoFileSettings,
    pub master_volume: f32,
    pub paused: bool,
}

struct Worker {
    view: View,
    revision: (u64, u64),
    cancelled: crate::background_work::CancelToken,
    input: Sender<Arc<Target>>,
    output: Receiver<Vec<Vec3>>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.cancelled.cancel();
    }
}

impl Worker {
    fn new(
        viewpoint: Viewpoint,
        framing: Framing,
        revision: (u64, u64),
        items: &[Item],
        thumbnails: &Thumbnails,
    ) -> Self {
        let view = viewpoint.view();
        let positions: Vec<_> = items
            .iter()
            .map(|item| viewpoint.to_view(item.position))
            .collect();
        let extents: Vec<_> = items.iter().map(|item| item.half_extent).collect();
        let pictures: Vec<_> = items
            .iter()
            .map(|item| thumbnails.shared(&item.face.key))
            .collect();
        // A changed projection also needs a fresh fit of the displayed frame.
        let (input, targets) = bounded::<Arc<Target>>(LOOKAHEAD + 1);
        let (results, output) = bounded(LOOKAHEAD + 1);
        let cancelled = crate::background_work::CancelToken::new();
        let stop = cancelled.clone();
        std::thread::spawn(move || {
            let mut solver: Option<(f32, VideoFit)> = None;
            for target in targets {
                if stop.is_cancelled() {
                    break;
                }
                let aspect = target.aspect();
                if solver
                    .as_ref()
                    .is_none_or(|(previous, _)| *previous != aspect)
                {
                    let Some(fit) = VideoFit::new(
                        view,
                        framing,
                        aspect,
                        &positions,
                        &extents,
                        pictures
                            .iter()
                            .take_while(|_| !stop.is_cancelled())
                            .map(Option::as_deref),
                    ) else {
                        break;
                    };
                    solver = Some((aspect, fit));
                }
                let (_, fit) = solver.as_mut().unwrap();
                // Dropping the output cuts off even a worker with jobs queued.
                if results.send(fit.frame(&target)).is_err() {
                    break;
                }
            }
        });
        Self {
            view,
            revision,
            cancelled,
            input,
            output,
        }
    }

    fn submit(&self, target: &Arc<Target>) -> Result<(), &'static str> {
        // Input and output each hold the entire lookahead. No UI-thread waits.
        self.input.try_send(target.clone()).map_err(|_| FAILED)
    }
}

impl Playback {
    fn new(
        clip: Clip,
        frames: Frames,
        framing: Framing,
        max_fps: f32,
        audio: AudioPlaybackState,
    ) -> Self {
        let mut controls = VideoControlsState::default();
        let key = &clip.settings_key;
        controls.start_keyed_clock(
            CHANNEL,
            &clip.path.to_string_lossy().into(),
            key,
            0,
            clip.info.duration_seconds,
            0.0,
        );
        controls.set_playing(CHANNEL, true);
        controls.reveal(CHANNEL);
        let fps = clip.info.video.as_ref().and_then(|video| video.frame_rate);
        Self {
            clip,
            controls,
            audio,
            generation: 0,
            seek_from: 0.0,
            seek_candidate: None,
            frames,
            framing,
            period: fps.unwrap_or(max_fps).recip(),
            min_period: max_fps.recip(),
            shown_for: 0.0,
            frame_time: 0.0,
            pending: VecDeque::new(),
            worker: None,
            end: None,
            current: None,
            positions: None,
            number: 0,
        }
    }

    pub fn duration(&self) -> f32 {
        self.controls
            .clock(CHANNEL)
            .unwrap()
            .end_seconds()
            .unwrap_or(1.0)
    }

    fn seek(&mut self, time: f32, generation: u64) -> Result<(), &'static str> {
        self.frames = self.clip.decode(time)?;
        self.generation = generation;
        self.seek_from = time;
        self.worker = None;
        self.pending.clear();
        self.current = None;
        self.positions = None;
        self.seek_candidate = None;
        self.end = None;
        self.number = 0;
        self.frame_time = time;
        self.shown_for = 0.0;
        Ok(())
    }

    /// At most one new frame per viewer tick, even when a fit is late.
    pub(super) fn tick(
        &mut self,
        step: Step,
        viewpoint: Viewpoint,
        revision: (u64, u64),
        items: &[Item],
        thumbnails: &Thumbnails,
    ) -> Result<(), &'static str> {
        self.controls.tick_reveals(step.seconds);
        let clock = self.controls.clock(CHANNEL).unwrap();
        if clock.seek_generation != self.generation {
            self.seek(clock.time_seconds, clock.seek_generation)?;
        }
        let advancing = self.controls.clock_advancing(CHANNEL) && !step.paused;
        let seconds = if advancing { step.seconds } else { 0.0 };
        let active = self.fit(
            seconds,
            step.settings,
            viewpoint,
            revision,
            items,
            thumbnails,
        )?;
        if !active {
            let clock = self.controls.clock_mut(CHANNEL);
            if step.settings.looping {
                clock.seek_to(0.0);
            } else {
                // Keep the last fit and the strip available for scrubbing
                // or replay, including when the probe had no duration.
                clock.learn_duration(clock.time_seconds);
                self.controls.set_playing(CHANNEL, false);
                self.controls.reveal(CHANNEL);
            }
        }
        let ready = active
            && !thumbnails.is_reading()
            && (self.positions.is_some() || (self.current.is_none() && self.fit_ready()));
        let clock = self.controls.clock(CHANNEL).unwrap();
        self.audio.set_master_volume(step.master_volume);
        self.audio.sync([AudioClockSample {
            image_id: CHANNEL,
            time_seconds: clock.time_seconds,
            seek_generation: clock.seek_generation,
            playing: advancing && ready,
            picture_ready: ready,
            gain: step.settings.output_gain(),
            sound: sound_choice(
                Some(&MediaProbe::Ready(self.clip.info.clone())),
                &step.settings,
            ),
            play_until_seconds: Some(self.audio_horizon(step.settings.speed)),
        }]);
        Ok(())
    }

    fn fit_ready(&self) -> bool {
        self.worker
            .as_ref()
            .is_some_and(|worker| !worker.output.is_empty())
    }

    // Give the output buffer room across a display refresh when another
    // fit is ready. Otherwise an on-time fit would still leave a gap each
    // time the device pulls a block straddling a frame boundary.
    fn audio_horizon(&self, speed: f32) -> f32 {
        let next = self.next_time();
        if !self.fit_ready() {
            return next;
        }
        let through = self
            .pending
            .get(1)
            .map(|frame| frame.seconds as f32)
            .or_else(|| self.end.as_ref().and(self.clip.info.duration_seconds))
            .unwrap_or(next);
        through.clamp(next, next + 0.05 * speed)
    }

    fn next_time(&self) -> f32 {
        if self.pending.is_empty() {
            // Until another timestamp or EOF arrives, the duration of
            // this picture is unknown, even when the average FPS is known.
            return match self.end {
                None => self.frame_time,
                Some(_) => self
                    .clip
                    .info
                    .duration_seconds
                    .unwrap_or(self.frame_time + self.period)
                    .max(self.frame_time),
            };
        }
        self.pending
            .front()
            .map(|frame| frame.seconds as f32)
            .filter(|pts| pts.is_finite() && *pts > self.frame_time)
            .unwrap_or(self.frame_time + self.period)
    }

    fn fit(
        &mut self,
        seconds: f32,
        settings: VideoFileSettings,
        viewpoint: Viewpoint,
        revision: (u64, u64),
        items: &[Item],
        thumbnails: &Thumbnails,
    ) -> Result<bool, &'static str> {
        if self
            .worker
            .as_ref()
            .is_some_and(|worker| worker.view != viewpoint.view() || worker.revision != revision)
        {
            self.worker = None;
            self.positions = None;
        }
        if thumbnails.is_reading() {
            return Ok(true);
        }
        if self.worker.is_none() {
            let worker = Worker::new(viewpoint, self.framing, revision, items, thumbnails);
            for frame in self.current.iter().chain(&self.pending) {
                worker.submit(&frame.target)?;
            }
            self.worker = Some(worker);
        }
        let worker = self.worker.as_ref().unwrap();
        while self.pending.len() < LOOKAHEAD && self.end.is_none() {
            let record = match self.frames.records.try_recv() {
                Ok(record) => record,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Err(FAILED),
            };
            let first = self.current.is_none() && self.pending.is_empty();
            let before = matches!(&record, StreamItem::Record(frame)
                if frame.seconds <= f64::from(self.frame_time) + 1e-6);
            if first && self.seek_from > 0.0 && self.seek_candidate.is_none() && !before {
                // Some demuxers land on the following keyframe, even
                // beyond EOF. Back up until we have the held picture.
                let back = (self.frame_time - self.seek_from).max(0.5) * 2.0;
                self.seek_from = (self.frame_time - back).max(0.0);
                self.frames = self.clip.decode(self.seek_from)?;
                break;
            }
            match record {
                StreamItem::Record(frame) => {
                    if first && self.frame_time > 0.0 {
                        if before {
                            self.seek_candidate = Some(frame);
                            continue;
                        }
                        if let Some(held) = self.seek_candidate.take() {
                            worker.submit(&held.target)?;
                            self.pending.push_back(held);
                        }
                    }
                    worker.submit(&frame.target)?;
                    self.pending.push_back(frame);
                }
                StreamItem::End(end) => {
                    if let Some(held) = self.seek_candidate.take() {
                        worker.submit(&held.target)?;
                        self.pending.push_back(held);
                    }
                    self.end = Some(end);
                }
            }
        }
        if self.current.is_some() && self.positions.is_none() {
            match worker.output.try_recv() {
                Ok(positions) => self.positions = Some(positions),
                Err(TryRecvError::Empty) => return Ok(true),
                Err(TryRecvError::Disconnected) => return Err(FAILED),
            }
            return Ok(true);
        }
        let next = self.next_time();
        let mut display_time = None;
        // If the file opens with sound alone, let the clock run up to
        // the first picture once its fit is buffered.
        let lead_in = self.current.is_none()
            && self
                .pending
                .front()
                .is_some_and(|frame| frame.seconds as f32 > self.frame_time);
        if lead_in && worker.output.is_empty() {
            return Ok(true);
        }
        if self.current.is_some() || lead_in {
            if seconds == 0.0 {
                return Ok(true);
            }
            self.shown_for += seconds;
            let clock = self.controls.clock_mut(CHANNEL);
            // A seek can land exactly at EOF, where there is no audio
            // sample to release preroll. Finish once the last fit shows.
            let time = match self.audio.clock(CHANNEL, self.generation) {
                AudioClock::Prerolling if clock.time_seconds >= next => next,
                AudioClock::Prerolling => return Ok(true),
                AudioClock::Free => clock.time_seconds + seconds * settings.speed,
                AudioClock::Playing(time) => time,
            };
            display_time = Some(time);
            clock.time_seconds = time.min(next);
            if time + 1e-6 < next || self.shown_for < self.min_period {
                return Ok(true);
            }
        }
        if self.pending.is_empty() {
            return match self.end {
                None => Ok(true),
                Some(StreamEnd::Finished) if self.number > 0 => Ok(false),
                _ => Err(FAILED),
            };
        }
        match worker.output.try_recv() {
            Ok(positions) => {
                self.current = self.pending.pop_front();
                if let Some(time) = display_time {
                    self.frame_time = next;
                    // Carry the fractional tick across an on-time fit.
                    // A late fit never banks more than one frame of time.
                    self.controls.clock_mut(CHANNEL).time_seconds = time.min(self.next_time());
                }
                self.positions = Some(positions);
                self.number += 1;
                self.shown_for = (self.shown_for - self.min_period).clamp(0.0, seconds);
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => return Err(FAILED),
        }
        Ok(true)
    }

    pub fn positions(&self) -> Option<&[Vec3]> {
        self.positions.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::{
        image_loading::MediaBillboard,
        image_morph::{run::Run, tests::scattered},
    };

    fn step(seconds: f32) -> Step {
        Step {
            seconds,
            settings: VideoFileSettings {
                looping: false,
                ..default()
            },
            master_volume: 1.0,
            paused: false,
        }
    }

    fn player(
        frames: Receiver<StreamItem<Frame>>,
        framing: Framing,
        fps: Option<f32>,
        max_fps: f32,
    ) -> Playback {
        let clip = Clip {
            path: "test.mp4".into(),
            start: VideoStart::default(),
            size: UVec2::ONE,
            settings_key: "test".into(),
            pixel_aspect: 1.0,
            passthrough: ["-vsync", "0"],
            info: Arc::new(MediaInfo {
                video: None,
                audio_tracks: vec![],
                subtitle_tracks: vec![],
                duration_seconds: None,
                size_bytes: None,
                start_seconds: 0.0,
                playback: None,
            }),
        };
        let mut video = Playback::new(
            clip,
            Frames::for_test(frames),
            framing,
            max_fps,
            AudioPlaybackState::without_output(),
        );
        video.period = fps.unwrap_or(max_fps).recip();
        video
    }

    #[test]
    fn file_target_retains_source_timestamps_and_non_square_pixels() {
        if !crate::image_morph::tests::ffmpeg_available() {
            return;
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/morph/variable.mp4");
        let target = crate::image_morph::target::read_file(&path).unwrap();
        assert_eq!(
            (target.description.width, target.description.height),
            (128, 72)
        );
        let crate::image_morph::target::TargetMedia::Video(clip) = target.media else {
            panic!("the picker returned a still");
        };
        let video = clip
            .play(Framing::Whole, 30.0, &AudioPlaybackState::without_output())
            .unwrap();
        for expected in [0.0, 0.1, 3.0, 3.1] {
            let StreamItem::Record(frame) = video
                .frames
                .records
                .recv_timeout(Duration::from_secs(10))
                .unwrap()
            else {
                panic!("missing frame at {expected}");
            };
            assert!((frame.seconds - expected).abs() < 1e-5);
            assert!((frame.target.aspect() - 16.0 / 9.0).abs() < 0.01);
        }
        assert!(matches!(
            video.frames.records.recv_timeout(Duration::from_secs(10)),
            Ok(StreamItem::End(StreamEnd::Finished))
        ));
    }

    #[test]
    fn muxed_sound_and_picture_share_the_file_origin_even_when_seeking() {
        use crate::image_morph::target::{read_file, TargetMedia};
        if !crate::image_morph::tests::ffmpeg_available() {
            return;
        }
        let dir = crate::ffmpeg_pipe::test_support::TempDirGuard::new("morph-offsets");
        for (name, filter, picture, sound) in [
            ("intro.ts", ["-vf", "setpts=PTS+2/TB"], 2.0, 0.0),
            ("late.ts", ["-af", "asetpts=PTS+2/TB"], 0.0, 2.0),
        ] {
            let path = dir.path().join(name);
            assert!(Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=128x72:rate=5:duration=3",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=3"
                ])
                .args(filter)
                .args(["-c:v", "mpeg2video", "-bf", "0", "-c:a", "mp2"])
                .arg(&path)
                .status()
                .unwrap()
                .success());
            let TargetMedia::Video(clip) = read_file(&path).unwrap().media else {
                panic!("expected a video");
            };
            let frames = clip.decode(0.0).unwrap();
            let StreamItem::Record(frame) =
                frames.records.recv_timeout(Duration::from_secs(5)).unwrap()
            else {
                panic!("expected a picture");
            };
            assert!(
                (frame.seconds - picture).abs() < 0.05,
                "{name}: first picture at {}",
                frame.seconds
            );
            for seek in [0.0_f32, 0.4] {
                let first = crate::audio_stream::tests::first_tone(&clip.location(), seek);
                assert!(
                    (first - (sound - seek).max(0.0)).abs() < 0.05,
                    "{name}: sound at {first} after seeking to {seek}"
                );
            }
        }
    }

    #[test]
    fn sound_waits_for_the_mosaic_and_obeys_pause_mute_and_seek() {
        use crate::audio_stream::{tests::play_to_memory, SoundChoice};
        use crate::image_morph::target::{read_file, TargetMedia};
        if !crate::image_morph::tests::ffmpeg_available() {
            return;
        }
        let dir = crate::ffmpeg_pipe::test_support::TempDirGuard::new("morph-sound");
        let path = dir.path().join("sound.mkv");
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/morph/variable.mp4");
        assert!(Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(source)
            .args([
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=8",
                "-c:v",
                "copy",
                "-c:a",
                "pcm_s16le"
            ])
            .arg(&path)
            .status()
            .unwrap()
            .success());
        let TargetMedia::Video(clip) = read_file(&path).unwrap().media else {
            panic!("video")
        };
        let SoundChoice::Track(track) = sound_choice(
            Some(&MediaProbe::Ready(clip.info.clone())),
            &VideoFileSettings::default(),
        ) else {
            panic!("audio")
        };
        assert_eq!(track.stream_index, Some(1));
        let mut video = clip
            .play(Framing::Whole, 60.0, &AudioPlaybackState::without_output())
            .unwrap();
        let mut output = play_to_memory(&mut video.audio, CHANNEL, clip.location(), track);
        let view = Viewpoint {
            transform: Transform::IDENTITY,
            half_extent: Vec2::ONE,
            near: 0.1,
        };
        let run = Run::new(&scattered(12), 0, 1.0, view);
        let colors = Thumbnails::default();
        let tick = |video: &mut Playback, step| {
            video.tick(step, view, (0, 0), &run.items, &colors).unwrap()
        };
        let mut play = step(0.02);
        assert!(output.by_ref().take(4096).all(|sample| sample == 0.0));
        let deadline = Instant::now() + Duration::from_secs(10);
        while video.number == 0 {
            tick(&mut video, play);
            assert!(Instant::now() < deadline);
        }
        while !output.by_ref().take(1024).any(|sample| sample != 0.0) {
            // The decoder can still be working on the next timestamp.
            tick(&mut video, play);
            assert!(Instant::now() < deadline, "no samples reached the sink");
            std::thread::yield_now();
        }
        assert!(matches!(
            video.audio.clock(CHANNEL, 0),
            AudioClock::Playing(_)
        ));
        play.settings.muted = true;
        tick(&mut video, play);
        output.by_ref().take(1024).for_each(drop);
        assert!(output.by_ref().take(4096).all(|sample| sample == 0.0));
        video.controls.toggle_playing(CHANNEL);
        tick(&mut video, play);
        output.by_ref().take(1024).for_each(drop);
        let paused = video.audio.clock(CHANNEL, 0);
        output.by_ref().take(4096).for_each(drop);
        assert_eq!(video.audio.clock(CHANNEL, 0), paused);
        // Seek into the middle of the hold from 0.1 to 3 seconds while paused.
        video
            .controls
            .begin_scrub(CHANNEL, crate::video_controls::ScrubGrab::Track(0.25));
        video.controls.end_slider_drag();
        loop {
            tick(&mut video, play);
            if video.positions.is_some() {
                break;
            }
            assert!(Instant::now() < deadline);
        }
        assert!((video.current.as_ref().unwrap().seconds - 0.1).abs() < 0.001);
        assert!((video.controls.clock(CHANNEL).unwrap().time_seconds() - 2.0).abs() < 0.001);
        assert!(!video.controls.clock_advancing(CHANNEL));
        assert_eq!(video.audio.clock(CHANNEL, 1), AudioClock::Prerolling);

        // Seeking past the end during playback must not wait for an audio
        // sample that cannot exist. A looping player returns to the start.
        video.controls.toggle_playing(CHANNEL);
        video.controls.seek_by(CHANNEL, 10.0);
        play.settings.looping = true;
        while video.controls.clock(CHANNEL).unwrap().time_seconds() != 0.0 {
            tick(&mut video, play);
            assert!(Instant::now() < deadline, "stuck at the end of the track");
            std::thread::yield_now();
        }
    }

    #[test]
    fn a_seek_that_lands_past_the_picture_retries_earlier() {
        if !crate::image_morph::tests::ffmpeg_available() {
            return;
        }
        let dir = crate::ffmpeg_pipe::test_support::TempDirGuard::new("morph-seek");
        let path = dir.path().join("multi.ts");
        assert!(Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=128x72:rate=5:duration=5",
                "-c:v",
                "mpeg2video",
                "-g",
                "10",
                "-bf",
                "0",
            ])
            .arg(&path)
            .status()
            .unwrap()
            .success());
        let crate::image_morph::target::TargetMedia::Video(clip) =
            crate::image_morph::target::read_file(&path).unwrap().media
        else {
            panic!("video")
        };
        let mut video = clip
            .play(Framing::Whole, 30.0, &AudioPlaybackState::without_output())
            .unwrap();
        video.controls.set_playing(CHANNEL, false);
        let view = Viewpoint {
            transform: Transform::IDENTITY,
            half_extent: Vec2::ONE,
            near: 0.1,
        };
        let run = Run::new(&scattered(8), 0, 1.0, view);
        let deadline = Instant::now() + Duration::from_secs(10);
        for time in [2.5, 4.5] {
            video.controls.clock_mut(CHANNEL).seek_to(time);
            loop {
                video
                    .tick(step(0.02), view, (0, 0), &run.items, &Thumbnails::default())
                    .unwrap();
                if video.positions().is_some() {
                    break;
                }
                assert!(Instant::now() < deadline);
                std::thread::yield_now();
            }
            assert!((video.current.as_ref().unwrap().seconds - f64::from(time - 0.1)).abs() < 1e-4);
        }
    }

    #[test]
    fn an_empty_decoder_queue_cannot_grant_a_nominal_frame_of_sound() {
        let (send, frames) = bounded(1);
        let mut video = player(frames, Framing::Whole, Some(1.25), 60.0);
        video.current = Some(Frame {
            target: Arc::new(Target::from_rgba(&[255; 4], 1, 1).unwrap()),
            seconds: 0.0,
        });
        assert_eq!(video.audio_horizon(1.0), 0.0);
        video.pending.push_back(Frame {
            target: video.current.as_ref().unwrap().target.clone(),
            seconds: 0.1,
        });
        assert_eq!(video.audio_horizon(1.0), 0.1);
        drop(send);
    }

    #[test]
    fn a_late_first_picture_waits_for_its_presentation_time() {
        let (send, frames) = bounded(2);
        send.send(StreamItem::Record(Frame {
            target: Arc::new(Target::from_rgba(&[255; 4], 1, 1).unwrap()),
            seconds: 2.0,
        }))
        .unwrap();
        send.send(StreamItem::End(StreamEnd::Finished)).unwrap();
        let view = Viewpoint {
            transform: Transform::IDENTITY,
            half_extent: Vec2::ONE,
            near: 0.1,
        };
        let run = Run::new(&scattered(8), 0, 1.0, view);
        let mut video = player(frames, Framing::Whole, Some(5.0), 60.0);
        let deadline = Instant::now() + Duration::from_secs(5);
        while video.positions().is_none() {
            video
                .tick(step(0.25), view, (0, 0), &run.items, &Thumbnails::default())
                .unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(video.controls.clock(CHANNEL).unwrap().time_seconds(), 2.0);
    }

    #[test]
    fn playback_preserves_long_holds_and_new_catalog_members() {
        let mut viewpoint = Viewpoint {
            transform: Transform::IDENTITY,
            half_extent: Vec2::ONE,
            near: 0.1,
        };
        let points = scattered(8);
        let mut run = Run::new(&points[..4], 0, 1.0, viewpoint);
        let colors = Thumbnails::default();
        let (send, frames) = bounded(4);
        for time in [0.0, 0.1, 3.0, 3.1] {
            send.send(StreamItem::Record(Frame {
                target: Arc::new(Target::from_rgba(&[255; 4], 1, 1).unwrap()),
                seconds: time,
            }))
            .unwrap();
        }
        run.play(player(frames, Framing::Whole, Some(1.25), 30.0), viewpoint);
        let started = Instant::now();
        let advance = |run: &mut Run, viewpoint, number| {
            while run.video.as_ref().unwrap().number < number {
                run.play_frame(step(0.01), viewpoint, &colors).unwrap();
                assert!(started.elapsed() < Duration::from_secs(5));
                std::thread::yield_now();
            }
        };
        advance(&mut run, viewpoint, 1);
        run.adopt(&points, 1);
        run.adopt(&points[4..], 2);
        assert!(run.takes_part());
        advance(&mut run, viewpoint, 2);
        viewpoint.transform = Transform::from_rotation(Quat::from_rotation_y(1.0));
        for _ in 0..25 {
            run.play_frame(step(0.1), viewpoint, &colors).unwrap();
        }
        assert_eq!(run.video.as_ref().unwrap().number, 2);
        advance(&mut run, viewpoint, 3);
        assert!(run
            .shown
            .iter()
            .all(|&position| viewpoint.to_view(position).z > 0.0));
        run.go_home();
        assert!(run.video.is_none());
        assert!(send.send(StreamItem::End(StreamEnd::Finished)).is_err());
    }

    #[test]
    fn timestamp_pipe_uses_presentation_time_and_the_stream_time_base() {
        let (send, times) = bounded(3);
        timestamps(&b"#tb 0: 1/10240\n0, 10, 0, 0, 123, 0x000\n0, 11, 1024, 0, 123, 0x000\n0, 12, 30720, 0, 123, 0x000\n"[..], send);
        assert_eq!(times.iter().collect::<Vec<_>>(), [0.0, 0.1, 3.0]);
    }

    #[test]
    fn a_new_projection_discards_fits_but_preserves_frame_order() {
        let mut viewpoint = Viewpoint {
            transform: Transform::IDENTITY,
            half_extent: Vec2::ONE,
            near: 0.1,
        };
        let mut run = Run::new(&scattered(32), 0, 1.0, viewpoint);
        let colors = Thumbnails::default();
        let (send, frames) = bounded(8);
        let targets: Vec<_> = (0..6)
            .map(|i| {
                let frame = Arc::new(Target::from_rgba(&[i, 0, 0, 255], 1, 1).unwrap());
                send.send(StreamItem::Record(Frame {
                    target: frame.clone(),
                    seconds: f64::from(i) * 0.2,
                }))
                .unwrap();
                frame
            })
            .collect();
        send.send(StreamItem::End(StreamEnd::Finished)).unwrap();
        let mut video = player(frames, Framing::Fill, Some(5.0), 60.0);
        let started = Instant::now();
        let pump = |video: &mut Playback, run: &Run, viewpoint, number| {
            while video.number < number || video.positions.is_none() {
                video
                    .tick(
                        step(0.01),
                        viewpoint,
                        run.fit_revision(),
                        &run.items,
                        &colors,
                    )
                    .unwrap();
                assert!(started.elapsed() < Duration::from_secs(5));
                std::thread::yield_now();
            }
            assert_eq!(video.number, number);
            assert!(Arc::ptr_eq(
                &video.current.as_ref().unwrap().target,
                &targets[number as usize - 1]
            ));
            assert!(video.pending.len() <= LOOKAHEAD);
        };
        pump(&mut video, &run, viewpoint, 1);
        video
            .tick(
                step(0.0),
                viewpoint,
                run.fit_revision(),
                &run.items,
                &colors,
            )
            .unwrap();
        assert_eq!(video.pending.len(), LOOKAHEAD);
        let cancelled = video.worker.as_ref().unwrap().cancelled.clone();
        viewpoint.half_extent = Vec2::splat(0.25);
        video
            .tick(
                step(0.0),
                viewpoint,
                run.fit_revision(),
                &run.items,
                &colors,
            )
            .unwrap();
        assert!(cancelled.is_cancelled());
        pump(&mut video, &run, viewpoint, 1);
        assert!(video
            .positions()
            .unwrap()
            .iter()
            .all(|p| (p.truncate() / p.z).abs().max_element() <= 0.25));
        // So does a picture that turns out to have another shape.
        let cancelled = video.worker.as_ref().unwrap().cancelled.clone();
        let wide = MediaBillboard {
            image_id: run.items[0].image_id,
            point_key: None,
            primary_rev: 0,
            settings_key: "wide".into(),
            path: "wide".into(),
            is_video: true,
            duration_seconds: None,
            source_size: Some(UVec2::new(400, 100)),
            texture_side: 128,
            surface_assets: Default::default(),
        };
        run.follow_loaded([&wide].into_iter());
        video
            .tick(
                step(0.0),
                viewpoint,
                run.fit_revision(),
                &run.items,
                &colors,
            )
            .unwrap();
        assert!(cancelled.is_cancelled());
        pump(&mut video, &run, viewpoint, 1);
        run.adopt(&scattered(17), 1);
        for n in 2..=6 {
            pump(&mut video, &run, viewpoint, n);
            assert_eq!(video.positions().unwrap().len(), 17);
        }
        video
            .tick(
                step(1.0),
                viewpoint,
                run.fit_revision(),
                &run.items,
                &colors,
            )
            .unwrap();
        assert!(!video.controls.clock_advancing(CHANNEL));
    }

    #[test]
    fn an_empty_or_failed_decode_does_not_leave_the_morph_running() {
        for end in [
            StreamEnd::Finished,
            StreamEnd::Failed("/private/file".into()),
        ] {
            let (send, frames) = bounded(1);
            send.send(StreamItem::End(end)).unwrap();
            let mut video = player(frames, Framing::Whole, None, 30.0);
            let viewpoint = Viewpoint {
                transform: Transform::IDENTITY,
                half_extent: Vec2::ONE,
                near: 0.1,
            };
            assert_eq!(
                video.tick(step(0.0), viewpoint, (0, 0), &[], &Thumbnails::default()),
                Err(FAILED)
            );
        }
    }
}
