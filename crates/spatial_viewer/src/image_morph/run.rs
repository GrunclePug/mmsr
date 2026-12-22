//! One morph from start to restored layout: where every item is, where it is
//! headed, and the solver that decides.

use std::{
    collections::HashMap,
    ops::ControlFlow,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, PoisonError,
    },
    thread::JoinHandle,
};

use bevy::prelude::*;
use crossbeam_channel::{Receiver, Sender, TryRecvError};
use spatial_morph::{solve, Colors, Framing, Problem, Progress, Stage, Target, Thumbnail, View};

use super::{
    thumbnails::{Face, Thumbnails},
    video::Playback,
};
use crate::image_loading::{content_half_extents, BillboardPoint, MediaBillboard};

/// Natural frequency of the springs that carry items, in radians per second.
/// They are critically damped and all alike, so items that set off together
/// keep their order in depth the whole way.
const SPRING_FREQUENCY: f32 = 4.0;
/// Items first gather on screen. What the solver finds meanwhile waits, so the
/// two stages read as two movements.
const GATHER_SECONDS: f32 = 1.4;
const COLOR_BATCH_SECONDS: f32 = 0.5;
/// Nothing in flight comes closer to the starting viewpoint than this many
/// item sizes, or it would cover the view.
const CLEARANCE: f32 = 2.5;
/// Distance to the goal, in item sizes, that counts as having arrived.
const ARRIVED: f32 = 2e-3;

/// The view a morph is made for, frozen for stills and live for video.
#[derive(Clone, Copy, Debug)]
pub(super) struct Viewpoint {
    pub transform: Transform,
    /// Half the view's width and height at a distance of one.
    pub half_extent: Vec2,
    /// Anything closer is not drawn.
    pub near: f32,
}

impl Viewpoint {
    pub(super) fn view(self) -> View {
        View {
            half_extent: self.half_extent,
            near: self.near,
        }
    }

    pub(super) fn to_view(self, position: Vec3) -> Vec3 {
        let local = self.transform.rotation.inverse() * (position - self.transform.translation);
        Vec3::new(local.x, local.y, -local.z)
    }

    fn to_world(self, view: Vec3) -> Vec3 {
        self.transform.translation + self.transform.rotation * Vec3::new(view.x, view.y, -view.z)
    }
}

pub(super) struct Item {
    pub image_id: usize,
    key: ItemKey,
    pub face: Face,
    /// Where the layout has it.
    home: Vec3,
    /// Where it last set off from.
    origin: Vec3,
    pub(super) position: Vec3,
    pub velocity: Vec3,
    goal: Vec3,
    /// By the size its picture turned out to have, or else the catalog's. A
    /// picture of unknown size is a square until it is loaded.
    pub half_extent: Vec2,
    /// By the catalog alone.
    listed_half_extent: Vec2,
    /// Size of its picture when it was last loaded.
    loaded_size: Option<UVec2>,
    scale: f32,
    /// Its place in the problem being solved, unless it joined later.
    solving: Option<usize>,
}

/// What an item is recognized by when the catalog is laid out anew.
type ItemKey = Arc<str>;

impl Item {
    fn new(point: &BillboardPoint, world_size: f32) -> Option<Self> {
        let half_extent = half_extent_of(point, world_size);
        Some(Self {
            image_id: point.image_id,
            key: point.settings_key(),
            face: Face::of(point)?,
            home: point.position,
            origin: point.position,
            position: point.position,
            velocity: Vec3::ZERO,
            goal: point.position,
            half_extent,
            listed_half_extent: half_extent,
            loaded_size: None,
            scale: point.scale,
            solving: None,
        })
    }

    fn take_loaded_size(&mut self, size: UVec2, world_size: f32) {
        self.loaded_size = Some(size);
        self.half_extent = content_half_extents(Some(size), world_size) * self.scale;
    }

    /// One exact step of a critically damped spring, stable at any length.
    fn advance(&mut self, seconds: f32) {
        let offset = self.position - self.goal;
        let momentum = self.velocity + offset * SPRING_FREQUENCY;
        let decay = (-SPRING_FREQUENCY * seconds).exp();
        self.position = self.goal + (offset + momentum * seconds) * decay;
        self.velocity = (self.velocity - momentum * SPRING_FREQUENCY * seconds) * decay;
    }
}

fn half_extent_of(point: &BillboardPoint, world_size: f32) -> Vec2 {
    content_half_extents(point.source_size, world_size) * point.scale
}

pub(super) struct Run {
    viewpoint: Viewpoint,
    pub items: Vec<Item>,
    /// Different for every list of items there has been.
    pub items_revision: u64,
    /// Different for every change to how large they are since then.
    pub sizes_revision: u64,
    pub item_of: HashMap<usize, usize>,
    /// Where each item is shown.
    pub shown: Vec<Vec3>,
    world_size: f32,
    solver: Option<Solver>,
    pub(super) video: Option<Playback>,
    /// The layout the homes were taken from.
    pub generation: u64,
    /// Items are heading home for good.
    pub returning: bool,
    moving: bool,
    /// Of the arrangement items are headed for, if there is one.
    pub likeness: Option<f32>,
    /// An item being arranged changed its looks or went away, and the solver
    /// measures something else than what is shown.
    altered: bool,
}

impl Run {
    /// Items where the catalog has them now, headed nowhere.
    pub(super) fn new(
        points: &[BillboardPoint],
        generation: u64,
        world_size: f32,
        viewpoint: Viewpoint,
    ) -> Self {
        let mut run = Self {
            viewpoint,
            items: Vec::new(),
            items_revision: 0,
            sizes_revision: 0,
            item_of: HashMap::new(),
            shown: Vec::new(),
            world_size,
            solver: None,
            video: None,
            generation,
            returning: false,
            moving: false,
            likeness: None,
            altered: false,
        };
        run.set_items(
            points
                .iter()
                .filter_map(|point| Item::new(point, world_size))
                .collect(),
        );
        run
    }

    fn set_items(&mut self, items: Vec<Item>) {
        self.item_of = items
            .iter()
            .enumerate()
            .map(|(index, item)| (item.image_id, index))
            .collect();
        self.items = items;
        static REVISIONS: AtomicU64 = AtomicU64::new(1);
        self.items_revision = REVISIONS.fetch_add(1, Ordering::Relaxed);
        self.update_shown();
    }

    /// Has items take the shape of what is loaded for them, which is what is
    /// shown even where the catalog says otherwise.
    pub(super) fn follow_loaded<'a>(&mut self, loaded: impl Iterator<Item = &'a MediaBillboard>) {
        for billboard in loaded {
            let (Some(size), Some(&index)) =
                (billboard.source_size, self.item_of.get(&billboard.image_id))
            else {
                continue;
            };
            let item = &mut self.items[index];
            if item.loaded_size == Some(size) {
                continue;
            }
            let before = item.half_extent;
            item.take_loaded_size(size, self.world_size);
            if item.half_extent == before {
                continue;
            }
            self.sizes_revision += 1;
            if item.solving.is_some() {
                self.altered = true;
                self.likeness = None;
            }
        }
    }

    /// Different whenever the items or their sizes are.
    pub(super) fn fit_revision(&self) -> (u64, u64) {
        (self.items_revision, self.sizes_revision)
    }

    fn update_shown(&mut self) {
        self.shown = (0..self.items.len())
            .map(|index| self.shown_position(index))
            .collect();
    }

    /// Starts over from where everything is now, seen from `viewpoint` against
    /// a background of this color.
    pub(super) fn start(
        &mut self,
        target: Arc<Target>,
        framing: Framing,
        viewpoint: Viewpoint,
        background: [u8; 3],
    ) {
        self.video = None;
        self.set_off();
        self.viewpoint = viewpoint;
        self.returning = false;
        self.likeness = None;
        self.altered = false;
        let mut positions = Vec::with_capacity(self.items.len());
        let mut half_extents = Vec::with_capacity(self.items.len());
        for (index, item) in self.items.iter_mut().enumerate() {
            item.solving = Some(index);
            positions.push(viewpoint.to_view(item.position));
            half_extents.push(item.half_extent);
        }
        self.solver = Some(Solver::spawn(
            Problem {
                view: viewpoint.view(),
                framing,
                target,
                background,
                positions,
                half_extents,
            },
            self.items
                .iter()
                .map(|item| item.face.key.clone())
                .enumerate()
                .collect(),
        ));
    }

    pub(super) fn play(&mut self, video: Playback, viewpoint: Viewpoint) {
        self.stop();
        self.viewpoint = viewpoint;
        self.likeness = None;
        self.moving = true;
        self.video = Some(video);
        self.include_all_items();
    }

    fn include_all_items(&mut self) {
        for (index, item) in self.items.iter_mut().enumerate() {
            item.solving = Some(index);
        }
    }

    /// Apply the complete fit directly. The much slower springs used for
    /// stills would blend several seconds of different frames together.
    pub(super) fn play_frame(
        &mut self,
        step: super::video::Step,
        viewpoint: Viewpoint,
        thumbnails: &Thumbnails,
    ) -> Result<(), &'static str> {
        let revision = self.fit_revision();
        let Some(video) = &mut self.video else {
            return Ok(());
        };
        self.viewpoint = viewpoint;
        video.tick(step, viewpoint, revision, &self.items, thumbnails)?;
        if let Some(positions) = video.positions() {
            for ((item, shown), &position) in
                self.items.iter_mut().zip(&mut self.shown).zip(positions)
            {
                *shown = viewpoint.to_world(position);
                item.position = *shown;
                item.goal = *shown;
                item.velocity = Vec3::ZERO;
            }
        }
        Ok(())
    }

    /// From here on, everything flies from where it is shown now.
    fn set_off(&mut self) {
        for (item, &shown) in self.items.iter_mut().zip(&self.shown) {
            item.position = shown;
            item.origin = shown;
        }
    }

    /// Holds everything where it is shown now.
    pub(super) fn stop(&mut self) {
        self.video = None;
        self.solver = None;
        self.returning = false;
        if !self.moving {
            return;
        }
        self.likeness = None;
        self.set_off();
        for item in &mut self.items {
            item.goal = item.position;
            item.velocity = Vec3::ZERO;
        }
    }

    pub(super) fn go_home(&mut self) {
        self.video = None;
        self.solver = None;
        self.likeness = None;
        self.set_off();
        self.returning = true;
        for item in &mut self.items {
            item.goal = item.home;
        }
        self.moving = true;
    }

    /// Whether the catalog still has the items it was last matched with, where
    /// they were and looking the same.
    pub(super) fn shows(&self, points: &[BillboardPoint], generation: u64) -> bool {
        let mut items = self.items.iter();
        self.generation == generation
            && points
                .iter()
                .filter(|point| point.is_decodable())
                .all(|point| {
                    items.next().is_some_and(|item| {
                        item.image_id == point.image_id
                            && item.home == point.position
                            && item.listed_half_extent == half_extent_of(point, self.world_size)
                            && item.face.is_of(point)
                    })
                })
            && items.next().is_none()
    }

    /// Matches the items with a catalog that has changed. Items that were part
    /// of the morph stay in it, others stand where the layout has them.
    pub(super) fn adopt(&mut self, points: &[BillboardPoint], generation: u64) {
        self.generation = generation;
        let mut previous: HashMap<ItemKey, Item> = std::mem::take(&mut self.items)
            .into_iter()
            .map(|item| (item.key.clone(), item))
            .collect();
        let mut altered = false;
        let items = points
            .iter()
            .filter_map(|point| {
                let mut item = Item::new(point, self.world_size)?;
                if let Some(before) = previous.remove(&item.key) {
                    if let Some(size) = before
                        .loaded_size
                        .filter(|_| before.face.key == item.face.key)
                    {
                        item.take_loaded_size(size, self.world_size);
                    }
                    altered |= before.solving.is_some()
                        && (before.face.key != item.face.key
                            || before.half_extent != item.half_extent);
                    item.origin = before.origin;
                    item.position = before.position;
                    item.velocity = before.velocity;
                    item.solving = before.solving;
                    item.goal = if self.returning || before.goal == before.home {
                        item.home
                    } else {
                        before.goal
                    };
                }
                Some(item)
            })
            .collect();
        if altered || previous.values().any(|item| item.solving.is_some()) {
            self.altered = true;
            self.likeness = None;
        }
        self.set_items(items);
        if self.video.is_some() {
            // Video refits every member, including arrivals still being sampled.
            self.include_all_items();
        }
        self.moving = true;
    }

    /// Whether any item is left that the morph was made for.
    pub(super) fn takes_part(&self) -> bool {
        self.items.iter().any(|item| item.solving.is_some())
    }

    /// Hands the solver the colors read since the last time, and takes its
    /// latest arrangement.
    pub(super) fn exchange(&mut self, seconds: f32, thumbnails: &Thumbnails) {
        let Some(solver) = &mut self.solver else {
            return;
        };
        solver.running_seconds += seconds;
        solver.send_colors(seconds, thumbnails);
        let finished = solver.thread.is_finished();
        let Some(update) = solver.take_update() else {
            if finished && solver.running_seconds > GATHER_SECONDS && !self.moving {
                self.solver = None;
            }
            return;
        };
        self.likeness = (update.stage != Stage::Fitted && !self.altered).then_some(update.likeness);
        for item in &mut self.items {
            if let Some(&position) = item.solving.and_then(|index| update.positions.get(index)) {
                item.goal = self.viewpoint.to_world(position);
            }
        }
        self.moving = true;
    }

    /// Flies on, and returns whether everything has just come to rest.
    pub(super) fn advance(&mut self, seconds: f32) -> bool {
        if !self.moving || self.video.is_some() {
            return false;
        }
        let arrived = self.world_size * ARRIVED;
        let mut moving = false;
        for item in &mut self.items {
            item.advance(seconds);
            if item.position.distance_squared(item.goal) > arrived * arrived
                || item.velocity.length_squared() > arrived * arrived
            {
                moving = true;
            }
        }
        if moving {
            self.update_shown();
        } else {
            self.land();
        }
        !moving
    }

    /// Ends the flight at once.
    pub(super) fn land(&mut self) {
        for item in &mut self.items {
            item.position = item.goal;
            item.velocity = Vec3::ZERO;
        }
        self.moving = false;
        self.update_shown();
    }

    pub(super) fn is_moving(&self) -> bool {
        self.moving
    }

    /// The catalog's items where they are shown rather than where the layout
    /// has them, for what has to follow that.
    pub(super) fn as_shown(&self, points: &[BillboardPoint]) -> Vec<BillboardPoint> {
        let place = |point: &BillboardPoint| self.place_of(point.image_id);
        points
            .iter()
            .map(|point| BillboardPoint {
                position: place(point).unwrap_or(point.position),
                ..point.clone()
            })
            .collect()
    }

    pub(super) fn place_of(&self, image_id: usize) -> Option<Vec3> {
        Some(self.shown[*self.item_of.get(&image_id)?])
    }

    /// The stage items are flying for, or `None` once all have arrived.
    pub(super) fn stage(&self) -> Option<Stage> {
        self.video
            .as_ref()
            .map(|_| Stage::Matching)
            .or_else(|| self.solver.as_ref().map(|solver| solver.stage))
    }

    /// Where an item is shown. Passing the viewpoint, it swerves around it at
    /// the same depth, so nothing flies through the viewer's face.
    fn shown_position(&self, index: usize) -> Vec3 {
        let item = &self.items[index];
        let clearance = CLEARANCE * self.world_size;
        let view = self.viewpoint.to_view(item.position);
        // Items whose place is right here stay there until they leave.
        let from_rest = item
            .position
            .distance(item.origin)
            .min(item.position.distance(item.goal));
        if from_rest == 0.0 || view.length_squared() >= clearance * clearance {
            return item.position;
        }
        let aside = view.truncate();
        let reach = (clearance * clearance - view.z * view.z).max(0.0).sqrt();
        let direction = aside.try_normalize().unwrap_or_else(|| {
            Vec2::from_angle(index as f32 * std::f32::consts::PI * (3.0 - 5f32.sqrt()))
        });
        let strength = (from_rest / self.world_size).min(1.0);
        self.viewpoint
            .to_world(aside.lerp(direction * reach, strength).extend(view.z))
    }
}

/// `spatial_morph::solve` on a thread of its own.
struct Solver {
    thread: JoinHandle<()>,
    shared: Arc<Shared>,
    /// Dropped once every color was sent.
    colors: Option<Sender<Vec<(usize, Thumbnail)>>>,
    /// Items whose colors the solver does not have yet, by face.
    uncolored: Vec<(usize, Arc<str>)>,
    since_colors: f32,
    running_seconds: f32,
    stage: Stage,
}

#[derive(Default)]
struct Shared {
    stopped: AtomicBool,
    /// The fitted arrangement, kept apart so it is never skipped.
    fitted: Mutex<Option<Update>>,
    latest: Mutex<Option<Update>>,
}

struct Update {
    stage: Stage,
    likeness: f32,
    positions: Vec<Vec3>,
}

impl Solver {
    fn spawn(problem: Problem, uncolored: Vec<(usize, Arc<str>)>) -> Self {
        let shared = Arc::new(Shared::default());
        let (colors, receiver) = crossbeam_channel::unbounded();
        let on_thread = shared.clone();
        let thread = std::thread::spawn(move || {
            let _ = solve(
                &problem,
                |may_block| receive_colors(&receiver, may_block),
                |progress| on_thread.report(progress),
            );
        });
        Self {
            thread,
            shared,
            colors: Some(colors),
            uncolored,
            // The first batch goes out at once.
            since_colors: COLOR_BATCH_SECONDS,
            running_seconds: 0.0,
            stage: Stage::Fitted,
        }
    }

    fn send_colors(&mut self, seconds: f32, thumbnails: &Thumbnails) {
        let all_read = !thumbnails.is_reading();
        self.since_colors += seconds;
        if self.colors.is_none() || (self.since_colors < COLOR_BATCH_SECONDS && !all_read) {
            return;
        }
        self.since_colors = 0.0;
        let mut batch = Vec::new();
        self.uncolored.retain(|(item, face)| {
            let read = thumbnails.get(face);
            if let Some(Some(thumbnail)) = read {
                batch.push((*item, *thumbnail));
            }
            read.is_none()
        });
        if let Some(colors) = &self.colors {
            if !batch.is_empty() {
                let _ = colors.send(batch);
            }
        }
        if all_read || self.uncolored.is_empty() {
            self.colors = None;
        }
    }

    fn take_update(&mut self) -> Option<Update> {
        let take = |slot: &Mutex<Option<Update>>| {
            slot.lock().unwrap_or_else(PoisonError::into_inner).take()
        };
        let update = take(&self.shared.fitted).or_else(|| {
            (self.running_seconds >= GATHER_SECONDS)
                .then(|| take(&self.shared.latest))
                .flatten()
        })?;
        self.stage = update.stage;
        Some(update)
    }
}

impl Drop for Solver {
    fn drop(&mut self) {
        self.shared.stopped.store(true, Ordering::Relaxed);
    }
}

impl Shared {
    fn report(&self, progress: Progress) -> ControlFlow<()> {
        if self.stopped.load(Ordering::Relaxed) {
            return ControlFlow::Break(());
        }
        let slot = match progress.stage {
            Stage::Fitted => &self.fitted,
            _ => &self.latest,
        };
        *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(Update {
            stage: progress.stage,
            likeness: progress.likeness,
            positions: progress.positions.to_vec(),
        });
        ControlFlow::Continue(())
    }
}

fn receive_colors(receiver: &Receiver<Vec<(usize, Thumbnail)>>, may_block: bool) -> Colors {
    let mut colors = Colors::default();
    if may_block {
        match receiver.recv() {
            Ok(batch) => colors.arrived.extend(batch),
            Err(_) => colors.complete = true,
        }
    }
    loop {
        match receiver.try_recv() {
            Ok(batch) => colors.arrived.extend(batch),
            Err(TryRecvError::Empty) => return colors,
            Err(TryRecvError::Disconnected) => {
                colors.complete = true;
                return colors;
            }
        }
    }
}
