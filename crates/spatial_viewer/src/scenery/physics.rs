//! A small fixed-step solver. Pictures can turn to face the camera at any
//! time, so their contact shapes are upright cylinders with a radius equal to
//! half the picture width. Looking around cannot shove an entire collection.

use bevy::{platform::collections::HashMap, prelude::*};
use spatial_viewer_ui::scenery::ScenerySettings;

use super::{surface::Basin, Surface};

const STEP: f32 = 1.0 / 90.0;
const RESTITUTION: f32 = 0.38;
/// Bound the work for degenerate layouts where thousands of items start at
/// the same coordinate. Separation spreads them over cells on subsequent steps.
const CELL_CONTACTS: usize = 32;

#[derive(Clone, Copy, Debug)]
pub(super) struct Body {
    pub id: usize,
    pub anchor: Vec3,
    pub position: Vec3,
    pub velocity: Vec3,
    pub half: Vec2,
    pub wet: bool,
}

impl Body {
    pub fn new(id: usize, anchor: Vec3, half: Vec2) -> Self {
        Self {
            id,
            anchor,
            position: anchor,
            velocity: Vec3::ZERO,
            half,
            wet: false,
        }
    }

    pub fn toss(&mut self, unit: f32, forward: Vec3) {
        let forward = forward.xz().normalize_or(Vec2::Y);
        self.velocity = unit * Vec3::new(forward.x * 0.92, 2.6, forward.y * 0.92);
    }

    fn advance(&mut self, surface: &mut Surface, basin: Basin, settings: &ScenerySettings) {
        let unit = basin.unit;
        let local = (self.position.xz() - basin.center.xz()) / unit;
        let gravity = settings.gravity;
        let mut acceleration = -gravity;
        let depth = if settings.water {
            basin.waterline(settings) + unit * surface.waves.height(local)
                - (self.position.y - self.half.y)
        } else {
            0.0
        };
        if depth > 0.0 {
            // The displaced volume rises with immersion. The resulting lift
            // balances the weight when about one eighth is under water.
            let draft = (self.half.y * 0.25).max(unit * 0.045);
            acceleration += gravity.max(0.) * (depth / draft).min(4.);
            let drag = (depth / draft).min(1.) * 7.5;
            self.velocity.y *= (-drag * STEP).exp();
            if !self.wet && self.velocity.y < -0.4 * unit {
                surface
                    .waves
                    .ripple(local, (-self.velocity.y / unit * 0.046).min(0.14));
            }
        }
        self.wet = depth > 0.0;
        self.velocity.y += acceleration * STEP;
        // A weak mooring keeps the layout recognizable after an impact.
        const STIFFNESS: f32 = 1.6;
        let (mooring, damping) = if basin.spreads_rows(settings) {
            // Critical damping on both sides of the waterline. If the
            // first rows slow down on contact, higher rows overtake them
            // and can end up resting on top of their neighbors.
            (basin.mooring(self.anchor, self.id), 2. * STIFFNESS.sqrt())
        } else {
            (self.anchor, if self.wet { 1.8 } else { 0.75 })
        };
        let drift = (mooring - self.position) * Vec3::new(1., 0., 1.);
        self.velocity += drift * (STEP * STIFFNESS);
        self.velocity.x *= 1.0 - STEP * damping;
        self.velocity.z *= 1.0 - STEP * damping;
        // Clamp horizontal drift tightly while letting tall towers fall briskly.
        let horiz = self.velocity.xz().clamp_length_max(5.0 * unit);
        self.velocity.x = horiz.x;
        self.velocity.z = horiz.y;
        self.velocity.y = self.velocity.y.clamp(-32.0 * unit, 32.0 * unit);
        self.position += self.velocity * STEP;
    }

    fn constrain(&mut self, surface: &Surface, basin: Basin, settings: &ScenerySettings) {
        // Even a plain backdrop needs a catch plane and a finite limit for
        // inverted gravity. The water-only plane follows the tide from below.
        let floor = surface.ground.as_ref().map_or_else(
            || {
                if settings.water {
                    basin.waterline(settings) - 2.0 * basin.unit
                } else {
                    basin.center.y
                }
            },
            |ground| ground.height(self.position.xz()),
        ) + self.half.y;
        let ceiling = self.anchor.y.max(floor).max(basin.waterline(settings)) + 3.0 * basin.unit;
        if self.position.y < floor {
            self.position.y = floor;
            if self.velocity.y < 0.0 {
                self.velocity.y = if self.velocity.y < -0.16 * basin.unit {
                    -self.velocity.y * RESTITUTION
                } else {
                    0.0
                };
            }
        } else if self.position.y > ceiling {
            self.position.y = ceiling;
            self.velocity.y = self.velocity.y.min(0.);
        }
    }
}

/// Contact normal points from a to b. Both pictures have equal mass.
fn collide(a: &mut Body, b: &mut Body, unit: f32) {
    let delta = b.position - a.position;
    let overlap_y = a.half.y + b.half.y - delta.y.abs();
    let horizontal = delta.xz();
    let width = a.half.x + b.half.x;
    if overlap_y <= 0. || horizontal.length_squared() >= width * width {
        return;
    }
    let distance = horizontal.length();
    let (normal, overlap) = if overlap_y < width - distance && delta.y != 0. {
        (Vec3::Y * delta.y.signum(), overlap_y)
    } else {
        let axis = horizontal.try_normalize().unwrap_or_else(|| {
            // Coincident centers have no preferred direction. Derive one
            // from the pair, independent of hash-table iteration order.
            Vec2::from_angle((a.id ^ b.id) as f32 * 2.399_963)
        });
        (Vec3::new(axis.x, 0., axis.y), width - distance)
    };
    let correction = normal * (0.5 * overlap);
    a.position -= correction;
    b.position += correction;
    let speed = (b.velocity - a.velocity).dot(normal);
    if speed < 0. {
        // Resting and squished thin contacts damp cleanly without micro-bounce
        // jitter while real impacts retain elastic bounce.
        let restitution = if speed < -0.22 * unit {
            RESTITUTION
        } else {
            0.0
        };
        let impulse = normal * (0.5 * (1. + restitution) * speed);
        a.velocity += impulse;
        b.velocity -= impulse;
    }
}

#[derive(Default)]
pub(super) struct Solver {
    remaining: f32,
    cells: HashMap<IVec3, usize>,
    previous: Vec<Option<usize>>,
}

impl Solver {
    /// The head at each cell points to items already processed. Each pair
    /// therefore meets at most once per pass, in reproducible order.
    fn contacts(&mut self, bodies: &mut [Body], unit: f32) {
        self.cells.clear();
        self.previous.clear();
        let cell_size = bodies
            .iter()
            .fold(unit, |size, b| size.max(2.0 * b.half.max_element()));
        for index in 0..bodies.len() {
            let (earlier, remaining) = bodies.split_at_mut(index);
            let body = &mut remaining[0];
            let cell = (body.position / cell_size).floor().as_ivec3();
            for x in -1..=1 {
                for y in -1..=1 {
                    for z in -1..=1 {
                        let neighbor = cell + IVec3::new(x, y, z);
                        let mut current = self.cells.get(&neighbor).copied();
                        for _ in 0..CELL_CONTACTS {
                            let Some(i) = current else { break };
                            collide(&mut earlier[i], body, unit);
                            current = self.previous[i];
                        }
                    }
                }
            }
            self.previous.push(self.cells.insert(cell, index));
        }
    }

    pub fn tick(
        &mut self,
        dt: f32,
        bodies: &mut [Body],
        surface: &mut Surface,
        basin: Basin,
        settings: &ScenerySettings,
    ) {
        // A slow decode or a suspended window cannot create unbounded catch-up.
        self.remaining += dt.clamp(0., 0.1);
        while self.remaining + 1e-7 >= STEP {
            self.remaining -= STEP;
            surface.waves.advance(STEP);
            for body in &mut *bodies {
                body.advance(surface, basin, settings);
            }
            if settings.collisions && bodies.len() > 1 {
                self.contacts(bodies, basin.unit);
            }
            for body in &mut *bodies {
                body.constrain(surface, basin, settings);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_geometry::bounds_of;

    fn simulate(
        settings: &ScenerySettings,
        bodies: &mut [Body],
        fps: usize,
        seconds: usize,
    ) -> Surface {
        let basin = Basin::new(bounds_of([Vec3::ZERO]), 4.);
        let mut solver = Solver::default();
        let mut surface = Surface::default();
        surface.waves.set_amplitude(settings.waves);
        for _ in 0..fps * seconds {
            solver.tick(1. / fps as f32, bodies, &mut surface, basin, settings);
        }
        surface
    }

    fn card(id: usize, pos: Vec3) -> Body {
        Body::new(id, pos, Vec2::new(1., 2.))
    }

    #[test]
    fn an_impact_launches_a_wave_then_floats_at_the_displacement_depth() {
        let mut bodies = [card(1, Vec3::Y * 4.)];
        let settings = ScenerySettings {
            waves: 0.,
            ..default()
        };
        let surface = simulate(&settings, &mut bodies, 60, 1);
        assert!(surface.waves.rings.iter().any(|ring| ring.w > 0.));
        simulate(&settings, &mut bodies, 60, 4);
        assert!(bodies[0].wet);
        assert!((bodies[0].position.y - (-2.6 + 2.0 - 0.5)).abs() < 0.002);
        assert!(bodies[0].velocity.y.abs() < 0.002);
    }

    #[test]
    fn signed_gravity_and_a_dry_catch_plane_work_at_different_refresh_rates() {
        let start = card(0, Vec3::ZERO);
        for gravity in [-5., 0., 9.81] {
            let prefs = ScenerySettings {
                gravity,
                water: false,
                ..default()
            };
            let mut a = [start];
            let mut b = [start];
            simulate(&prefs, &mut a, 30, 2);
            simulate(&prefs, &mut b, 144, 2);
            assert!(a[0].position.distance(b[0].position) < 0.001);
            if gravity < 0. {
                assert!(a[0].position.y > 9.);
            } else if gravity == 0. {
                assert_eq!(a[0].position, Vec3::ZERO);
            } else {
                assert!((a[0].position.y + 0.6).abs() < 0.001);
            }
        }
    }

    #[test]
    fn collisions_separate_coincident_bodies_and_conserve_linear_momentum() {
        let mut a = card(0, -Vec3::X * 0.95);
        let mut b = card(1, Vec3::X * 0.95);
        a.velocity = Vec3::X * 2.;
        collide(&mut a, &mut b, 4.0);
        assert!((b.position.x - a.position.x - 2.).abs() < 1e-6);
        assert!(b.velocity.x > a.velocity.x);
        assert_eq!(a.velocity + b.velocity, Vec3::X * 2.);
        let mut pair = [card(7, Vec3::ZERO), card(5, Vec3::ZERO)];
        let mut prefs = ScenerySettings {
            gravity: 0.,
            water: false,
            collisions: false,
            ..default()
        };
        simulate(&prefs, &mut pair, 60, 1);
        assert_eq!(pair[0].position, pair[1].position);
        prefs.collisions = true;
        simulate(&prefs, &mut pair, 60, 1);
        assert!((pair[0].position.distance(pair[1].position) - 2.).abs() < 0.001);
    }

    #[test]
    fn a_wall_of_pictures_can_settle_on_the_lake_without_stacking() {
        let unit = 4.;
        let mut bodies: Vec<_> = (0..4 * 48)
            .map(|id| card(id, Vec3::new((id % 4) as f32, (id / 4) as f32, 0.) * unit))
            .collect();
        let basin = Basin::new(bounds_of(bodies.iter().map(|body| body.anchor)), unit);
        let mut settings = ScenerySettings::default();
        settings.apply_preset(spatial_viewer_ui::scenery::Preset::Lagoon);
        let mut surface = Surface {
            ground: Some(super::super::Ground::new(basin, true)),
            ..default()
        };
        surface.waves.set_amplitude(settings.waves);
        let mut solver = Solver::default();
        for _ in 0..1_200 {
            solver.tick(1. / 60., &mut bodies, &mut surface, basin, &settings);
        }
        for body in &bodies {
            assert!(
                body.wet,
                "picture {} stacked at {:?}",
                body.id, body.position
            );
            assert!(
                body.position
                    .xz()
                    .distance(basin.mooring(body.anchor, body.id).xz())
                    < 0.1
            );
        }
    }

    #[test]
    fn very_high_3d_tower_collapses_completely_to_the_lake() {
        let unit = 4.;
        // 2x2 footprint x 120 levels = 480 stacked billboards (480 world units high)
        let mut bodies: Vec<_> = (0..480)
            .map(|id| {
                let col = id % 4;
                let level = id / 4;
                card(
                    id,
                    Vec3::new((col % 2) as f32, level as f32, (col / 2) as f32) * unit,
                )
            })
            .collect();
        let basin = Basin::new(bounds_of(bodies.iter().map(|body| body.anchor)), unit);
        let mut settings = ScenerySettings::default();
        settings.apply_preset(spatial_viewer_ui::scenery::Preset::Lagoon);
        let mut surface = Surface {
            ground: Some(super::super::Ground::new(basin, true)),
            ..default()
        };
        surface.waves.set_amplitude(settings.waves);
        let mut solver = Solver::default();
        for _ in 0..900 {
            solver.tick(1. / 60., &mut bodies, &mut surface, basin, &settings);
        }
        for body in &bodies {
            assert!(
                body.wet,
                "tower element {} failed to fall and settle on water (y={}, anchor_y={})",
                body.id, body.position.y, body.anchor.y
            );
        }
    }

    #[test]
    fn squished_billboards_settle_without_micro_jitter() {
        // Five tightly squished billboards whose anchors overlap by 40% of their
        // width, pressed inward by the mooring spring on calm water.
        let unit = 4.;
        let mut bodies: Vec<_> = (0..5)
            .map(|id| {
                Body::new(
                    id,
                    Vec3::new(id as f32 * 1.2, 0.0, 0.0),
                    Vec2::new(1.0, 2.0),
                )
            })
            .collect();
        let basin = Basin::new(bounds_of(bodies.iter().map(|b| b.anchor)), unit);
        let settings = ScenerySettings {
            waves: 0.,
            collisions: true,
            ..default()
        };
        let mut surface = Surface::default();
        let mut solver = Solver::default();
        // Let the squished cluster settle for 5 seconds.
        for _ in 0..300 {
            solver.tick(1. / 60., &mut bodies, &mut surface, basin, &settings);
        }
        // Measure max frame-to-frame displacement over the next 2 seconds.
        let mut max_step = 0.0f32;
        let mut prev: Vec<Vec3> = bodies.iter().map(|b| b.position).collect();
        for _ in 0..120 {
            solver.tick(1. / 60., &mut bodies, &mut surface, basin, &settings);
            for (body, old) in bodies.iter().zip(prev.iter_mut()) {
                max_step = max_step.max(body.position.distance(*old));
                *old = body.position;
            }
        }
        assert!(
            max_step < 0.002 * unit,
            "squished cluster jittered by {max_step} world units per frame (unit={unit})"
        );
    }

    #[test]
    fn toss_lifts_the_picture_and_the_mooring_returns_it() {
        let mut bodies = [card(0, Vec3::ZERO)];
        bodies[0].toss(4., Vec3::NEG_Z);
        let settings = ScenerySettings {
            water: false,
            ..default()
        };
        simulate(&settings, &mut bodies, 90, 1);
        assert!(bodies[0].position.y > 4. && bodies[0].position.z < -1.);
        simulate(&settings, &mut bodies, 90, 15);
        assert!(bodies[0].position.z.abs() < 0.015);
        assert!(bodies[0].position.is_finite());
    }
}
