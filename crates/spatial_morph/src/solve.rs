//! The whole pipeline, from a fitted mosaic to a refined one.

use std::{ops::ControlFlow, sync::Arc};

use bevy_math::{Vec2, Vec3};

use crate::{
    color::{srgb_to_lab, Thumbnail, SOLVER_CELLS},
    fit::{fit, Fit, Framing, View},
    random::Random,
    raster::{Cells, Place, Raster, Scene},
    refine::Refine,
    rough::Rough,
    target::Target,
};

/// Swaps tried per item between reports.
const SWAPS_PER_ITEM: usize = 12;
/// The rough pass is done when a round saves less than this fraction of the
/// cost.
const SETTLED_GAIN: f32 = 0.0015;
/// Rounds the rough pass may take for one set of colors.
const MAX_ROUNDS: usize = 600;
const MAX_STEPS: usize = 1200;
/// Steps of descent without [`MIN_GAIN`] before giving up.
const PATIENCE: usize = 60;
/// Fraction the loss must drop by to count as an improvement.
const MIN_GAIN: f32 = 0.002;
const RATE: f32 = 0.04;
/// Steps over which the rate falls by half.
const RATE_HALVING: f32 = 250.0;

/// Everything the solver needs to know up front. Items are in view space: `x`
/// right, `y` up, `z` away from the viewpoint.
pub struct Problem {
    pub view: View,
    pub framing: Framing,
    pub target: Arc<Target>,
    /// Color of the view where no item is drawn.
    pub background: [u8; 3],
    pub positions: Vec<Vec3>,
    /// Half width and height of each item.
    pub half_extents: Vec<Vec2>,
}

/// Thumbnails that became available since they were last asked for.
#[derive(Default)]
pub struct Colors {
    pub arrived: Vec<(usize, Thumbnail)>,
    /// No more will come.
    pub complete: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Every item has a place on screen; colors have not been looked at.
    Fitted,
    /// Swapping items between places.
    Matching,
    /// Following the gradient.
    Refining,
    /// Nothing left to improve.
    Settled,
}

/// Where every item should be now.
pub struct Progress<'a> {
    pub stage: Stage,
    /// How much of the distance between an unsorted mosaic and the picture is
    /// gone, from 0 to 1.
    pub likeness: f32,
    /// View-space position of each item.
    pub positions: &'a [Vec3],
}

/// Runs the pipeline, calling `report` with every improvement until it breaks
/// or nothing improves any more.
///
/// `colors` is asked for new thumbnails between rounds. Its argument tells
/// whether there is nothing left to do without them, and so whether it may
/// block.
pub fn solve(
    problem: &Problem,
    mut colors: impl FnMut(bool) -> Colors,
    mut report: impl FnMut(Progress) -> ControlFlow<()>,
) -> ControlFlow<()> {
    let fit = fit(
        problem.view,
        problem.framing,
        problem.target.aspect(),
        &problem.positions,
        &problem.half_extents,
    );
    let fitted = slot_places(&fit, &fit.items);
    let mut reporter = Reporter {
        report: &mut report,
        positions: vec![Vec3::ZERO; fitted.len()],
        baseline: None,
    };
    reporter.send(Stage::Fitted, 0.0, &fitted)?;
    if fitted.is_empty() {
        return reporter.send(Stage::Settled, 0.0, &[]);
    }
    let Some(matched) = match_places(problem, &fit, &mut colors, &mut reporter)? else {
        return reporter.send(Stage::Settled, 0.0, &fitted);
    };
    let (loss, places) = fine_tune(problem, &fit, matched, &mut reporter)?;
    reporter.send(Stage::Settled, loss, &places)
}

/// The mosaic after matching, and what it takes to draw it.
struct Matched {
    places: Vec<Place>,
    cells: Vec<Cells>,
    raster: Raster,
}

/// Swaps items between places, taking in colors as they come, until neither
/// helps any more. `None` without a single color to go by.
fn match_places<F: FnMut(Progress) -> ControlFlow<()>>(
    problem: &Problem,
    fit: &Fit,
    colors: &mut impl FnMut(bool) -> Colors,
    reporter: &mut Reporter<F>,
) -> ControlFlow<(), Option<Matched>> {
    let count = problem.positions.len();
    // Items without a thumbnail are drawn in the background's color, so they
    // neither help nor hurt wherever they are.
    let background = srgb_to_lab(problem.background);
    let mut cells: Vec<Cells> = vec![[background; SOLVER_CELLS]; count];
    // What likeness is measured against must not depend on where items start,
    // or a second morph would look worse for starting out well.
    let mut unsorted = fit.items.clone();
    Random::seeded(1).shuffle(&mut unsorted);
    let unsorted = slot_places(fit, &unsorted);

    let mut rough = Rough::new(fit, &problem.target, &problem.positions);
    let mut raster = None;
    // Swaps only look at a few cells each, so the mosaic as a whole does not
    // gain by every round of them.
    let mut best: Option<(f32, Vec<Place>)> = None;
    let mut rounds = 0;
    let mut settled = true;
    let mut complete = false;
    while !(settled && complete) {
        if !complete {
            let news = colors(settled);
            complete = news.complete;
            if !news.arrived.is_empty() {
                for (item, thumbnail) in &news.arrived {
                    cells[*item] = thumbnail.solver_cells();
                }
                rough.learn(news.arrived.iter().map(|(item, _)| (*item, &cells[*item])));
                let raster = raster.insert(Raster::new(
                    fit,
                    |min, max| rough.tone().apply(problem.target.average(min, max)),
                    background,
                ));
                reporter.baseline = Some(raster.loss(&Scene {
                    places: &unsorted,
                    half_extents: &problem.half_extents,
                    cells: &cells,
                    order: &fit.by_depth,
                }));
                if let Some((loss, places)) = &mut best {
                    *loss = raster.loss(&Scene {
                        places,
                        half_extents: &problem.half_extents,
                        cells: &cells,
                        order: &fit.by_depth,
                    });
                }
                settled = false;
                rounds = 0;
            }
        }
        let (false, Some(raster)) = (settled, &mut raster) else {
            continue;
        };
        let saved = rough.step(count * SWAPS_PER_ITEM);
        rounds += 1;
        settled = saved <= rough.cost() * SETTLED_GAIN || rounds >= MAX_ROUNDS;
        let places = slot_places(fit, &rough.items);
        let loss = raster.loss(&Scene {
            places: &places,
            half_extents: &problem.half_extents,
            cells: &cells,
            order: &fit.by_depth,
        });
        let (loss, places) = match &mut best {
            Some(best) if best.0 <= loss => best,
            best => best.insert((loss, places)),
        };
        reporter.send(Stage::Matching, *loss, places)?;
    }
    ControlFlow::Continue(best.zip(raster).map(|((_, places), raster)| Matched {
        places,
        cells,
        raster,
    }))
}

/// Follows the gradient until it stops paying off. Reports, and returns, the
/// best places measured so far rather than the latest.
fn fine_tune<F: FnMut(Progress) -> ControlFlow<()>>(
    problem: &Problem,
    fit: &Fit,
    matched: Matched,
    reporter: &mut Reporter<F>,
) -> ControlFlow<(), (f32, Vec<Place>)> {
    let Matched {
        places,
        cells,
        mut raster,
    } = matched;
    let mut best = f32::INFINITY;
    let mut best_places = places.clone();
    let mut last_gain = 0;
    let half_extents = problem.half_extents.clone();
    let mut refine = Refine::new(fit, problem.view.near, places, half_extents, cells);
    for step in 0..MAX_STEPS {
        let rate = RATE * 0.5f32.powf(step as f32 / RATE_HALVING);
        let measured = refine.places().to_vec();
        let loss = refine.step(&mut raster, rate);
        if loss < best {
            if loss < best * (1.0 - MIN_GAIN) {
                last_gain = step;
            }
            best = loss;
            best_places = measured;
        }
        if step - last_gain > PATIENCE {
            break;
        }
        reporter.send(Stage::Refining, best, &best_places)?;
    }
    ControlFlow::Continue((best, best_places))
}

fn slot_places(fit: &Fit, items: &[u32]) -> Vec<Place> {
    let mut places = vec![
        Place {
            center: Vec2::ZERO,
            depth: 1.0
        };
        items.len()
    ];
    for (slot, &item) in fit.slots.iter().zip(items) {
        places[item as usize] = Place {
            center: slot.center,
            depth: fit.depths[item as usize],
        };
    }
    places
}

struct Reporter<'a, F> {
    report: &'a mut F,
    positions: Vec<Vec3>,
    /// Loss of an unsorted mosaic.
    baseline: Option<f32>,
}

impl<F: FnMut(Progress) -> ControlFlow<()>> Reporter<'_, F> {
    fn send(&mut self, stage: Stage, loss: f32, places: &[Place]) -> ControlFlow<()> {
        for (position, place) in self.positions.iter_mut().zip(places) {
            *position = (place.center * place.depth).extend(place.depth);
        }
        (self.report)(Progress {
            stage,
            likeness: self
                .baseline
                .filter(|&baseline| baseline > 0.0)
                .map_or(0.0, |baseline| (1.0 - loss / baseline).clamp(0.0, 1.0)),
            positions: &self.positions,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        random::Random,
        testing::{scattered, stripes, thumbnail},
    };

    fn problem(count: usize, seed: u64) -> (Problem, Vec<Thumbnail>) {
        let mut noise = Random::seeded(seed);
        let (positions, half_extents) = scattered(count, &mut noise);
        let thumbnails = (0..count).map(|_| thumbnail(&mut noise)).collect();
        let problem = Problem {
            view: View {
                half_extent: Vec2::new(0.8, 0.45),
                near: 2.0,
            },
            framing: Framing::Whole,
            target: Arc::new(stripes(160, 90)),
            background: [6, 7, 8],
            positions,
            half_extents,
        };
        (problem, thumbnails)
    }

    struct Outcome {
        stages: Vec<Stage>,
        likeness: f32,
        positions: Vec<Vec3>,
    }

    fn solve_with(problem: &Problem, colors: impl FnMut(bool) -> Colors) -> Outcome {
        let mut outcome = Outcome {
            stages: Vec::new(),
            likeness: 0.0,
            positions: Vec::new(),
        };
        let finished = solve(problem, colors, |progress| {
            for position in progress.positions {
                let on_screen = position.truncate() / position.z;
                let edge = problem.view.half_extent * 1.0001;
                assert!(position.is_finite() && position.z >= problem.view.near);
                assert!(on_screen.abs().cmple(edge).all(), "{on_screen} off screen");
            }
            if outcome.stages.last() != Some(&progress.stage) {
                outcome.stages.push(progress.stage);
            }
            outcome.likeness = progress.likeness;
            outcome.positions = progress.positions.to_vec();
            ControlFlow::Continue(())
        });
        assert_eq!(finished, ControlFlow::Continue(()));
        outcome
    }

    fn all_at_once(thumbnails: &[Thumbnail]) -> impl FnMut(bool) -> Colors + '_ {
        let mut arrived: Vec<_> = thumbnails.iter().copied().enumerate().collect();
        move |_| Colors {
            arrived: std::mem::take(&mut arrived),
            complete: true,
        }
    }

    #[test]
    fn it_gets_close_to_the_picture_the_same_way_every_time() {
        let (problem, thumbnails) = problem(700, 1);
        let first = solve_with(&problem, all_at_once(&thumbnails));
        assert_eq!(
            first.stages,
            [
                Stage::Fitted,
                Stage::Matching,
                Stage::Refining,
                Stage::Settled
            ]
        );
        assert!(first.likeness > 0.7, "likeness {}", first.likeness);
        let second = solve_with(&problem, all_at_once(&thumbnails));
        assert_eq!(first.positions, second.positions);
    }

    #[test]
    fn a_morph_of_the_result_is_judged_like_the_first() {
        let (mut problem, thumbnails) = problem(700, 5);
        let first = solve_with(&problem, all_at_once(&thumbnails));
        problem.positions = first.positions;
        let again = solve_with(&problem, all_at_once(&thumbnails));
        assert!(
            (again.likeness - first.likeness).abs() < 0.03,
            "{} against {}",
            again.likeness,
            first.likeness
        );
    }

    #[test]
    fn colors_that_trickle_in_end_up_as_good() {
        let (problem, thumbnails) = problem(400, 2);
        let whole = solve_with(&problem, all_at_once(&thumbnails));
        let mut next = 0;
        let trickled = solve_with(&problem, |idle| {
            let batch = if idle { 60 } else { 0 };
            let arrived: Vec<_> = (next..(next + batch).min(thumbnails.len()))
                .map(|item| (item, thumbnails[item]))
                .collect();
            next += arrived.len();
            Colors {
                arrived,
                complete: next == thumbnails.len(),
            }
        });
        assert!(
            trickled.likeness > whole.likeness - 0.05,
            "{} against {}",
            trickled.likeness,
            whole.likeness
        );
    }

    /// What the solver makes of an arrangement once it knows every color.
    fn loss_of(problem: &Problem, thumbnails: &[Thumbnail], positions: &[Vec3]) -> f32 {
        let fit = fit(
            problem.view,
            problem.framing,
            problem.target.aspect(),
            &problem.positions,
            &problem.half_extents,
        );
        let cells: Vec<Cells> = thumbnails.iter().map(Thumbnail::solver_cells).collect();
        let mut rough = Rough::new(&fit, &problem.target, &problem.positions);
        rough.learn(cells.iter().enumerate());
        let places: Vec<Place> = positions
            .iter()
            .map(|position| Place {
                center: position.truncate() / position.z,
                depth: position.z,
            })
            .collect();
        let mut order: Vec<u32> = (0..places.len() as u32).collect();
        order.sort_by(|&a, &b| {
            let depth = |item: u32| places[item as usize].depth;
            depth(a).total_cmp(&depth(b))
        });
        Raster::new(
            &fit,
            |min, max| rough.tone().apply(problem.target.average(min, max)),
            srgb_to_lab(problem.background),
        )
        .loss(&Scene {
            places: &places,
            half_extents: &problem.half_extents,
            cells: &cells,
            order: &order,
        })
    }

    #[test]
    fn likeness_is_that_of_the_arrangement_it_comes_with() {
        let (problem, thumbnails) = problem(60, 1);
        let mut scales = Vec::new();
        let mut reports = 0;
        let _ = solve(&problem, all_at_once(&thumbnails), |progress| {
            reports += 1;
            if progress.stage != Stage::Fitted && reports % 7 == 0 {
                let loss = loss_of(&problem, &thumbnails, progress.positions);
                scales.push(loss / (1.0 - progress.likeness));
            }
            ControlFlow::Continue(())
        });
        assert!(scales.len() > 10);
        for scale in &scales {
            assert!((scale / scales[0] - 1.0).abs() < 1e-3, "{scales:?}");
        }
    }

    #[test]
    fn the_last_colors_do_not_undo_what_was_found_without_them() {
        for seed in 0..200 {
            let (problem, thumbnails) = problem(3, seed);
            let latest = std::cell::RefCell::new(Vec::new());
            let mut found = Vec::new();
            let mut known = 0;
            let _ = solve(
                &problem,
                |idle| {
                    let arrived = if idle && known < 3 {
                        found = latest.borrow().clone();
                        known += 1;
                        vec![(known - 1, thumbnails[known - 1])]
                    } else {
                        Vec::new()
                    };
                    Colors {
                        arrived,
                        complete: known == 3,
                    }
                },
                |progress| {
                    latest.replace(progress.positions.to_vec());
                    ControlFlow::Continue(())
                },
            );
            let before = loss_of(&problem, &thumbnails, &found);
            let after = loss_of(&problem, &thumbnails, &latest.borrow());
            assert!(after <= before * 1.0001, "seed {seed}: {before} to {after}");
        }
    }

    #[test]
    fn fine_tuning_improves_and_leaves_few_items_crossed() {
        let (problem, thumbnails) = problem(500, 4);
        let mut matched = 0.0;
        let mut colors = all_at_once(&thumbnails);
        let mut last = (0.0, Vec::new());
        let _ = solve(&problem, &mut colors, |progress| {
            if progress.stage == Stage::Matching {
                matched = progress.likeness;
            }
            last = (progress.likeness, progress.positions.to_vec());
            ControlFlow::Continue(())
        });
        assert!(last.0 > matched + 0.01, "{matched} to {}", last.0);

        // Of the pairs that overlap on screen, the share that changed which
        // one is in front.
        let (mut overlapping, mut crossed) = (0, 0);
        for (a, &at_a) in last.1.iter().enumerate() {
            for (b, &at_b) in last.1.iter().enumerate().skip(a + 1) {
                let reach = problem.half_extents[a] / at_a.z + problem.half_extents[b] / at_b.z;
                let apart = at_a.truncate() / at_a.z - at_b.truncate() / at_b.z;
                if apart.abs().cmplt(reach).all() {
                    overlapping += 1;
                    let was_nearer = problem.positions[a].z < problem.positions[b].z;
                    crossed += usize::from(was_nearer != (at_a.z < at_b.z));
                }
            }
        }
        assert!(overlapping > 1000);
        assert!(crossed * 20 < overlapping, "{crossed} of {overlapping}");
    }

    #[test]
    fn it_only_gets_better_and_gives_up_when_it_does_not() {
        for (count, seed) in [(60, 7), (48, 1), (48, 2), (48, 3), (200, 4)] {
            let (problem, thumbnails) = problem(count, seed);
            let mut likeness = Vec::new();
            let mut refined = 0;
            let _ = solve(&problem, all_at_once(&thumbnails), |progress| {
                refined += usize::from(progress.stage == Stage::Refining);
                likeness.push(progress.likeness);
                ControlFlow::Continue(())
            });
            assert!(likeness.windows(2).all(|pair| pair[0] <= pair[1]));
            assert!(refined > PATIENCE);
            assert!(refined < MAX_STEPS / 2, "{refined} steps");
        }
    }

    /// However long and thin the items, drawing them takes memory for as many
    /// pixels as square ones do.
    #[test]
    fn items_of_extreme_shapes_fit_in_memory() {
        let (mut problem, _) = problem(2000, 8);
        for half_extents in [Vec2::new(0.001, 2.0), Vec2::new(2.0, 0.001)] {
            problem.half_extents.fill(half_extents);
            let fit = fit(
                problem.view,
                problem.framing,
                problem.target.aspect(),
                &problem.positions,
                &problem.half_extents,
            );
            let pixels = Raster::new(&fit, |_, _| [0.0; 3], [0.0; 3]).pixels();
            assert!(pixels < 2000 * 100, "{pixels} pixels");
        }
    }

    /// `cargo test --release -p spatial_morph -- --ignored --nocapture`
    #[test]
    #[ignore = "a benchmark"]
    fn time_to_solve() {
        for count in [2_000, 8_000, 50_000] {
            let (problem, thumbnails) = problem(count, 9);
            let started = std::time::Instant::now();
            let mut matched = started.elapsed();
            let _ = solve(&problem, all_at_once(&thumbnails), |progress| {
                if progress.stage == Stage::Matching {
                    matched = started.elapsed();
                }
                ControlFlow::Continue(())
            });
            let total = started.elapsed();
            println!("{count} items: matched in {matched:.2?}, settled in {total:.2?}");
        }
    }

    #[test]
    fn it_ends_with_next_to_nothing_to_work_with() {
        for count in 0..4 {
            let (problem, thumbnails) = problem(count, 3);
            let outcome = solve_with(&problem, all_at_once(&thumbnails));
            assert_eq!(outcome.stages.last(), Some(&Stage::Settled));
            assert_eq!(outcome.positions.len(), count);
        }
        // Not one thumbnail could be read.
        let (problem, _) = problem(50, 3);
        let outcome = solve_with(&problem, |_| Colors {
            arrived: Vec::new(),
            complete: true,
        });
        assert_eq!(outcome.stages, [Stage::Fitted, Stage::Settled]);
        assert_eq!(outcome.positions.len(), 50);
    }

    #[test]
    fn items_too_few_to_cover_the_screen_stay_far_enough_to_be_drawn() {
        for seed in 0..4 {
            let (mut problem, thumbnails) = problem(12, seed);
            problem.view.near = 10.0;
            solve_with(&problem, all_at_once(&thumbnails));
        }
    }

    #[test]
    fn it_stops_when_told_to() {
        let (problem, thumbnails) = problem(100, 6);
        for allowed in 1..6 {
            let mut reports = 0;
            let outcome = solve(&problem, all_at_once(&thumbnails), |_| {
                reports += 1;
                if reports == allowed {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            });
            assert_eq!(outcome, ControlFlow::Break(()));
            assert_eq!(reports, allowed);
        }
    }
}
