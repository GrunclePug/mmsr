//! Project scoring-space tangents without changing the recipe that aimed them.
use super::*;

const EPS: f64 = 1e-8;

struct Nonlinear {
    inverse: DMatrix<f64>,
    solve: DMatrix<f64>,
}

/// Factors are shared by every direction and every weight edit in a frame.
pub(super) struct Projector {
    slots: Vec<usize>,
    linear: DMatrix<f64>,
    nonlinear: Option<Nonlinear>,
}

impl ContinuousFrame {
    pub(super) fn jacobian(&self, seed: &V) -> DMatrix<f64> {
        let mut j = DMatrix::zeros(self.rows.iter().flatten().count(), seed.len());
        for (i, row) in self.rows.iter().flatten().enumerate() {
            let n = V::from_column_slice(&row.normal) * row.factor;
            j.row_mut(i)
                .copy_from(&(&n - seed * seed.dot(&n)).transpose());
        }
        j
    }
}

impl Projector {
    pub(super) fn new(frame: &ContinuousFrame, seed: &V, local: &[V]) -> Self {
        let slots = frame.active();
        let linear = frame.jacobian(seed);
        let k = linear.nrows();
        let nonlinear = (slots.len() > k)
            .then(|| frame.inverse(seed, local).ok())
            .flatten()
            .and_then(|(inverse, _)| {
                let n = slots.len() - k;
                let svd = inverse.columns(k, n).into_owned().svd(true, true);
                let tau = 1e-12_f64.max(EPS * svd.singular_values.max());
                if svd.singular_values.iter().filter(|&&v| v > tau).count() != n {
                    return None;
                }
                Some(Nonlinear {
                    inverse,
                    solve: svd.pseudo_inverse(tau).ok()?,
                })
            });
        Self {
            slots,
            linear,
            nonlinear,
        }
    }

    fn project(&self, tangent: &V) -> DisplayCoord {
        let mut xyz = [0.; 3];
        let linear = &self.linear * tangent;
        let k = linear.len();
        for (&slot, &x) in self.slots.iter().zip(linear.iter()) {
            xyz[slot] = x;
        }
        if self.slots.len() == k {
            return if linear.norm() > EPS {
                DisplayCoord::Available(xyz)
            } else {
                DisplayCoord::Unavailable
            };
        }
        let Some(Nonlinear { inverse, solve }) = &self.nonlinear else {
            return DisplayCoord::Unavailable;
        };
        // The exact derivatives are constraints. Only fit the remaining columns.
        let remaining = tangent - inverse.columns(0, k) * linear;
        let free = solve * &remaining;
        let residual = remaining - inverse.columns(k, free.len()) * &free;
        if residual.norm() > 0.25 * tangent.norm() {
            return DisplayCoord::Unavailable;
        }
        for (&slot, &x) in self.slots[k..].iter().zip(free.iter()) {
            xyz[slot] = x;
        }
        DisplayCoord::Available(xyz)
    }
}

impl TargetSession {
    pub(super) fn refresh_display(&mut self) {
        let frame_revision = self.snapshot.frames.len() as u64;
        let mut aimed = false;
        let mut moving = false;
        // set() retains just the current aim for each unique direction id.
        let by_id: BTreeMap<_, _> = self
            .tangents
            .iter()
            .map(|(&(id, _, _), (t, _))| (id, t))
            .collect();
        let directions = self
            .state
            .recipe
            .directions
            .iter()
            .map(|d| {
                let t = by_id[&d.id];
                let length = dot_f64(&d.direction_xyz, &d.direction_xyz).sqrt();
                aimed |= d.weight > 0. && length > 0.;
                moving |= d.weight > 0. && t.norm() > 0.;
                let coord = if length == 0. {
                    DisplayCoord::Zero
                } else if t.norm() < EPS {
                    DisplayCoord::Degenerate
                } else if d.frame_revision == frame_revision {
                    DisplayCoord::Available(d.direction_xyz.map(|x| x / length))
                } else {
                    self.projector.project(t)
                };
                (d.id, coord)
            })
            .collect();
        let resultant = if aimed && !moving {
            DisplayCoord::Degenerate
        } else if self.resultant.norm() < EPS {
            DisplayCoord::Zero
        } else {
            self.projector.project(&self.resultant)
        };
        self.state.display = Some(TargetDisplay {
            frame_revision,
            target_revision: self.state.target_revision,
            resultant,
            directions,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::target::tests::fixture;

    #[test]
    fn linear_projection_matches_spherical_finite_difference_and_rejects_orthogonal_aim() {
        let s = fixture(8);
        let mut frame = (*s.snapshot.frames[0]).clone();
        frame.nonlinear = [false; 3];
        let row = frame.rows[0].as_mut().unwrap();
        row.normal[0] = 2.5;
        row.factor = -3.2;
        row.offset = 0.7;
        let p = Projector::new(&frame, &s.seed, &s.local);
        let mut tangent = V::zeros(8);
        tangent[1] = 0.6;
        tangent[2] = 0.8;
        let DisplayCoord::Available(x) = p.project(&tangent) else {
            panic!()
        };
        for (i, row) in frame.rows.iter().flatten().enumerate() {
            let value = |h: f64| {
                let e = &s.seed * h.cos() + &tangent * h.sin();
                (V::from_column_slice(&row.normal).dot(&e) - row.offset) * row.factor
            };
            let h = 1e-5;
            assert!((x[i] - (value(h) - value(-h)) / (2. * h)).abs() < 1e-8);
        }
        let mut other = V::zeros(8);
        other[7] = 1.;
        assert_eq!(p.project(&other), DisplayCoord::Unavailable);
    }

    #[test]
    fn constrained_projection_fixes_linear_slots_before_fitting_the_remainder() {
        let s = fixture(8);
        // Give the first inverse column a component outside the nonlinear span.
        let local: Vec<_> = s
            .local
            .iter()
            .map(|e| {
                let mut e = e.clone();
                e[4] = e[1];
                e.normalize()
            })
            .collect();
        let frame = &s.snapshot.frames[0];
        let p = Projector::new(frame, &s.seed, &local);
        let b = &p.nonlinear.as_ref().unwrap().inverse;
        let mut t = b * V::from_vec(vec![0.6, 0.4, 0.7]);
        t[4] += 0.1;
        t.normalize_mut();
        let unconstrained = b.clone().svd(true, true).pseudo_inverse(1e-10).unwrap() * &t;
        let expected = frame.jacobian(&s.seed) * &t;
        assert!((unconstrained[0] - expected[0]).abs() > 0.01);
        let DisplayCoord::Available(x) = p.project(&t) else {
            panic!()
        };
        assert_eq!(&x[..2], expected.as_slice());
        t[7] = 1.;
        assert_eq!(p.project(&t), DisplayCoord::Unavailable);

        let mut singular = (**frame).clone();
        for n in &mut singular.neighbors {
            n.position[2] = 0.;
        }
        let p = Projector::new(&singular, &s.seed, &local);
        assert_eq!(p.project(&t), DisplayCoord::Unavailable);
    }
}
