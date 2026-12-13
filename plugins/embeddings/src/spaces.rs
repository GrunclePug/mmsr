//! Stored embedding spaces and weighted mixes of them.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;

#[cfg(unix)]
use serde::Deserialize;

use crate::store::{Space, Vector};

const MIX_PREFIX: &str = "mix:";
const CACHED_MIXES: usize = 3;

/// An embedding space the daemon has stored vectors for.
#[cfg_attr(unix, derive(Deserialize))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StoredSpace {
    #[cfg_attr(unix, serde(rename = "space_id"))]
    pub id: String,
    pub dim: usize,
    pub count: usize,
    pub supports_text: bool,
}

#[derive(Clone, Debug, PartialEq)]
struct Part {
    id: String,
    dim: usize,
    offset: usize,
    /// The normalized weight, rounded to the precision of the mix ID.
    share: f64,
    /// The share of a unit vector's squared length that this part receives.
    energy: f64,
}

/// One stored space, or several concatenated so that the cosine of two mixed
/// vectors is the weighted mean of the cosines of their parts.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SpaceMix {
    space: Space,
    parts: Vec<Part>,
}

impl SpaceMix {
    /// Uses `space` on its own.
    pub fn single(space: &Space) -> Self {
        Self {
            space: space.clone(),
            parts: vec![Part {
                id: space.id.clone(),
                dim: space.dim,
                offset: 0,
                share: 1.0,
                energy: 1.0,
            }],
        }
    }

    /// Mixes the spaces that have a positive weight. Returns `None` without one.
    ///
    /// The shares are rounded as in the ID, so two mixes with the same ID hold
    /// the same vectors. Parts are ordered by ID, which is how the daemon
    /// concatenates them.
    pub fn weighted<'a>(weights: impl IntoIterator<Item = (&'a StoredSpace, f64)>) -> Option<Self> {
        let weights: BTreeMap<_, _> = weights
            .into_iter()
            .filter(|(space, weight)| space.dim > 0 && weight.is_finite() && *weight > 0.0)
            .map(|(space, weight)| (space.id.as_str(), (space.dim, weight)))
            .collect();
        let total: f64 = weights.values().map(|(_, weight)| weight).sum();
        let shares: Vec<_> = weights
            .into_iter()
            .map(|(id, (dim, weight))| (id, dim, (weight / total * 1e4).round() / 1e4))
            .filter(|(_, _, share)| *share > 0.0)
            .collect();
        if let [(id, dim, _)] = shares[..] {
            return Some(Self::single(&Space { id: id.into(), dim }));
        }
        let rounded: f64 = shares.iter().map(|(_, _, share)| share).sum();
        let mut offset = 0_usize;
        let mut parts = Vec::with_capacity(shares.len());
        for (id, dim, share) in shares {
            parts.push(Part {
                id: id.into(),
                dim,
                offset,
                share,
                energy: share / rounded,
            });
            offset = offset.checked_add(dim)?;
        }
        (!parts.is_empty()).then(|| Self {
            space: Space {
                id: format!(
                    "{MIX_PREFIX}{}",
                    parts
                        .iter()
                        .map(|part| format!("{:.4}*{}", part.share, part.id))
                        .collect::<Vec<_>>()
                        .join("+")
                ),
                dim: offset,
            },
            parts,
        })
    }

    pub fn space(&self) -> &Space {
        &self.space
    }

    pub fn contains(&self, id: &str) -> bool {
        self.parts.iter().any(|part| part.id == id)
    }

    pub fn part_ids(&self) -> impl Iterator<Item = &str> {
        self.parts.iter().map(|part| part.id.as_str())
    }

    /// The `space_weights` of a daemon request.
    pub fn weights(&self) -> BTreeMap<&str, f64> {
        self.parts
            .iter()
            .map(|part| (part.id.as_str(), part.share))
            .collect()
    }

    pub fn describe(&self) -> String {
        self.parts
            .iter()
            .map(|part| format!("{:.0}% {}", part.share * 100.0, part.id))
            .collect::<Vec<_>>()
            .join(" + ")
    }

    fn part_of(&self, vector: &Vector) -> Option<&Part> {
        self.parts
            .iter()
            .find(|part| part.id == vector.space.id && part.dim == vector.space.dim)
    }

    /// Lifts a vector of one part into the mix so that its dot product with a
    /// mixed vector is the cosine within that part. Returns `None` when the
    /// mix does not include its space.
    pub fn lift(&self, vector: &Vector) -> Option<Vector> {
        let part = self.part_of(vector)?;
        let gain = part.energy.sqrt().recip() as f32;
        let mut values = vec![0.0; self.space.dim];
        for (slot, value) in values[part.offset..].iter_mut().zip(&vector.values) {
            *slot = gain * value;
        }
        Some(Vector {
            space: self.space.clone(),
            values,
            #[cfg(unix)]
            sha256: None,
        })
    }

    /// Turns a lifted vector into an item of the mix without other parts.
    pub fn place_lifted(&self, lifted: &Vector) -> Option<Vector> {
        (lifted.space == self.space).then(|| {
            let mut values = lifted.values.clone();
            for part in &self.parts {
                for value in &mut values[part.offset..part.offset + part.dim] {
                    *value *= part.energy as f32;
                }
            }
            Vector {
                space: self.space.clone(),
                values,
                #[cfg(unix)]
                sha256: None,
            }
        })
    }

    /// Concatenates one vector per part. A zero part has no direction to mix.
    fn blend(&self, parts: &[Arc<Vector>]) -> Option<Vector> {
        let mut values = Vec::with_capacity(self.space.dim);
        for (part, vector) in self.parts.iter().zip(parts) {
            if vector.is_zero() {
                return None;
            }
            let gain = part.energy.sqrt() as f32;
            values.extend(vector.values.iter().map(|value| gain * value));
        }
        Vector::normalized(self.space.clone(), values, None).ok()
    }
}

/// Drops what was cached for all but the last few mixes. Every mix holds a copy
/// of its vectors, and moving a weight makes another one. `key` returns the
/// catalog and space of an entry, and the newest entries come last.
pub(crate) fn retain_recent_mixes<T>(entries: &mut VecDeque<T>, key: impl Fn(&T) -> (&str, &str)) {
    let mut recent = HashSet::new();
    let mut kept: VecDeque<bool> = VecDeque::with_capacity(entries.len());
    for entry in entries.iter().rev() {
        let (catalog, space) = key(entry);
        let is_kept = !space.starts_with(MIX_PREFIX)
            || recent.contains(&(catalog, space))
            || (recent.len() < CACHED_MIXES && recent.insert((catalog, space)));
        kept.push_front(is_kept);
    }
    entries.retain(|_| kept.pop_front().unwrap_or_default());
}

/// Mixed vectors by path, kept while their parts and the mix stay the same.
#[derive(Default)]
pub(crate) struct BlendCache {
    space: Option<Space>,
    blends: HashMap<String, (Vec<Arc<Vector>>, Arc<Vector>)>,
}

impl BlendCache {
    /// Mixes the vectors that `find` returns for each part of `path`, or names
    /// the first space without a usable vector.
    pub fn blend(
        &mut self,
        mix: &SpaceMix,
        path: &str,
        find: impl Fn(&str) -> Option<Arc<Vector>>,
    ) -> Result<Arc<Vector>, String> {
        let mut parts = Vec::with_capacity(mix.parts.len());
        for part in &mix.parts {
            let vector = find(&part.id).filter(|vector| mix.part_of(vector) == Some(part));
            parts.push(vector.ok_or_else(|| format!("No embedding in {}", part.id))?);
        }
        if let ([_], Some(vector)) = (&mix.parts[..], parts.first()) {
            return Ok(Arc::clone(vector));
        }
        if self.space.as_ref() != Some(mix.space()) {
            self.blends.clear();
            self.space = Some(mix.space().clone());
        }
        if let Some((cached, vector)) = self.blends.get(path) {
            if cached.iter().zip(&parts).all(|(a, b)| Arc::ptr_eq(a, b)) {
                return Ok(Arc::clone(vector));
            }
        }
        let vector = mix
            .blend(&parts)
            .map(Arc::new)
            .ok_or("An embedding in this mix has no direction")?;
        self.blends
            .insert(path.to_owned(), (parts, Arc::clone(&vector)));
        Ok(vector)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored(id: &str, dim: usize) -> StoredSpace {
        StoredSpace {
            id: id.into(),
            dim,
            count: 1,
            supports_text: true,
        }
    }

    fn vector(space: &StoredSpace, values: &[f32]) -> Arc<Vector> {
        let space = Space {
            id: space.id.clone(),
            dim: space.dim,
        };
        Arc::new(Vector::normalized(space, values.to_vec(), None).unwrap())
    }

    #[test]
    fn a_mixed_cosine_is_the_weighted_mean_of_its_parts() {
        let (caption, pixels) = (stored("caption", 2), stored("pixels", 3));
        // Weights are relative, and the parts follow the order of their IDs.
        let mix = SpaceMix::weighted([(&pixels, 3.0), (&caption, 1.0)]).unwrap();
        assert_eq!(mix.space().id, "mix:0.2500*caption+0.7500*pixels");
        assert_eq!(mix.space().dim, 5);
        assert_eq!(
            mix.weights(),
            BTreeMap::from([("caption", 0.25), ("pixels", 0.75)])
        );
        assert_eq!(mix.describe(), "25% caption + 75% pixels");

        let first = [
            vector(&caption, &[1.0, 2.0]),
            vector(&pixels, &[0.5, -1.0, 2.0]),
        ];
        let second = [
            vector(&caption, &[-1.0, 1.0]),
            vector(&pixels, &[2.0, 1.0, 1.0]),
        ];
        let mut cache = BlendCache::default();
        let mut blend = |path: &str, parts: &[Arc<Vector>; 2]| {
            cache
                .blend(&mix, path, |id| {
                    parts.iter().find(|part| part.space.id == id).cloned()
                })
                .unwrap()
        };
        let mixed = blend("first", &first);
        let expected = 0.25 * first[0].cosine(&second[0]).unwrap()
            + 0.75 * first[1].cosine(&second[1]).unwrap();
        let cosine = mixed.cosine(&blend("second", &second)).unwrap();
        assert!((cosine - expected).abs() < 1e-6, "{cosine} != {expected}");
        assert!(Arc::ptr_eq(&mixed, &blend("first", &first)));

        // A lifted text vector reads the cosine within its own part, also
        // against another text placed in the mix.
        let text = vector(&caption, &[3.0, 1.0]);
        let lifted = mix.lift(&text).unwrap();
        for (other, part) in [
            (mixed.as_ref(), &first[0]),
            (
                &mix.place_lifted(&mix.lift(&second[0]).unwrap()).unwrap(),
                &second[0],
            ),
        ] {
            let cosine = other.cosine(&lifted).unwrap();
            assert!((cosine - part.cosine(&text).unwrap()).abs() < 1e-6);
        }
        assert!(mix
            .lift(&vector(&stored("other", 2), &[1.0, 0.0]))
            .is_none());
    }

    #[test]
    fn a_mix_can_hold_any_number_of_spaces() {
        let spaces = ["a", "b", "c"].map(|id| stored(id, 2));
        let mix = SpaceMix::weighted(spaces.iter().zip([1.0, 2.0, 1.0])).unwrap();
        assert_eq!(mix.space().dim, 6);
        let weights = BTreeMap::from([("a", 0.25), ("b", 0.5), ("c", 0.25)]);
        assert_eq!(mix.weights(), weights);
    }

    #[test]
    fn only_recent_mixes_stay_cached() {
        let mut entries: VecDeque<_> = [
            ("a", "mix:1"),
            ("a", "pixels"),
            ("a", "mix:2"),
            ("b", "mix:2"),
            ("a", "mix:3"),
            ("a", "mix:2"),
        ]
        .into();
        retain_recent_mixes(&mut entries, |entry| *entry);
        assert_eq!(entries.len(), 5);
        assert!(!entries.contains(&("a", "mix:1")));
    }

    #[test]
    fn a_mix_of_one_space_is_that_space() {
        let (caption, pixels) = (stored("caption", 2), stored("pixels", 3));
        let mix = SpaceMix::weighted([(&caption, 0.4), (&pixels, 0.0)]).unwrap();
        assert_eq!(mix, SpaceMix::single(mix.space()));
        assert_eq!(mix.space().id, "caption");
        assert_eq!(mix.weights(), BTreeMap::from([("caption", 1.0)]));
        let endless = stored("endless", usize::MAX);
        assert!(SpaceMix::weighted([(&caption, 1.0), (&endless, 1.0)]).is_none());
        let stored = vector(&caption, &[1.0, 0.0]);
        let blended = BlendCache::default()
            .blend(&mix, "path", |_| Some(Arc::clone(&stored)))
            .unwrap();
        assert!(Arc::ptr_eq(&blended, &stored));
        assert!(SpaceMix::weighted([(&caption, 0.0), (&pixels, f64::NAN)]).is_none());
        assert!(SpaceMix::weighted([]).is_none());
    }

    #[test]
    fn items_without_every_part_name_the_missing_space() {
        let (caption, pixels) = (stored("caption", 2), stored("pixels", 2));
        let mix = SpaceMix::weighted([(&caption, 1.0), (&pixels, 1.0)]).unwrap();
        let present = vector(&caption, &[1.0, 0.0]);
        let mut cache = BlendCache::default();
        let missing = cache.blend(&mix, "a", |id| {
            (id == "caption").then(|| Arc::clone(&present))
        });
        assert_eq!(missing.unwrap_err(), "No embedding in pixels");
        let flat = vector(&pixels, &[0.0, 0.0]);
        let zero = cache.blend(&mix, "a", |id| {
            Some(Arc::clone(if id == "caption" { &present } else { &flat }))
        });
        assert!(zero.is_err());
    }
}
