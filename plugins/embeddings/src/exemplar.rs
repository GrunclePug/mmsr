//! Axes defined by example items instead of text.

use std::collections::{BTreeSet, HashMap};
use std::ffi::OsStr;
use std::path::Path;
use std::sync::Arc;

use crate::store::Vector;

/// The exact linear axis `direction · v - mean`, scaled so that `extent`
/// reaches the edge of the cube.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ExemplarAxis {
    pub direction: Vec<f64>,
    pub mean: f64,
    pub extent: f64,
}

impl ExemplarAxis {
    pub fn raw(&self, vector: &Vector) -> f64 {
        self.direction
            .iter()
            .zip(&vector.values)
            .map(|(direction, &value)| direction * f64::from(value))
            .sum()
    }
}

/// The direction from the mean of `negative` to the mean of `positive`, or
/// `None` when the two coincide.
pub(crate) fn centroid_direction(
    negative: &[Arc<Vector>],
    positive: &[Arc<Vector>],
) -> Option<Vec<f64>> {
    let dim = positive.first()?.values.len();
    let mut direction = vec![0.0; dim];
    for (vectors, sign) in [(positive, 1.0), (negative, -1.0)] {
        let gain = sign / vectors.len() as f64;
        for vector in vectors {
            for (sum, &value) in direction.iter_mut().zip(&vector.values) {
                *sum += gain * f64::from(value);
            }
        }
    }
    let norm = direction
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    // Identical sets differ by rounding error alone.
    (norm > 1e-6).then(|| direction.into_iter().map(|value| value / norm).collect())
}

/// Projects `raw_direction` onto the orthogonal complement of `span(excluded)`
/// using two-pass modified Gram-Schmidt in `f64`, returning a unit vector.
///
/// Any excluded item therefore scores `0.0` along the resulting axis without
/// dragging items that share both the target concept and an excluded concept
/// into negative scores. Returns `None` if `raw_direction` is degenerate or the
/// excluded subspace cancels it out.
pub(crate) fn orthogonalize_direction(
    raw_direction: &[f64],
    excluded: &[&[f32]],
) -> Option<Vec<f64>> {
    let dim = raw_direction.len();
    if dim == 0 {
        return None;
    }
    let norm = raw_direction
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return None;
    }
    let mut dir: Vec<f64> = raw_direction.iter().map(|value| value / norm).collect();

    // Build an orthonormal basis for the span of the excluded vectors.
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(excluded.len());
    for candidate in excluded {
        if candidate.len() != dim {
            continue;
        }
        let mut vec: Vec<f64> = candidate.iter().map(|&value| f64::from(value)).collect();
        let cand_norm = vec.iter().map(|value| value * value).sum::<f64>().sqrt();
        if !cand_norm.is_finite() || cand_norm <= 1e-12 {
            continue;
        }
        for value in &mut vec {
            *value /= cand_norm;
        }
        for _ in 0..2 {
            for unit in &basis {
                let proj: f64 = vec.iter().zip(unit).map(|(a, b)| a * b).sum();
                for (dst, u) in vec.iter_mut().zip(unit) {
                    *dst -= proj * u;
                }
            }
        }
        let rem_norm = vec.iter().map(|value| value * value).sum::<f64>().sqrt();
        if rem_norm.is_finite() && rem_norm > 1e-6 {
            for value in &mut vec {
                *value /= rem_norm;
            }
            basis.push(vec);
        }
    }

    // Two-pass orthogonal projection removes numerical drift for correlated exclusions.
    for _ in 0..2 {
        for unit in &basis {
            let proj: f64 = dir.iter().zip(unit).map(|(a, b)| a * b).sum();
            for (dst, u) in dir.iter_mut().zip(unit) {
                *dst -= proj * u;
            }
        }
    }
    let out_norm = dir.iter().map(|value| value * value).sum::<f64>().sqrt();
    if !out_norm.is_finite() || out_norm <= 1e-4 {
        return None;
    }
    for value in &mut dir {
        *value /= out_norm;
    }
    Some(dir)
}

/// The items that an example can refer to.
#[derive(Default)]
pub(crate) struct ExampleIndex<'a> {
    by_id: BTreeSet<u64>,
    by_path: HashMap<&'a str, u64>,
    by_name: HashMap<&'a OsStr, Vec<(u64, &'a Path)>>,
    /// The most commas in any path.
    commas: usize,
}

impl<'a> ExampleIndex<'a> {
    pub fn new(items: impl IntoIterator<Item = (u64, &'a str)>) -> Self {
        let mut index = Self::default();
        for (id, path) in items {
            index.insert(id, Some(path));
        }
        index
    }

    pub fn from_optional(items: impl IntoIterator<Item = (u64, Option<&'a str>)>) -> Self {
        let mut index = Self::default();
        for (id, path) in items {
            index.insert(id, path);
        }
        index
    }

    fn insert(&mut self, id: u64, path: Option<&'a str>) {
        self.by_id.insert(id);
        let Some(path) = path else {
            return;
        };
        self.by_path.entry(path).or_insert(id);
        self.commas = self.commas.max(path.matches(',').count());
        let path = Path::new(path);
        if let Some(name) = path.file_name() {
            self.by_name.entry(name).or_default().push((id, path));
        }
    }

    /// Returns a readable, unambiguous token for `id` suitable for a comma-separated
    /// control field (unique file name when unambiguous, else full path, else numeric ID).
    pub fn preferred_token(&self, id: u64, path: Option<&str>) -> String {
        let resolves_uniquely = |candidate: &str| {
            !candidate.contains('\n')
                && !candidate.contains('\r')
                && self.resolve(candidate, |_| true).ok().as_ref() == Some(&BTreeSet::from([id]))
        };
        if let Some(raw) = path.map(str::trim).filter(|raw| !raw.is_empty()) {
            if let Some(name_str) = Path::new(raw).file_name().and_then(|name| name.to_str()) {
                // Pure-digit file names resolve as item IDs first in `find`, so only
                // emit one if it matches `id` itself (never another current or future ID).
                let numeric_collision = name_str.parse::<u64>().is_ok_and(|parsed| parsed != id);
                if !numeric_collision && resolves_uniquely(name_str) {
                    return name_str.to_owned();
                }
            }
            if resolves_uniquely(raw) {
                return raw.to_owned();
            }
        }
        id.to_string()
    }

    fn find(&self, entry: &str, preferred: &impl Fn(u64) -> bool) -> Result<Option<u64>, String> {
        let entry = entry.trim();
        if let Some(id) = self.by_path.get(entry) {
            return Ok(Some(*id));
        }
        if let Some(id) = entry.parse().ok().filter(|id| self.by_id.contains(id)) {
            return Ok(Some(id));
        }
        let mut matches: Vec<_> = Path::new(entry)
            .file_name()
            .and_then(|name| self.by_name.get(name))
            .into_iter()
            .flatten()
            .filter(|(_, path)| path.ends_with(entry))
            .map(|(id, _)| *id)
            .collect();
        if matches.iter().any(|&id| preferred(id)) {
            matches.retain(|&id| preferred(id));
        }
        match matches[..] {
            [] => Ok(None),
            [id] => Ok(Some(id)),
            _ => Err(format!("“{entry}” matches {} items", matches.len())),
        }
    }

    /// Finds the items listed in `text`, separated by new lines or commas.
    /// Each entry is a path, the end of a path such as a file name, or an item
    /// ID. `preferred` items win over others with the same name.
    pub fn resolve(
        &self,
        text: &str,
        preferred: impl Fn(u64) -> bool,
    ) -> Result<BTreeSet<u64>, String> {
        let mut ids = BTreeSet::new();
        for line in text.lines() {
            // File names can contain commas, so the longest run that names an item
            // wins over its pieces.
            let mut rest = line;
            while !rest.trim().is_empty() {
                let ends: Vec<_> = rest
                    .match_indices(',')
                    .map(|(index, _)| index)
                    .chain([rest.len()])
                    .take(self.commas + 1)
                    .collect();
                let mut shortest = rest;
                let mut found = None;
                for end in ends.into_iter().rev() {
                    shortest = &rest[..end];
                    if let Some(id) = self.find(shortest, &preferred)? {
                        found = Some((id, end));
                        break;
                    }
                }
                let end = match found {
                    Some((id, end)) => {
                        ids.insert(id);
                        end
                    }
                    None if shortest.trim().is_empty() => shortest.len(),
                    None => return Err(format!("No item matches “{}”", shortest.trim())),
                };
                rest = rest[end..].strip_prefix(',').unwrap_or(&rest[end..]);
            }
        }
        Ok(ids)
    }

    /// Splits `text` into raw entries and their best-effort resolved item IDs
    /// without failing on unknown or ambiguous tokens.
    pub fn parse_entries(
        &self,
        text: &str,
        preferred: impl Fn(u64) -> bool,
    ) -> Vec<(String, Option<u64>)> {
        let mut entries = Vec::new();
        for line in text.lines() {
            let mut rest = line;
            while !rest.trim().is_empty() {
                let ends: Vec<_> = rest
                    .match_indices(',')
                    .map(|(index, _)| index)
                    .chain([rest.len()])
                    .take(self.commas + 1)
                    .collect();
                let mut shortest = rest;
                let mut found = None;
                for end in ends.into_iter().rev() {
                    shortest = &rest[..end];
                    if let Ok(Some(id)) = self.find(shortest, &preferred) {
                        found = Some((id, end));
                        break;
                    }
                }
                let end = match found {
                    Some((id, end)) => {
                        let token = rest[..end].trim();
                        if !token.is_empty() {
                            entries.push((token.to_owned(), Some(id)));
                        }
                        end
                    }
                    None => {
                        let token = shortest.trim();
                        if !token.is_empty() {
                            entries.push((token.to_owned(), None));
                        }
                        shortest.len()
                    }
                };
                rest = rest[end..].strip_prefix(',').unwrap_or(&rest[end..]);
            }
        }
        entries
    }
}

/// Toggles `target_id` inside a comma-separated item list (`existing`), returning
/// the updated control value and whether `target_id` is now included.
pub(crate) fn toggle_entry(
    existing: &str,
    index: &ExampleIndex<'_>,
    preferred: impl Fn(u64) -> bool,
    target_id: u64,
    preferred_token: &str,
    desired: Option<bool>,
) -> (String, bool) {
    let entries = index.parse_entries(existing, preferred);
    let present = entries.iter().any(|(_, id)| *id == Some(target_id));
    let include = desired.unwrap_or(!present);
    let mut kept: Vec<String> = entries
        .into_iter()
        .filter(|(_, id)| include || *id != Some(target_id))
        .map(|(raw, _)| raw)
        .collect();
    if include && !present {
        kept.push(preferred_token.to_owned());
    }
    (kept.join(", "), include)
}

/// Removes any entry resolving to `target_id` from a comma-separated item list.
pub(crate) fn remove_entry(
    existing: &str,
    index: &ExampleIndex<'_>,
    preferred: impl Fn(u64) -> bool,
    target_id: u64,
) -> String {
    toggle_entry(existing, index, preferred, target_id, "", Some(false)).0
}

/// Names a list of examples after its first one.
pub(crate) fn summarize(text: &str) -> String {
    let mut entries = text
        .split(['\n', ','])
        .map(str::trim)
        .filter(|entry| !entry.is_empty());
    let first = entries.next().unwrap_or_default();
    let name = Path::new(first)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(first);
    match entries.count() {
        0 => name.to_owned(),
        more => format!("{name} +{more}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Space;

    fn index() -> ExampleIndex<'static> {
        ExampleIndex::new([
            (7, "/photos/cat.png"),
            (8, "/photos/dog.png"),
            (9, "/other/cat.png"),
            (12, "/photos/red, green.png"),
            (13, "/photos/8"),
        ])
    }

    #[test]
    fn examples_resolve_by_path_name_or_id() {
        let items = index();
        let resolve = |text: &str| items.resolve(text, |id| id != 9);
        for (text, ids) in [
            ("", vec![]),
            (" , \n,", vec![]),
            ("/other/cat.png", vec![9]),
            ("dog.png", vec![8]),
            ("photos/dog.png, 7", vec![7, 8]),
            ("12\n/photos/cat.png\r\ndog.png,", vec![7, 8, 12]),
            // Items in view win over others with the same name.
            ("cat.png", vec![7]),
            ("dog.png, red, green.png, 7", vec![7, 8, 12]),
            ("8", vec![8]),
            ("/photos/8", vec![13]),
        ] {
            assert_eq!(
                resolve(text).unwrap(),
                ids.into_iter().collect::<BTreeSet<_>>(),
                "{text:?}"
            );
        }
        assert_eq!(
            resolve("dog.png, at.png, 7").unwrap_err(),
            "No item matches “at.png”"
        );
        let ambiguous = items.resolve("cat.png", |_| true).unwrap_err();
        assert_eq!(ambiguous, "“cat.png” matches 2 items");
    }

    #[test]
    fn centroids_point_from_the_negative_to_the_positive_examples() {
        let vector = |values: [f32; 2]| {
            let space = Space {
                id: "visual".into(),
                dim: 2,
            };
            Arc::new(Vector::normalized(space, values.to_vec(), None).unwrap())
        };
        let (east, north) = (vector([1.0, 0.0]), vector([0.0, 1.0]));
        let direction = centroid_direction(
            std::slice::from_ref(&north),
            &[Arc::clone(&east), Arc::clone(&east)],
        )
        .unwrap();
        assert!((direction[0] - 0.5f64.sqrt()).abs() < 1e-9);
        assert!((direction[1] + 0.5f64.sqrt()).abs() < 1e-9);
        assert!(centroid_direction(std::slice::from_ref(&east), &[Arc::clone(&east)]).is_none());
        assert!(centroid_direction(&[], &[]).is_none());
    }

    #[test]
    fn summaries_name_the_first_example() {
        assert_eq!(summarize("/a/cat.png"), "cat.png");
        assert_eq!(summarize(" /a/cat.png,\n7, 8"), "cat.png +2");
        assert_eq!(summarize(""), "");
    }

    #[test]
    fn orthogonalize_direction_zeros_excluded_items_without_penalizing_shared_concepts() {
        // Basis: e0 = target ("forest"), e1 = spurious concept ("green"), e2 = unrelated.
        let target = [1.0_f64, 0.0, 0.0];
        let false_pos = [0.6_f32, 0.8, 0.0]; // green frog: overlaps target + spurious
        let both = [0.8_f32, 0.4, 0.447_213_6]; // frog in a forest: strong target + some spurious
        let dir = orthogonalize_direction(&target, &[&false_pos]).unwrap();
        let dot =
            |a: &[f64], b: &[f32]| -> f64 { a.iter().zip(b).map(|(x, &y)| x * f64::from(y)).sum() };
        assert!(dot(&dir, &false_pos).abs() < 1e-6);
        assert!(
            dot(&dir, &both) > 0.3,
            "item with both concepts stays positive"
        );
        assert!((dir.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() < 1e-12);

        // Multiple correlated exclusions are order-independent and all orthogonal.
        let false_pos_b = [0.3_f32, 0.4, 0.866_025_4];
        let dir_ab = orthogonalize_direction(&target, &[&false_pos, &false_pos_b]).unwrap();
        let dir_ba = orthogonalize_direction(&target, &[&false_pos_b, &false_pos]).unwrap();
        assert!(dot(&dir_ab, &false_pos).abs() < 1e-6);
        assert!(dot(&dir_ab, &false_pos_b).abs() < 1e-6);
        for (a, b) in dir_ab.iter().zip(&dir_ba) {
            assert!((a - b).abs() < 1e-12);
        }

        // Excluding the target direction itself cancels the axis.
        assert!(orthogonalize_direction(&target, &[&[1.0_f32, 0.0, 0.0]]).is_none());
    }

    #[test]
    fn toggle_and_preferred_token_handle_unique_names_collisions_and_commas() {
        let items = index();
        assert_eq!(items.preferred_token(8, Some("/photos/dog.png")), "dog.png");
        assert_eq!(
            items.preferred_token(7, Some("/photos/cat.png")),
            "/photos/cat.png"
        );
        assert_eq!(items.preferred_token(99, None), "99");

        let (added, on) = toggle_entry("", &items, |id| id != 9, 8, "dog.png", None);
        assert!(on);
        assert_eq!(added, "dog.png");

        // Toggling off recognizes a manually-typed numeric ID for the same item.
        let (removed, on) = toggle_entry(
            "7, 8, red, green.png",
            &items,
            |id| id != 9,
            8,
            "dog.png",
            None,
        );
        assert!(!on);
        assert_eq!(removed, "7, red, green.png");

        // Digit-only file names must never resolve to another item's numeric ID.
        let numeric_index =
            ExampleIndex::new([(7, "/photos/8"), (8, "/photos/tree.png"), (9, "/photos/99")]);
        let token7 = numeric_index.preferred_token(7, Some("/photos/8"));
        assert_eq!(token7, "/photos/8");
        assert_eq!(
            numeric_index.resolve(&token7, |_| true).unwrap(),
            BTreeSet::from([7])
        );
        // Even when item 99 is absent today, avoid emitting "99" for item 9.
        let token9 = numeric_index.preferred_token(9, Some("/photos/99"));
        assert_eq!(token9, "/photos/99");
        assert_eq!(
            numeric_index.resolve(&token9, |_| true).unwrap(),
            BTreeSet::from([9])
        );
    }
}
