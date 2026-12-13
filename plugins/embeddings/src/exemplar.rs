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
            index.by_id.insert(id);
            index.by_path.entry(path).or_insert(id);
            index.commas = index.commas.max(path.matches(',').count());
            let path = Path::new(path);
            if let Some(name) = path.file_name() {
                index.by_name.entry(name).or_default().push((id, path));
            }
        }
        index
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
}
