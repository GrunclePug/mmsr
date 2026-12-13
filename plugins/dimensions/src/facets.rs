use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet};

use anyhow::ensure;
use spatial_sdk::api::ControlOption;
use spatial_sdk::protocol::{FacetColumn, UnprojectAxisKind};
use spatial_sdk::{AttachmentMap, Result};
use time::{Date, Month, OffsetDateTime, UtcOffset};

pub(crate) const NONE: &str = "none";
const CREATED_AT: &str = "std.created_at";
const MEDIA_LENGTH: &str = "std.media_length_bucket";
const DURATION: &str = "std.duration_s";

const LENGTH_BUCKETS: [(f64, &str); 12] = [
    (5.0, "under 5 s"),
    (15.0, "5-15 s"),
    (30.0, "15-30 s"),
    (60.0, "30 s-1 min"),
    (120.0, "1-2 min"),
    (300.0, "2-5 min"),
    (600.0, "5-10 min"),
    (1200.0, "10-20 min"),
    (2400.0, "20-40 min"),
    (3600.0, "40 min-1 h"),
    (7200.0, "1-2 h"),
    (f64::INFINITY, "2 h or more"),
];

pub(crate) struct Facets<'a> {
    columns: BTreeMap<&'a str, (&'a str, &'a FacetColumn)>,
    attachments: &'a AttachmentMap,
    count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct NumericScale {
    pub min: f64,
    pub max: f64,
    pub width: f64,
}

pub(crate) struct Axis {
    pub ranks: Vec<u32>,
    pub labels: Vec<Option<String>>,
    pub kind: UnprojectAxisKind,
    pub is_list: bool,
    /// Per-rank bin boundaries `[low, high]` for `Numeric` and `MediaLength` axes.
    pub rank_bounds: Vec<Option<[Option<f64>; 2]>>,
    /// Continuous numeric range for `Numeric` axes (`None` when all values are missing).
    pub numeric_scale: Option<NumericScale>,
    /// Parsed Julian day ordinals per rank for `TimestampDay` axes.
    pub day_ordinals: Vec<Option<i64>>,
}

impl Axis {
    pub fn coordinate_count(&self) -> usize {
        self.labels.iter().flatten().count()
    }

    pub fn label(&self, rank: u32) -> Option<&str> {
        self.labels[rank as usize].as_deref()
    }
}

impl<'a> Facets<'a> {
    pub fn new(columns: &'a [FacetColumn], attachments: &'a AttachmentMap, count: usize) -> Self {
        let columns = columns
            .iter()
            .map(|column| {
                let (key, display_name) = match column {
                    FacetColumn::NumericF32 {
                        key, display_name, ..
                    }
                    | FacetColumn::NumericF64 {
                        key, display_name, ..
                    }
                    | FacetColumn::Categorical {
                        key, display_name, ..
                    }
                    | FacetColumn::CategoricalInline {
                        key, display_name, ..
                    } => (key.as_str(), display_name.as_str()),
                };
                (key, (display_name, column))
            })
            .collect();
        Self {
            columns,
            attachments,
            count,
        }
    }

    pub fn default_axes(&self, bucket_count: usize) -> [&str; 3] {
        let usable = |key| self.axis(key, bucket_count).is_ok();
        for &key in self.columns.keys() {
            let Some(prefix) = key.strip_suffix(".catalog") else {
                continue;
            };
            if self
                .axis(key, bucket_count)
                .is_ok_and(|axis| axis.labels.iter().any(Option::is_some))
            {
                let page = format!("{prefix}.page");
                let linked = format!("{prefix}.linked_page");
                let lookup = |key: &str| self.columns.get_key_value(key).map(|(&key, _)| key);
                if let (Some(page), Some(linked)) = (lookup(&page), lookup(&linked)) {
                    if usable(page) && usable(linked) {
                        return [key, page, linked];
                    }
                }
            }
        }

        let mut plots = Vec::new();
        for &key in self.columns.keys() {
            if let Some(prefix) = key.strip_suffix(".xyz_plot") {
                let provenance = format!("{prefix}.result_path");
                let identities = if self.has_key(&provenance) {
                    provenance.as_str()
                } else {
                    key
                };
                if let Ok(axis) = self.axis(identities, bucket_count) {
                    plots.extend(axis.labels.iter().flatten().map(|_| prefix));
                }
            }
        }
        if let [prefix] = plots.as_slice() {
            let keys = ["xyz_x", "xyz_y", "xyz_z"].map(|axis| format!("{prefix}.{axis}"));
            let axes = keys.each_ref().map(|key| {
                self.columns
                    .get_key_value(key.as_str())
                    .filter(|&(&key, _)| usable(key))
                    .map_or(NONE, |(&key, _)| key)
            });
            if axes.iter().any(|&key| key != NONE) {
                return axes;
            }
        }

        let mut candidates = Vec::new();
        for &key in self.columns.keys() {
            if key.starts_with("score:") || key == "std.path" {
                continue;
            }
            let Ok(axis) = self.axis(key, bucket_count) else {
                continue;
            };
            if axis.labels.iter().flatten().count() < 2 {
                continue;
            }
            let present = axis
                .ranks
                .iter()
                .filter(|&&rank| axis.label(rank).is_some())
                .count();
            candidates.push((key.starts_with("std."), Reverse(present), key));
        }
        candidates.sort_unstable();
        std::array::from_fn(|index| candidates.get(index).map_or(NONE, |entry| entry.2))
    }

    pub fn resolve_key<'b>(&'b self, key: &'b str) -> &'b str {
        if self.has_key(key) {
            return key;
        }
        let Some(suffix) = key
            .strip_prefix("std.url_")
            .or_else(|| key.strip_prefix("url-catalog."))
        else {
            return key;
        };
        if !matches!(suffix, "catalog" | "page" | "linked_page") {
            return key;
        }
        let suffix = format!(".{suffix}");
        self.columns
            .keys()
            .copied()
            .find(|candidate| {
                candidate.strip_suffix(&suffix).is_some_and(|prefix| {
                    self.columns
                        .contains_key(format!("{prefix}.catalog").as_str())
                        && self.columns.contains_key(format!("{prefix}.page").as_str())
                        && self
                            .columns
                            .contains_key(format!("{prefix}.linked_page").as_str())
                })
            })
            .unwrap_or(key)
    }

    pub fn has_key(&self, key: &str) -> bool {
        matches!(key, NONE | MEDIA_LENGTH) || self.columns.contains_key(key)
    }

    pub fn key_at(&self, index: usize) -> Option<&str> {
        self.option_keys().into_iter().nth(index)
    }

    fn option_keys(&self) -> BTreeSet<&str> {
        let mut keys: BTreeSet<_> = self.columns.keys().copied().collect();
        keys.insert(MEDIA_LENGTH);
        keys.remove(NONE);
        keys
    }

    pub fn uses_numeric_buckets(&self, key: &str) -> bool {
        key != CREATED_AT
            && self.columns.get(key).is_some_and(|(_, column)| {
                matches!(
                    column,
                    FacetColumn::NumericF32 { .. } | FacetColumn::NumericF64 { .. }
                )
            })
    }

    pub fn display_name(&self, key: &str) -> String {
        if let Some((name, _)) = self.columns.get(key) {
            if !name.is_empty() && *name != key {
                return (*name).into();
            }
        }
        match key {
            NONE => "None".into(),
            CREATED_AT => "Created at".into(),
            MEDIA_LENGTH => "Media length".into(),
            "std.hierarchy" => "Hierarchy".into(),
            "std.source" => "Source".into(),
            _ => key
                .strip_prefix("score:")
                .and_then(|channel| channel.split_once(':'))
                .map_or_else(|| key.into(), |(_, name)| name.into()),
        }
    }

    pub fn options(
        &self,
        selected: &[String; 3],
        place_score: Option<&str>,
        bucket_count: usize,
    ) -> (Vec<ControlOption>, usize) {
        let mut keys = self.option_keys();
        keys.extend(selected.iter().map(String::as_str));
        keys.extend(place_score);
        keys.remove(NONE);
        let mut total = 0;
        let options = std::iter::once(NONE)
            .chain(keys)
            .map(|key| {
                let detail = (key != NONE).then(|| {
                    let Ok(axis) = self.axis(key, bucket_count) else {
                        return "Unavailable".into();
                    };
                    if !self.has_key(key) {
                        return "Unavailable".into();
                    }
                    let count = axis.coordinate_count();
                    total += count;
                    format!("{count} coords")
                });
                ControlOption {
                    value: key.into(),
                    label: self.display_name(key),
                    detail,
                }
            })
            .collect();
        (options, total)
    }

    pub fn axis(&self, key: &str, bucket_count: usize) -> Result<Axis> {
        if key == NONE {
            return Ok(Axis {
                ranks: vec![0; self.count],
                labels: vec![None],
                kind: UnprojectAxisKind::None,
                is_list: false,
                rank_bounds: vec![None],
                numeric_scale: None,
                day_ordinals: vec![None],
            });
        }
        let mut is_list = false;
        let mut values: Vec<_> = match self.columns.get(key) {
            Some((_, column @ FacetColumn::NumericF32 { .. })) => {
                let values = self.numeric(column)?;
                ensure!(
                    values.len() == self.count,
                    "facet {key} must have one value per item"
                );
                if self.uses_numeric_buckets(key) {
                    return Ok(numeric_buckets(&values, bucket_count));
                }
                values
                    .into_iter()
                    .map(|value| value.and_then(|seconds| local_day(f64::from(seconds))))
                    .collect()
            }
            Some((_, column @ FacetColumn::NumericF64 { .. })) => {
                let values = self.numeric_f64(column)?;
                ensure!(
                    values.len() == self.count,
                    "facet {key} must have one value per item"
                );
                if self.uses_numeric_buckets(key) {
                    return Ok(numeric_buckets(&values, bucket_count));
                }
                values
                    .into_iter()
                    .map(|value| value.and_then(local_day))
                    .collect()
            }
            Some((_, column)) => {
                is_list = matches!(
                    column,
                    FacetColumn::Categorical { is_list: true, .. }
                        | FacetColumn::CategoricalInline { is_list: true, .. }
                );
                self.attachments
                    .categorical(column)?
                    .into_iter()
                    .map(|value| {
                        value.and_then(|value| {
                            if key == CREATED_AT {
                                if let Ok(seconds) = value.parse::<f64>() {
                                    return local_day(seconds);
                                }
                            }
                            Some(value.to_owned())
                        })
                    })
                    .collect()
            }
            None if key == MEDIA_LENGTH => {
                let duration = match self.columns.get(DURATION) {
                    Some((_, column @ FacetColumn::NumericF32 { .. })) => self
                        .numeric(column)?
                        .into_iter()
                        .map(|value| value.map(f64::from))
                        .collect(),
                    Some((_, column @ FacetColumn::NumericF64 { .. })) => {
                        self.numeric_f64(column)?
                    }
                    _ => vec![None; self.count],
                };
                duration
                    .into_iter()
                    .map(|value| value.and_then(length_bucket).map(str::to_owned))
                    .collect()
            }
            None => vec![None; self.count],
        };
        ensure!(
            values.len() == self.count,
            "facet {key} must have one value per item"
        );
        if key == MEDIA_LENGTH {
            for value in &mut values {
                if matches!(value.as_deref(), Some("no length" | "(no length)")) {
                    *value = None;
                }
            }
        }
        let kind = if key == MEDIA_LENGTH {
            UnprojectAxisKind::MediaLength
        } else if key == CREATED_AT {
            UnprojectAxisKind::TimestampDay
        } else {
            UnprojectAxisKind::Categorical
        };
        Ok(rank_values(values, kind, is_list))
    }

    fn numeric(&self, column: &FacetColumn) -> Result<Vec<Option<f32>>> {
        Ok(self
            .attachments
            .numeric(column)?
            .into_iter()
            .map(|value| value.filter(|value| value.is_finite()))
            .collect())
    }

    fn numeric_f64(&self, column: &FacetColumn) -> Result<Vec<Option<f64>>> {
        Ok(self
            .attachments
            .numeric_f64(column)?
            .into_iter()
            .map(|value| value.filter(|value| value.is_finite()))
            .collect())
    }
}

pub(crate) fn missing_label(key: &str) -> &'static str {
    if key == MEDIA_LENGTH {
        "no length"
    } else {
        "(unset)"
    }
}

fn length_bucket(duration: f64) -> Option<&'static str> {
    if duration <= 0.0 {
        return None;
    }
    LENGTH_BUCKETS
        .iter()
        .find_map(|&(bound, label)| (duration < bound).then_some(label))
}

fn local_day(seconds: f64) -> Option<String> {
    if !seconds.is_finite() {
        return None;
    }
    let timestamp = OffsetDateTime::from_unix_timestamp(seconds.floor() as i64).ok()?;
    let offset = UtcOffset::local_offset_at(timestamp).unwrap_or(UtcOffset::UTC);
    Some(timestamp.checked_to_offset(offset)?.date().to_string())
}

fn natural_cmp(mut left: &str, mut right: &str) -> Ordering {
    while !left.is_empty() && !right.is_empty() {
        let left_digit = left.as_bytes()[0].is_ascii_digit();
        let right_digit = right.as_bytes()[0].is_ascii_digit();
        let run = |text: &str, digit| {
            text.bytes()
                .position(|byte| byte.is_ascii_digit() != digit)
                .unwrap_or(text.len())
        };
        let (a, left_rest) = left.split_at(run(left, left_digit));
        let (b, right_rest) = right.split_at(run(right, right_digit));
        let order = if left_digit && right_digit {
            let a = a.trim_start_matches('0');
            let b = b.trim_start_matches('0');
            a.len().cmp(&b.len()).then_with(|| a.cmp(b))
        } else {
            a.cmp(b)
        };
        if order != Ordering::Equal {
            return order;
        }
        (left, right) = (left_rest, right_rest);
    }
    left.cmp(right)
}

fn media_length_bounds(label: &str) -> Option<[Option<f64>; 2]> {
    let mut low = 0.0_f64;
    for &(upper, bucket_label) in &LENGTH_BUCKETS {
        if bucket_label == label {
            let high = upper.is_finite().then_some(upper);
            return Some([Some(low), high]);
        }
        low = upper;
    }
    None
}

pub(crate) fn parse_iso_day_ordinal(text: &str) -> Option<i64> {
    let mut parts = text.split('-');
    let year = parts.next()?.parse::<i32>().ok()?;
    let month = parts.next()?.parse::<u8>().ok()?;
    let day = parts.next()?.parse::<u8>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    let month = Month::try_from(month).ok()?;
    let date = Date::from_calendar_date(year, month, day).ok()?;
    Some(i64::from(date.to_julian_day()))
}

pub(crate) fn format_iso_day_ordinal(ordinal: i64) -> Option<String> {
    let julian = i32::try_from(ordinal).ok()?;
    let date = Date::from_julian_day(julian).ok()?;
    Some(date.to_string())
}

fn rank_values(values: Vec<Option<String>>, kind: UnprojectAxisKind, is_list: bool) -> Axis {
    let media_length = kind == UnprojectAxisKind::MediaLength;
    let observed: BTreeSet<_> = values.iter().flatten().map(String::as_str).collect();
    let mut labels: Vec<_> = if media_length && !observed.is_empty() {
        LENGTH_BUCKETS.iter().map(|(_, label)| *label).collect()
    } else {
        Vec::new()
    };
    let mut other: Vec<_> = observed
        .into_iter()
        .filter(|label| !labels.contains(label))
        .collect();
    other.sort_by(|left, right| natural_cmp(left, right).then_with(|| left.cmp(right)));
    labels.extend(other);

    let has_missing = media_length || values.iter().any(Option::is_none);
    let by_label: BTreeMap<_, _> = labels
        .iter()
        .enumerate()
        .map(|(rank, &label)| (label, (rank + usize::from(has_missing)) as u32))
        .collect();
    let ranks = values
        .iter()
        .map(|value| value.as_deref().map_or(0, |label| by_label[label]))
        .collect();
    let labels: Vec<Option<String>> = has_missing
        .then_some(None)
        .into_iter()
        .chain(labels.into_iter().map(|label| Some(label.to_owned())))
        .collect();
    let rank_bounds = labels
        .iter()
        .map(|label| {
            if media_length {
                label.as_deref().and_then(media_length_bounds)
            } else {
                None
            }
        })
        .collect();
    let day_ordinals = labels
        .iter()
        .map(|label| {
            if kind == UnprojectAxisKind::TimestampDay {
                label.as_deref().and_then(parse_iso_day_ordinal)
            } else {
                None
            }
        })
        .collect();
    Axis {
        ranks,
        labels,
        kind,
        is_list,
        rank_bounds,
        numeric_scale: None,
        day_ordinals,
    }
}

fn numeric_buckets<T>(values: &[Option<T>], count: usize) -> Axis
where
    T: Copy + PartialOrd + Into<f64> + std::fmt::Display,
{
    let mut finite = values.iter().flatten().copied();
    let Some(first) = finite.next() else {
        let mut axis = rank_values(vec![None; values.len()], UnprojectAxisKind::Numeric, false);
        axis.numeric_scale = None;
        return axis;
    };
    let (min, max) = finite.fold((first, first), |(min, max), value| {
        (
            if value < min { value } else { min },
            if value > max { value } else { max },
        )
    });
    if min == max {
        let scalar: f64 = min.into();
        let mut axis = rank_values(
            values
                .iter()
                .map(|value| value.map(|_| min.to_string()))
                .collect(),
            UnprojectAxisKind::Numeric,
            false,
        );
        axis.numeric_scale = Some(NumericScale {
            min: scalar,
            max: scalar,
            width: 0.0,
        });
        axis.rank_bounds = axis
            .labels
            .iter()
            .map(|label| label.as_ref().map(|_| [Some(scalar), Some(scalar)]))
            .collect();
        return axis;
    }

    let min = min.into();
    let max = max.into();
    let width = (max - min) / count as f64;
    let bounds: Vec<_> = (0..=count)
        .map(|index| {
            if index == count {
                max
            } else {
                min + width * index as f64
            }
        })
        .collect();
    let indices: Vec<_> = values
        .iter()
        .map(|value| {
            value.map(|value| {
                let index = bounds.partition_point(|bound| *bound <= value.into());
                index.saturating_sub(1).min(count - 1)
            })
        })
        .collect();
    let occupied: BTreeSet<_> = indices.iter().flatten().copied().collect();
    let mut ranks = vec![0; count];
    let has_missing = indices.iter().any(Option::is_none);
    let mut labels: Vec<_> = has_missing.then_some(None).into_iter().collect();
    let mut rank_bounds: Vec<Option<[Option<f64>; 2]>> =
        has_missing.then_some(None).into_iter().collect();
    for index in occupied {
        ranks[index] = labels.len() as u32;
        let close = if index + 1 == count { ']' } else { ')' };
        labels.push(Some(format!(
            "[{}, {}{close}",
            format_bound(bounds[index], width),
            format_bound(bounds[index + 1], width)
        )));
        rank_bounds.push(Some([Some(bounds[index]), Some(bounds[index + 1])]));
    }
    let day_ordinals = vec![None; labels.len()];
    Axis {
        ranks: indices
            .into_iter()
            .map(|index| index.map_or(0, |index| ranks[index]))
            .collect(),
        labels,
        kind: UnprojectAxisKind::Numeric,
        is_list: false,
        rank_bounds,
        numeric_scale: Some(NumericScale { min, max, width }),
        day_ordinals,
    }
}

fn format_bound(value: f64, width: f64) -> String {
    if value == 0.0 {
        return "0".into();
    }
    let decimal_places = (-width.log10().floor() + 1.0).max(0.0) as usize;
    if decimal_places <= 6 && value.abs() < 1e7 {
        let text = format!("{value:.decimal_places$}");
        if decimal_places == 0 {
            text
        } else {
            text.trim_end_matches('0').trim_end_matches('.').into()
        }
    } else {
        let precision =
            ((value.abs().log10().floor() - width.log10().floor()) + 1.0).max(1.0) as usize;
        format!("{value:.precision$e}")
    }
}
