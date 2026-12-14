use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::ensure;
use spatial_geometry::SlotGrid;
use spatial_sdk::api::PointGroup;
use spatial_sdk::protocol::{FacetColumn, LayoutPointOutput};
use spatial_sdk::{AttachmentMap, Result};

const TOP_LEVEL: &str = "(top level)";
const KEY_SEPARATOR: &str = "\u{1f}";

pub(crate) fn facet<'a>(
    columns: &'a [FacetColumn],
    attachments: &AttachmentMap,
    key: &str,
    count: usize,
) -> Result<Vec<Option<&'a str>>> {
    let column = columns.iter().find(|column| match column {
        FacetColumn::CategoricalInline { key: name, .. }
        | FacetColumn::Categorical { key: name, .. } => name == key,
        FacetColumn::NumericF32 { .. } | FacetColumn::NumericF64 { .. } => false,
    });
    let Some(column) = column else {
        return Ok(vec![None; count]);
    };
    let values = attachments.categorical(column)?;
    ensure!(
        values.len() == count,
        "facet {key} must have one value per item"
    );
    Ok(values)
}

pub(crate) fn hierarchy(
    columns: &[FacetColumn],
    attachments: &AttachmentMap,
    paths: &[Option<&str>],
) -> Result<Vec<[String; 3]>> {
    let hierarchy = facet(columns, attachments, "std.hierarchy", paths.len())?;
    let roots = facet(columns, attachments, "std.folder_root", paths.len())?;
    // A local source may provide only paths. Use the common parent when
    // no explicit hierarchy or source root describes the file.
    let common_parent = paths
        .iter()
        .zip(&hierarchy)
        .zip(&roots)
        .filter_map(|((&path, hierarchy), root)| {
            if hierarchy.is_some() || root.is_some() {
                return None;
            }
            path.and_then(|path| Path::new(path).parent())
        })
        .reduce(|left, right| {
            left.ancestors()
                .find(|parent| right.starts_with(parent))
                .unwrap_or_else(|| Path::new(""))
        });
    Ok(hierarchy
        .into_iter()
        .zip(paths)
        .zip(roots)
        .map(|((labels, path), root)| {
            if let Some(labels) = labels {
                // The host's categorical encoding flattens list facets.
                let delimiter = if labels.contains(KEY_SEPARATOR) {
                    KEY_SEPARATOR
                } else {
                    " / "
                };
                let mut labels = labels.splitn(3, delimiter);
                return std::array::from_fn(|_| labels.next().unwrap_or(TOP_LEVEL).to_owned());
            }
            match path {
                Some(path) => {
                    let root = root
                        .map(Path::new)
                        .or(common_parent)
                        .unwrap_or(Path::new(""));
                    folder_levels(root, Path::new(path))
                }
                None => ["(missing)", TOP_LEVEL, TOP_LEVEL].map(str::to_owned),
            }
        })
        .collect())
}

fn folder_levels(root: &Path, file: &Path) -> [String; 3] {
    let source = root
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| root.display().to_string());
    let mut folders = file
        .strip_prefix(root)
        .ok()
        .and_then(Path::parent)
        .into_iter()
        .flat_map(Path::components)
        .map(|part| part.as_os_str().to_string_lossy());
    let section = folders.next().unwrap_or(TOP_LEVEL.into()).into_owned();
    let rest: Vec<_> = folders.collect();
    let subsection = if rest.is_empty() {
        TOP_LEVEL.to_owned()
    } else {
        rest.join("/")
    };
    [source, section, subsection]
}

struct Block {
    side: u32,
    extent: [u32; 3],
}

impl Block {
    fn holding(count: u32) -> Self {
        let mut side = f64::from(count).cbrt().ceil() as u32;
        while u64::from(side).pow(3) < u64::from(count) {
            side += 1;
        }
        let rows = count.div_ceil(side);
        Self {
            side,
            extent: [side.min(count), side.min(rows), count.div_ceil(side * side)],
        }
    }

    fn offset(&self, slot: u32) -> [f32; 3] {
        let layer_size = self.side * self.side;
        let cell = [
            slot % self.side,
            slot % layer_size / self.side,
            slot / layer_size,
        ];
        std::array::from_fn(|axis| cell[axis] as f32 - (self.extent[axis] as f32 - 1.0) * 0.5)
    }
}

pub(crate) fn project(
    ids: &[u64],
    ranking: &[[String; 3]],
    order: &[usize],
    offset: usize,
    limit: usize,
) -> Vec<LayoutPointOutput> {
    let mut ranks: [HashMap<&str, u32>; 3] = Default::default();
    for labels in ranking {
        for (axis, ranks) in ranks.iter_mut().enumerate() {
            let next = ranks.len() as u32;
            ranks.entry(labels[axis].as_str()).or_insert(next);
        }
    }
    let mut group_sizes = BTreeMap::<[u32; 3], u32>::new();
    let slots: Vec<_> = order
        .iter()
        .map(|&row| {
            let index = std::array::from_fn(|axis| ranks[axis][ranking[row][axis].as_str()]);
            let size = group_sizes.entry(index).or_default();
            let slot = *size;
            *size += 1;
            (index, slot)
        })
        .collect();
    let blocks: BTreeMap<_, _> = group_sizes
        .into_iter()
        .map(|(index, count)| (index, Block::holding(count)))
        .collect();
    let grid = SlotGrid::pack(
        blocks
            .iter()
            .map(|(&index, block)| (index, block.extent.map(|axis| axis as f32).into())),
    );
    order
        .iter()
        .zip(slots)
        .skip(offset)
        .take(limit)
        .map(|(&row, (index, slot))| {
            let offset = blocks[&index].offset(slot);
            let center = grid.center(index);
            LayoutPointOutput {
                item_id: ids[row],
                position: std::array::from_fn(|axis| center[axis] + offset[axis]),
                metric_position: None,
                group: Some(PointGroup {
                    key: ranking[row].join(KEY_SEPARATOR),
                    index,
                    offset,
                }),
                coordinate_labels: ranking[row].clone().map(Some),
                semantic_target_eligible: false,
                mutable_position: false,
            }
        })
        .collect()
}
