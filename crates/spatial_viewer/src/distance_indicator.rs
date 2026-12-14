//! Viridis distance indicator rendered overtop images between neighboring points.

use std::{collections::HashMap, time::Duration};

use bevy::{
    asset::{embedded_asset, RenderAssetUsages},
    camera::visibility::NoFrustumCulling,
    light::NotShadowCaster,
    mesh::{Indices, MeshVertexBufferLayoutRef, PrimitiveTopology},
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    render::render_resource::{
        AsBindGroup, Face, RenderPipelineDescriptor, SpecializedMeshPipelineError,
    },
    shader::ShaderRef,
};
use spatial_viewer_ui::DebugSettings;

use crate::{
    image_loading::BillboardPoint,
    point_cloud::{update_view_bounds, BoundaryWall, ViewBounds},
    ExplorerScene,
};

/// Forward depth pull along the view ray, in multiples of `billboard_world_size`.
/// Clears a billboard's own plane (even angled or hovered) while staying behind
/// closer layers in 3D grids (`1.25 * size` spacing).
const DEPTH_PULL_FACTOR: f32 = 0.58;
/// Soft tint alpha over billboard centers so images remain clearly legible.
const CENTER_ALPHA: f32 = 0.32;
/// High-contrast alpha across seams and gaps between adjacent billboards.
const GAP_ALPHA: f32 = 0.84;

pub(crate) struct DistanceIndicatorPlugin;

impl Plugin for DistanceIndicatorPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "distance_fill.wgsl");
        app.add_plugins(MaterialPlugin::<DistanceFillMaterial>::default())
            .init_resource::<DistanceIndicatorAssets>()
            .add_systems(
                Update,
                (
                    sync_distance_indicator.after(crate::handle_debug_buttons),
                    sync_distance_fill_depth.after(update_view_bounds),
                )
                    .chain(),
            );
    }
}

#[derive(Asset, TypePath, AsBindGroup, Clone)]
struct DistanceFillMaterial {
    #[uniform(0)]
    depth_params: Vec4,
}

impl Material for DistanceFillMaterial {
    fn fragment_shader() -> ShaderRef {
        "embedded://spatial_viewer/distance_fill.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }

    fn depth_bias(&self) -> f32 {
        // Draw after open folder backdrops (-1e5) and before labels/strips (0).
        -5.0e4
    }

    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = Some(Face::Back);
        Ok(())
    }
}

#[derive(Component)]
struct DistanceIndicatorMesh;

#[derive(Resource, Default)]
struct DistanceIndicatorAssets {
    handles: Option<(Handle<Mesh>, Handle<DistanceFillMaterial>)>,
}

fn compute_wall_radius(bounds: &ViewBounds, wall_active: bool) -> f32 {
    if !wall_active || !bounds.radius.is_finite() || bounds.radius <= 0. {
        return 0.;
    }
    bounds.radius
}

fn depth_pull(billboard_world_size: f32) -> f32 {
    if !billboard_world_size.is_finite() || billboard_world_size <= 0. {
        return 0.;
    }
    billboard_world_size * DEPTH_PULL_FACTOR
}

#[cfg(test)]
fn fragment_depth(
    frag_z: f32,
    world_pos: Vec3,
    camera_pos: Vec3,
    wall_radius: f32,
    pull: f32,
) -> Option<f32> {
    let delta = world_pos - camera_pos;
    if wall_radius > 0. {
        let abs_delta = delta.abs();
        let chebyshev = abs_delta.x.max(abs_delta.y.max(abs_delta.z));
        if chebyshev > wall_radius {
            return None;
        }
    }
    let dist = delta.length();
    let denom = dist - pull;
    let depth = if denom > dist * 1e-4 {
        (frag_z * (dist / denom)).min(1.)
    } else {
        1.
    };
    Some(depth)
}

fn sync_distance_fill_depth(
    debug: Res<DebugSettings>,
    scene: Res<ExplorerScene>,
    bounds: Option<Res<ViewBounds>>,
    walls: Query<&Visibility, With<BoundaryWall>>,
    assets: Res<DistanceIndicatorAssets>,
    mut materials: ResMut<Assets<DistanceFillMaterial>>,
) {
    if !debug.show_distance_indicator {
        return;
    }
    let Some((_, handle)) = &assets.handles else {
        return;
    };
    let wall_radius = match bounds.as_deref() {
        Some(bounds) => {
            // update_view_bounds sets each wall root's visibility from its face flag.
            let active = walls.iter().any(|v| *v == Visibility::Visible);
            compute_wall_radius(bounds, active)
        }
        None => 0.,
    };
    let pull = depth_pull(scene.billboard_world_size);
    if materials
        .get(handle)
        .is_some_and(|m| m.depth_params.x != wall_radius || m.depth_params.y != pull)
    {
        let params = &mut materials.get_mut(handle).unwrap().depth_params;
        params.x = wall_radius;
        params.y = pull;
    }
}

#[derive(Default)]
struct RebuildState {
    generation: Option<u64>,
    next_drag_update: Duration,
    pending: bool,
}

#[allow(clippy::too_many_arguments)]
fn sync_distance_indicator(
    mut commands: Commands,
    debug: Res<DebugSettings>,
    scene: Res<ExplorerScene>,
    time: Option<Res<Time>>,
    mut rebuild: Local<RebuildState>,
    mut assets: ResMut<DistanceIndicatorAssets>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<DistanceFillMaterial>>,
    mut overlay: Query<&mut Visibility, With<DistanceIndicatorMesh>>,
) {
    let mesh = if debug.show_distance_indicator {
        let now = time.as_ref().map(|time| time.elapsed());
        if rebuild.generation == Some(scene.folder_generation) {
            // A drag may end before the next rebuild. Keep its final edit pending.
            rebuild.pending |= scene.is_changed();
            if !rebuild.pending || now.is_some_and(|t| t < rebuild.next_drag_update) {
                return;
            }
        }
        rebuild.generation = Some(scene.folder_generation);
        rebuild.pending = false;
        rebuild.next_drag_update = now.unwrap_or_default() + Duration::from_millis(100);
        build_mesh(&scene.image_points, scene.billboard_world_size)
    } else if rebuild.generation.take().is_some() {
        None
    } else {
        return;
    };
    let Some(mesh) = mesh else {
        if let Ok(mut visibility) = overlay.single_mut() {
            *visibility = Visibility::Hidden;
        }
        return;
    };
    let (handle, material) = assets.handles.get_or_insert_with(|| {
        (
            meshes.reserve_handle(),
            materials.add(DistanceFillMaterial {
                depth_params: Vec4::new(0., depth_pull(scene.billboard_world_size), 0., 0.),
            }),
        )
    });
    meshes
        .insert(handle.id(), mesh)
        .expect("retained overlay mesh handle");
    if let Ok(mut visibility) = overlay.single_mut() {
        *visibility = Visibility::Visible;
    } else {
        commands.spawn((
            DistanceIndicatorMesh,
            Mesh3d(handle.clone()),
            MeshMaterial3d(material.clone()),
            Visibility::Visible,
            NoFrustumCulling,
            NotShadowCaster,
            Pickable::IGNORE,
        ));
    }
}

// Matplotlib Viridis sampled every sixteenth, including the final endpoint.
fn viridis(t: f32, alpha: f32) -> [f32; 4] {
    const STOPS: [[u8; 3]; 17] = [
        [68, 1, 84],
        [72, 24, 106],
        [71, 45, 123],
        [66, 64, 134],
        [59, 82, 139],
        [51, 99, 141],
        [44, 114, 142],
        [38, 130, 142],
        [33, 145, 140],
        [31, 160, 136],
        [40, 174, 128],
        [63, 188, 115],
        [94, 201, 98],
        [132, 212, 75],
        [173, 220, 48],
        [216, 226, 25],
        [253, 231, 37],
    ];
    let x = t.clamp(0., 1.) * (STOPS.len() - 1) as f32;
    let i = (x as usize).min(STOPS.len() - 2);
    let stop = |i: usize| Srgba::from_u8_array_no_alpha(STOPS[i]);
    let srgb = stop(i).mix(&stop(i + 1), x - i as f32);
    LinearRgba::from(srgb).with_alpha(alpha).to_f32_array()
}

struct DistanceRange {
    low: f32,
    high: f32,
}

impl DistanceRange {
    fn new(mut distances: Vec<f32>) -> Self {
        distances.sort_unstable_by(f32::total_cmp);
        let last = distances.len() - 1;
        // Sample the nearest ranks at 5% and 95%, symmetrically.
        let trim = (last + 10) / 20;
        let (low, high) = (distances[trim], distances[last - trim]);
        if high - low <= 1e-6 {
            Self {
                low: distances[0],
                high: distances[last],
            }
        } else {
            Self { low, high }
        }
    }

    fn normalize(&self, d: f32) -> f32 {
        if self.high == self.low {
            0.5
        } else {
            ((d - self.low) / (self.high - self.low)).clamp(0., 1.)
        }
    }
}

#[derive(Clone, Copy)]
struct Sample {
    position: Vec3,
    metric: Vec3,
}

struct Edge {
    a: usize,
    b: usize,
    covered: bool,
}

struct Layout {
    edges: Vec<Edge>,
    quads: Vec<[usize; 4]>,
    normal: Option<Vec3>,
    radius: f32,
}

fn lattice(points: &[Sample], size: f32) -> Option<Layout> {
    let mut cells = vec![IVec3::ZERO; points.len()];
    let mut axes = Vec::new();
    let mut step = Vec3::splat(f32::INFINITY);
    let tol = (size * 1e-3).max(1e-5);
    for axis in 0..3 {
        let mut coordinates: Vec<_> = points.iter().map(|p| p.position[axis]).collect();
        coordinates.sort_unstable_by(f32::total_cmp);
        let first = coordinates[0];
        if *coordinates.last()? - first <= tol {
            continue;
        }
        // Cluster coordinates within `tol` so f32 rounding from world offsets
        // never splits one grid line into a tiny spurious gap.
        let mut levels = Vec::new();
        let mut cluster_start = first;
        let mut cluster_sum = 0.0f64;
        let mut cluster_count = 0u32;
        for &coord in &coordinates {
            if coord - cluster_start <= tol {
                cluster_sum += coord as f64;
                cluster_count += 1;
            } else {
                levels.push((cluster_sum / cluster_count as f64) as f32);
                cluster_start = coord;
                cluster_sum = coord as f64;
                cluster_count = 1;
            }
        }
        levels.push((cluster_sum / cluster_count as f64) as f32);
        if levels.len() < 2 {
            continue;
        }
        let origin = levels[0];
        let span = *levels.last()? - origin;
        let gap = levels.windows(2).map(|w| w[1] - w[0]).reduce(f32::min)?;
        // Refine the step across the whole extent so rounding error doesn't
        // accumulate along a long row of non-integer world coordinates.
        let count = (levels.len() - 1) as f32;
        let intervals = if gap >= 0.95 * span / count {
            count
        } else {
            (span / gap).round()
        };
        if !intervals.is_finite() || intervals < 1. || intervals >= i32::MAX as f32 {
            return None;
        }
        step[axis] = span / intervals;
        axes.push(axis);
        for (cell, point) in cells.iter_mut().zip(points) {
            let x = (point.position[axis] - origin) / step[axis];
            if (x - x.round()).abs() > 0.05 {
                return None;
            }
            cell[axis] = x.round() as i32;
        }
    }
    let mut occupied = HashMap::with_capacity(points.len());
    for (i, &cell) in cells.iter().enumerate() {
        if occupied.insert(cell, i).is_some() {
            return None;
        }
    }
    let mut next = vec![[None; 3]; points.len()];
    for (i, &cell) in cells.iter().enumerate() {
        for &axis in &axes {
            next[i][axis] = occupied.get(&(cell + IVec3::AXES[axis])).copied();
        }
    }
    let mut quads = Vec::new();
    let mut covered = vec![[false; 3]; points.len()];
    if let &[u, v] = axes.as_slice() {
        for (a, neighbors) in next.iter().enumerate() {
            if let (Some(b), Some(d)) = (neighbors[u], neighbors[v]) {
                if let Some(c) = next[b][v] {
                    quads.push([a, b, c, d]);
                    covered[a][u] = true;
                    covered[a][v] = true;
                    covered[b][v] = true;
                    covered[d][u] = true;
                }
            }
        }
    }
    let mut edges = Vec::new();
    for (a, neighbors) in next.iter().enumerate() {
        for &axis in &axes {
            if let Some(b) = neighbors[axis] {
                edges.push(Edge {
                    a,
                    b,
                    covered: covered[a][axis],
                });
            }
        }
    }
    if edges.is_empty() {
        return None;
    }
    // Only 2D sheets share a single plane normal; 1D and 3D layouts use
    // convex 3D diamond bridges visible from any camera angle.
    let normal = (axes.len() == 2)
        .then(|| {
            (0..3)
                .rev()
                .find(|axis| !axes.contains(axis))
                .map(|axis| Vec3::AXES[axis])
        })
        .flatten();
    let radius_factor = match axes.len() {
        1 | 2 => 0.30,
        _ => 0.24,
    };
    Some(Layout {
        edges,
        quads,
        normal,
        radius: radius_factor * step.min_element().min(size),
    })
}

// A balanced k-d tree stored in median order. Split the widest axis so
// even a flat or nearly collinear cloud can prune the far half efficiently.
struct Split {
    index: usize,
    axis: usize,
}

fn partition(nodes: &mut [Split], points: &[Sample]) {
    if nodes.len() <= 1 {
        return;
    }
    let mut low = Vec3::splat(f32::INFINITY);
    let mut high = Vec3::splat(f32::NEG_INFINITY);
    for node in nodes.iter() {
        let p = points[node.index].position;
        low = low.min(p);
        high = high.max(p);
    }
    let axis = (high - low).max_position();
    let (left, pivot, right) = nodes.select_nth_unstable_by(nodes.len() / 2, |a, b| {
        points[a.index].position[axis]
            .total_cmp(&points[b.index].position[axis])
            .then(a.index.cmp(&b.index))
    });
    pivot.axis = axis;
    partition(left, points);
    partition(right, points);
}

const K: usize = 3;

fn nearest(nodes: &[Split], points: &[Sample], i: usize, best: &mut [(f32, usize); K]) {
    if nodes.is_empty() {
        return;
    }
    let (left, rest) = nodes.split_at(nodes.len() / 2);
    let pivot = &rest[0];
    let right = &rest[1..];
    let delta = points[i].position - points[pivot.index].position;
    let candidate = (delta.length_squared(), pivot.index);
    if candidate.0 > 0. && candidate < best[K - 1] {
        let slot = best.partition_point(|&pair| pair < candidate);
        best[slot..].rotate_right(1);
        best[slot] = candidate;
    }
    let offset = delta[pivot.axis];
    let (near, far) = if offset < 0. {
        (left, right)
    } else {
        (right, left)
    };
    nearest(near, points, i, best);
    if offset * offset <= best[K - 1].0 {
        nearest(far, points, i, best);
    }
}

fn irregular(points: &[Sample], size: f32) -> Option<Layout> {
    let mut tree: Vec<_> = (0..points.len())
        .map(|index| Split { index, axis: 0 })
        .collect();
    // A stack of coincident markers has only one display coordinate.
    tree.sort_unstable_by(|a, b| {
        let p = points[a.index].position;
        let q = points[b.index].position;
        p.x.total_cmp(&q.x)
            .then(p.y.total_cmp(&q.y))
            .then(p.z.total_cmp(&q.z))
            .then(a.index.cmp(&b.index))
    });
    tree.dedup_by(|a, b| points[a.index].position == points[b.index].position);
    if tree.len() < 2 {
        return None;
    }
    partition(&mut tree, points);
    let mut pairs = Vec::with_capacity(tree.len() * K);
    let mut distances = Vec::with_capacity(tree.len());
    for node in &tree {
        let i = node.index;
        let mut best = [(f32::INFINITY, usize::MAX); K];
        nearest(&tree, points, i, &mut best);
        distances.push(best[0].0.sqrt());
        for (d, j) in best {
            if d.is_finite() {
                pairs.push((i.min(j), i.max(j)));
            }
        }
    }
    distances.sort_unstable_by(f32::total_cmp);
    let n = distances.len();
    let median = (distances[(n - 1) / 2] + distances[n / 2]) * 0.5;
    pairs.sort_unstable();
    pairs.dedup();
    let edges = pairs
        .into_iter()
        .filter(|&(a, b)| points[a].position.distance(points[b].position) <= 3. * median)
        .map(|(a, b)| Edge {
            a,
            b,
            covered: false,
        })
        .collect();
    Some(Layout {
        edges,
        quads: Vec::new(),
        normal: None,
        radius: 0.22 * size,
    })
}

#[derive(Default)]
struct Fill {
    positions: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

impl Fill {
    fn vertex(&mut self, position: Vec3, color: [f32; 4]) {
        self.positions.push(position.to_array());
        self.colors.push(color);
    }

    fn double_sided_triangle(&mut self, a: u32, b: u32, c: u32) {
        self.indices.extend([a, b, c, a, c, b]);
    }

    /// Flat double-sided diamond in a 2D sheet plane, tapering to the image centers.
    fn flat_diamond(
        &mut self,
        a: Vec3,
        b: Vec3,
        side: Vec3,
        center_color: [f32; 4],
        gap_color: [f32; 4],
    ) {
        let i = self.positions.len() as u32;
        let mid = a.midpoint(b);
        self.vertex(a, center_color);
        self.vertex(mid - side, gap_color);
        self.vertex(b, center_color);
        self.vertex(mid + side, gap_color);
        self.double_sided_triangle(i, i + 1, i + 2);
        self.double_sided_triangle(i, i + 2, i + 3);
    }

    /// Convex 4-sided diamond bridge (elongated octahedron) with outward CCW
    /// winding so back-face culling prevents internal self-overlap from any angle.
    fn diamond_bridge(
        &mut self,
        a: Vec3,
        b: Vec3,
        direction: Vec3,
        radius: f32,
        center_color: [f32; 4],
        gap_color: [f32; 4],
    ) {
        let u = direction.any_orthonormal_vector();
        let v = direction.cross(u);
        let mid = a.midpoint(b);
        let base = self.positions.len() as u32;
        self.vertex(a, center_color);
        self.vertex(b, center_color);
        for offset in [u * radius, v * radius, -u * radius, -v * radius] {
            self.vertex(mid + offset, gap_color);
        }
        let ring = base + 2;
        for k in 0..4u32 {
            let next = (k + 1) % 4;
            self.indices.extend([base + 1, ring + k, ring + next]);
            self.indices.extend([base, ring + next, ring + k]);
        }
    }

    fn mesh(self) -> Mesh {
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.colors)
        .with_inserted_indices(Indices::U32(self.indices))
    }
}

fn build_mesh(input: &[BillboardPoint], size: f32) -> Option<Mesh> {
    let candidates = input.iter().filter(|p| !p.is_query && p.scale >= 0.99);
    // In a snapped grid, unmapped dock items and placeholders have no metric
    // coordinates. Exclude them before finding neighbors or normalizing colors.
    let use_metric = candidates.clone().any(|p| p.metric_position.is_some());
    let points: Vec<_> = candidates
        .filter_map(|p| {
            let position = p.position;
            let metric = if use_metric {
                p.metric_position?
            } else {
                position
            };
            (position.is_finite() && metric.is_finite()).then_some(Sample { position, metric })
        })
        .collect();
    if points.len() < 2 {
        return None;
    }
    let layout = lattice(&points, size).or_else(|| irregular(&points, size))?;
    if layout.edges.is_empty() {
        return None;
    }
    let distance = |a: usize, b: usize| points[a].metric.distance(points[b].metric);
    let mut incident = vec![(0., 0u32); points.len()];
    let mut distances = Vec::with_capacity(layout.edges.len());
    for edge in &layout.edges {
        let d = distance(edge.a, edge.b);
        distances.push(d);
        for i in [edge.a, edge.b] {
            incident[i].0 += d;
            incident[i].1 += 1;
        }
    }
    let range = DistanceRange::new(distances);
    let color = |d, alpha| viridis(range.normalize(d), alpha);
    let mut fill = Fill::default();
    for corners in layout.quads {
        let [a, b, c, d] = corners;
        let center = corners
            .map(|i| points[i].position)
            .into_iter()
            .sum::<Vec3>()
            * 0.25;
        let mut sum = distance(a, c) + distance(b, d);
        let start = fill.positions.len() as u32;
        for (i, j) in [(a, b), (b, c), (c, d), (d, a)] {
            let (total, count) = incident[i];
            let edge = distance(i, j);
            sum += edge;
            fill.vertex(
                points[i].position,
                color(total / count as f32, CENTER_ALPHA),
            );
            fill.vertex(
                points[i].position.midpoint(points[j].position),
                color(edge, GAP_ALPHA),
            );
        }
        fill.vertex(center, color(sum / 6., GAP_ALPHA));
        for i in 0..8 {
            fill.double_sided_triangle(start + i, start + (i + 1) % 8, start + 8);
        }
    }
    for edge in layout.edges.into_iter().filter(|edge| !edge.covered) {
        let (a, b) = (points[edge.a].position, points[edge.b].position);
        let delta = b - a;
        let edge_len = delta.length();
        let Some(direction) = delta.try_normalize() else {
            continue;
        };
        let radius = layout.radius.min(edge_len * 0.35);
        let d = distance(edge.a, edge.b);
        let center_color = color(d, CENTER_ALPHA);
        let gap_color = color(d, GAP_ALPHA);
        if let Some(normal) = layout.normal {
            fill.flat_diamond(
                a,
                b,
                normal.cross(direction) * radius,
                center_color,
                gap_color,
            );
        } else {
            fill.diamond_bridge(a, b, direction, radius, center_color, gap_color);
        }
    }
    Some(fill.mesh())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::mesh::VertexAttributeValues;

    fn point(position: Vec3) -> BillboardPoint {
        BillboardPoint {
            image_id: 0,
            point_key: None,
            status: spatial_api::PointStatus::Ready,
            path: "image".into(),
            display_face_path: None,
            position,
            metric_position: None,
            scale: 1.0,
            score: None,
            is_query: false,
            is_video: false,
            duration_seconds: None,
            source_size: None,
            coordinate_labels: [None, None, None],
            media_rev: 0,
            primary_rev: 0,
            tile: None,
        }
    }

    fn positions(mesh: &Mesh) -> &[[f32; 3]] {
        mesh.attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap()
            .as_float3()
            .unwrap()
    }

    fn colors(mesh: &Mesh) -> &[[f32; 4]] {
        let Some(VertexAttributeValues::Float32x4(colors)) = mesh.attribute(Mesh::ATTRIBUTE_COLOR)
        else {
            panic!("missing vertex colors");
        };
        colors
    }

    fn check_mesh(mesh: &Mesh, vertices: usize, triangles: usize) {
        assert_eq!(positions(mesh).len(), vertices);
        assert_eq!(colors(mesh).len(), vertices);
        assert!(colors(mesh)
            .iter()
            .all(|c| c[3] == CENTER_ALPHA || c[3] == GAP_ALPHA));
        let indices = mesh.indices().unwrap();
        assert_eq!(indices.len(), triangles * 3);
        assert!(indices.iter().all(|i| i < vertices));
    }

    fn assert_outward_diamond_bridges(mesh: &Mesh, bridge_count: usize) {
        let verts = positions(mesh);
        let Indices::U32(indices) = mesh.indices().unwrap() else {
            panic!("expected u32 indices");
        };
        assert_eq!(verts.len(), bridge_count * 6);
        assert_eq!(indices.len(), bridge_count * 8 * 3);
        for b in 0..bridge_count {
            let a = Vec3::from_array(verts[b * 6]);
            let end = Vec3::from_array(verts[b * 6 + 1]);
            let mid = a.midpoint(end);
            for t in 0..8 {
                let tri = &indices[(b * 8 + t) * 3..(b * 8 + t + 1) * 3];
                let v0 = Vec3::from_array(verts[tri[0] as usize]);
                let v1 = Vec3::from_array(verts[tri[1] as usize]);
                let v2 = Vec3::from_array(verts[tri[2] as usize]);
                let normal = (v1 - v0).cross(v2 - v0);
                let centroid = (v0 + v1 + v2) / 3.;
                assert!(
                    normal.dot(centroid - mid) > 0.,
                    "bridge {b} triangle {t} is wound inward"
                );
            }
        }
    }

    #[test]
    fn viridis_is_linear_rgba_with_increasing_luminance() {
        for (t, [r, g, b]) in [
            (0., [68, 1, 84]),
            (0.5, [33, 145, 140]),
            (1., [253, 231, 37]),
        ] {
            let expected = LinearRgba::from(Srgba::rgb_u8(r, g, b));
            assert_eq!(viridis(t, 1.), expected.to_f32_array());
        }
        let mut last = 0.;
        for i in 0..=256 {
            let color = viridis(i as f32 / 256., GAP_ALPHA);
            assert!(color.iter().all(|v| (0.0..=1.0).contains(v)));
            let [r, g, b, a] = color;
            assert_eq!(a, GAP_ALPHA);
            let luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            assert!(luminance > last);
            last = luminance;
        }
    }

    #[test]
    fn distance_range_clips_outliers_and_handles_collapsed_percentiles() {
        let mut samples: Vec<_> = (0..20).map(|i| i as f32).collect();
        samples.push(10_000.);
        let range = DistanceRange::new(samples);
        assert_eq!(range.normalize(1.), 0.);
        assert_eq!(range.normalize(10.), 0.5);
        assert_eq!(range.normalize(19.), 1.);
        assert_eq!(range.normalize(10_000.), 1.);
        assert_eq!(DistanceRange::new(vec![3.; 5]).normalize(3.), 0.5);
        let mut repeated = vec![1.; 100];
        repeated.push(4.);
        assert_eq!(DistanceRange::new(repeated).normalize(4.), 1.);
    }

    #[test]
    fn mixed_points_only_connect_finite_metric_samples() {
        let mut points = [Vec3::ZERO, Vec3::X, Vec3::X * 2., Vec3::X * 3.].map(point);
        points[0].metric_position = Some(Vec3::X * 1.75);
        points[1].metric_position = Some(Vec3::X * 2.);
        points[2].metric_position = Some(Vec3::NAN);
        let mesh = build_mesh(&points, 1.).unwrap();
        check_mesh(&mesh, 6, 8);
        assert_eq!(colors(&mesh)[0], viridis(0.5, CENTER_ALPHA));
        assert_eq!(colors(&mesh)[2], viridis(0.5, GAP_ALPHA));
        points[1].metric_position = None;
        assert!(build_mesh(&points, 1.).is_none());
        points[0].position = Vec3::NAN;
        assert!(build_mesh(&points, 1.).is_none());
    }

    fn metric_grid() -> [BillboardPoint; 4] {
        let mut points = [Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Z, Vec3::Z].map(point);
        for p in &mut points {
            p.metric_position = Some(p.position * Vec3::new(1., 1., 8.));
        }
        points
    }

    #[test]
    fn dock_and_folder_previews_preserve_the_grid_quad_and_its_metric_colors() {
        let mut points = Vec::from(metric_grid());
        let grid = build_mesh(&points, 1.).unwrap();
        check_mesh(&grid, 9, 16);
        points.push(point(Vec3::new(0.3, 2., 0.7)));
        let mut preview = point(Vec3::new(0.45, 0., 0.6));
        preview.scale = 0.25;
        preview.metric_position = Some(Vec3::splat(1000.));
        points.push(preview);
        for input in [&points[..5], &points[..]] {
            let mesh = build_mesh(input, 1.).unwrap();
            check_mesh(&mesh, 9, 16);
            assert_eq!(positions(&mesh), positions(&grid));
            assert_eq!(colors(&mesh), colors(&grid));
        }
    }

    #[test]
    fn queries_and_previews_cannot_select_metric_mode_for_a_world_layout() {
        let mut points = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z].map(point);
        points[2].is_query = true;
        points[2].metric_position = Some(Vec3::Y);
        points[3].scale = 0.5;
        points[3].metric_position = Some(Vec3::Z);
        check_mesh(&build_mesh(&points, 1.).unwrap(), 6, 8);
    }

    #[test]
    fn sheet_uses_continuous_edge_corner_and_diagonal_distances_with_center_gap_alpha() {
        let mesh = build_mesh(&metric_grid(), 1.).unwrap();
        check_mesh(&mesh, 9, 16);
        let at = |position: Vec3| {
            let i = positions(&mesh)
                .iter()
                .position(|&p| p == position.to_array())
                .unwrap();
            colors(&mesh)[i]
        };
        assert_eq!(at(Vec3::X * 0.5), viridis(0., GAP_ALPHA));
        assert_eq!(at(Vec3::Z * 0.5), viridis(1., GAP_ALPHA));
        assert_eq!(at(Vec3::ZERO), viridis(0.5, CENTER_ALPHA));
        let mean = (1. + 8. + 65_f32.sqrt()) / 3.;
        assert_eq!(
            at((Vec3::X + Vec3::Z) * 0.5),
            viridis((mean - 1.) / 7., GAP_ALPHA)
        );
    }

    #[test]
    fn lattice_tolerates_float_rounding_on_grid_lines_and_flat_axes() {
        let mut points = Vec::from(metric_grid());
        // Simulate 1-ULP / small world-offset float jitter along grid columns and flat Y axis.
        points[1].position.y = 1e-5;
        points[2].position.x += 5e-5;
        points[3].position.z -= 5e-5;
        let mesh = build_mesh(&points, 1.).unwrap();
        check_mesh(&mesh, 9, 16);
    }

    #[test]
    fn strip_gets_3d_diamond_bridges_and_unpaired_2d_edge_gets_flat_diamond() {
        let mut points: Vec<_> = (0..8).map(|i| point(Vec3::X * i as f32)).collect();
        let mesh = build_mesh(&points, 0.5).unwrap();
        check_mesh(&mesh, 7 * 6, 7 * 8);
        assert_outward_diamond_bridges(&mesh, 7);
        points.truncate(3);
        points.extend([Vec3::Y, Vec3::X + Vec3::Y].map(point));
        check_mesh(&build_mesh(&points, 1.).unwrap(), 9 + 4, 16 + 4);
    }

    #[test]
    fn cube_has_twelve_outward_diamond_bridges() {
        let points: Vec<_> = (0..8)
            .map(|i| {
                point(Vec3::new(
                    (i & 1) as f32,
                    ((i >> 1) & 1) as f32,
                    (i >> 2) as f32,
                ))
            })
            .collect();
        let mesh = build_mesh(&points, 1.).unwrap();
        check_mesh(&mesh, 12 * 6, 12 * 8);
        assert_outward_diamond_bridges(&mesh, 12);
    }

    #[test]
    fn irregular_neighbors_are_local_unique_and_deterministic() {
        let points = [
            Vec3::ZERO,
            Vec3::X,
            Vec3::new(0.4, 1.31, 0.2),
            Vec3::new(0.7, 0.8, 1.1),
            Vec3::splat(100.),
        ]
        .map(point);
        let mesh = build_mesh(&points, 1.).unwrap();
        check_mesh(&mesh, 6 * 6, 6 * 8);
        assert_outward_diamond_bridges(&mesh, 6);
        assert!(positions(&mesh).iter().flatten().all(|v| v.abs() < 2.));
        assert_eq!(
            positions(&mesh),
            positions(&build_mesh(&points, 1.).unwrap())
        );
    }

    #[test]
    fn nearest_three_match_exhaustive_search_including_ties() {
        let points: Vec<_> = (0..97)
            .map(|i| Sample {
                position: Vec3::new((i % 11) as f32, (i * 13 % 19) as f32, (i % 3) as f32),
                metric: Vec3::ZERO,
            })
            .collect();
        let mut tree: Vec<_> = (0..points.len())
            .map(|index| Split { index, axis: 0 })
            .collect();
        partition(&mut tree, &points);
        for (i, point) in points.iter().enumerate() {
            let mut expected: Vec<_> = points
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(j, other)| (point.position.distance_squared(other.position), j))
                .collect();
            expected.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
            let mut best = [(f32::INFINITY, usize::MAX); K];
            nearest(&tree, &points, i, &mut best);
            assert_eq!(best, expected[..K]);
        }
    }

    #[test]
    fn nothing_to_connect_after_filtering() {
        let mut query = point(Vec3::X);
        query.is_query = true;
        assert!(build_mesh(&[], 1.).is_none());
        assert!(build_mesh(&[point(Vec3::ZERO)], 1.).is_none());
        assert!(build_mesh(&[point(Vec3::ZERO), query, point(Vec3::NAN)], 1.).is_none());
    }

    fn overlay_app() -> App {
        let mut scene = crate::tests::test_scene();
        scene.image_points = vec![point(Vec3::ZERO), point(Vec3::Y)];
        let mut app = App::new();
        app.insert_resource(scene)
            .init_resource::<DebugSettings>()
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<DistanceFillMaterial>>()
            .init_resource::<DistanceIndicatorAssets>()
            .add_systems(
                Update,
                (sync_distance_indicator, sync_distance_fill_depth).chain(),
            );
        app
    }

    #[test]
    fn depth_pull_draws_over_own_layer_occludes_deeper_layers_and_clips_wall() {
        let mut bounds = ViewBounds::default();
        assert_eq!(compute_wall_radius(&bounds, true), 0.);
        bounds.radius = 40.;
        assert_eq!(compute_wall_radius(&bounds, false), 0.);
        let wall_radius = compute_wall_radius(&bounds, true);
        assert_eq!(wall_radius, 40.);

        let size = crate::BILLBOARD_WORLD_SIZE;
        let pull = depth_pull(size);
        assert!(pull > 0.5 * size && pull < 0.7 * size);
        assert_eq!(depth_pull(0.), 0.);
        assert_eq!(depth_pull(f32::NAN), 0.);

        let near = PerspectiveProjection::default().near;
        let cam = Vec3::new(0., 0., 20.);
        let layer0_dist = 20.;
        let layer1_dist = 20. + 1.25 * size;

        // Front layer fill beats front layer billboard (even hovered & rotated 45 deg).
        let layer0_billboard_z =
            near / (layer0_dist - 0.5 * 1.15 * size * std::f32::consts::FRAC_1_SQRT_2);
        let layer0_frag_z = near / layer0_dist;
        let layer0_fill_z =
            fragment_depth(layer0_frag_z, Vec3::ZERO, cam, wall_radius, pull).unwrap();
        assert!(
            layer0_fill_z > layer0_billboard_z,
            "front fill ({layer0_fill_z}) must draw overtop front billboard ({layer0_billboard_z})"
        );

        // Second layer fill stays behind front layer billboard, but draws overtop second layer billboard.
        let layer0_flat_z = near / layer0_dist;
        let layer1_billboard_z = near / layer1_dist;
        let layer1_pos = Vec3::new(0., 0., -1.25 * size);
        let layer1_fill_z =
            fragment_depth(layer1_billboard_z, layer1_pos, cam, wall_radius, pull).unwrap();
        assert!(
            layer1_fill_z < layer0_flat_z,
            "layer 1 fill ({layer1_fill_z}) must be occluded by layer 0 billboard ({layer0_flat_z})"
        );
        assert!(
            layer1_fill_z > layer1_billboard_z,
            "layer 1 fill ({layer1_fill_z}) must draw overtop layer 1 billboard ({layer1_billboard_z})"
        );

        // Fragments outside an active boundary wall are discarded; inactive wall keeps them.
        let outside = cam + Vec3::new(wall_radius + 1., 0., -5.);
        assert!(fragment_depth(0.01, outside, cam, wall_radius, pull).is_none());
        assert!(fragment_depth(0.01, outside, cam, 0., pull).is_some());

        // Camera inside pull distance clamps cleanly to near plane (1.0).
        let very_close = cam + Vec3::NEG_Z * (0.5 * pull);
        assert_eq!(
            fragment_depth(0.5, very_close, cam, wall_radius, pull),
            Some(1.)
        );
    }

    #[test]
    fn depth_tracks_wall_visibility_and_pull_without_scene_edits() {
        let mut app = overlay_app();
        app.world_mut()
            .resource_mut::<DebugSettings>()
            .show_distance_indicator = true;
        app.init_resource::<ViewBounds>();
        app.world_mut().resource_mut::<ViewBounds>().radius = 20.;
        crate::point_cloud::spawn_boundary_walls(
            &mut app.world_mut().commands(),
            &mut Assets::default(),
            &mut Assets::default(),
            &mut Assets::default(),
            None,
        );
        app.world_mut().flush();
        let params = |app: &App| {
            let materials = app.world().resource::<Assets<DistanceFillMaterial>>();
            materials.iter().next().unwrap().1.depth_params
        };
        let expected_pull =
            depth_pull(app.world().resource::<ExplorerScene>().billboard_world_size);
        app.update();
        assert_eq!(params(&app).x, 0.);
        assert_eq!(params(&app).y, expected_pull);
        let mut walls = app
            .world_mut()
            .query_filtered::<&mut Visibility, With<BoundaryWall>>();
        *walls.iter_mut(app.world_mut()).next().unwrap() = Visibility::Visible;
        app.update();
        assert_eq!(params(&app).x, 20.);
        assert_eq!(params(&app).y, expected_pull);
    }

    #[test]
    fn drag_updates_flush_after_100ms_but_layouts_and_toggles_are_immediate() {
        let mut app = overlay_app();
        app.init_resource::<Time>();
        app.world_mut()
            .resource_mut::<DebugSettings>()
            .show_distance_indicator = true;
        app.update();
        let height = |app: &App| {
            let meshes = app.world().resource::<Assets<Mesh>>();
            let (_, mesh) = meshes.iter().next().unwrap();
            positions(mesh)[1][1]
        };
        let advance = |app: &mut App, millis| {
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(Duration::from_millis(millis));
            app.update();
        };
        for (millis, y) in [(20, 2.), (79, 3.)] {
            app.world_mut().resource_mut::<ExplorerScene>().image_points[1].position = Vec3::Y * y;
            advance(&mut app, millis);
            assert_eq!(height(&app), 1.);
        }
        advance(&mut app, 1);
        assert_eq!(height(&app), 3.);
        app.world_mut().resource_mut::<ExplorerScene>().image_points[1].position = Vec3::Y * 4.;
        app.world_mut()
            .resource_mut::<ExplorerScene>()
            .folder_generation += 1;
        advance(&mut app, 1);
        assert_eq!(height(&app), 4.);
        app.world_mut().resource_mut::<ExplorerScene>().image_points[1].position = Vec3::Y * 5.;
        for enabled in [false, true] {
            app.world_mut()
                .resource_mut::<DebugSettings>()
                .show_distance_indicator = enabled;
            advance(&mut app, 1);
        }
        assert_eq!(height(&app), 5.);
    }

    #[test]
    fn disabled_by_default_then_reuses_one_mesh_and_material_across_layout_changes() {
        let mut app = overlay_app();
        app.update();
        assert!(
            !app.world()
                .resource::<DebugSettings>()
                .show_distance_indicator
        );
        assert!(app.world().resource::<Assets<Mesh>>().is_empty());
        assert!(app
            .world()
            .resource::<Assets<DistanceFillMaterial>>()
            .is_empty());
        let mut overlay = app
            .world_mut()
            .query_filtered::<(Entity, &Visibility, &Mesh3d), With<DistanceIndicatorMesh>>();
        assert_eq!(overlay.iter(app.world()).count(), 0);
        app.world_mut()
            .resource_mut::<DebugSettings>()
            .show_distance_indicator = true;
        app.update();
        let (entity, visibility, mesh) = overlay.single(app.world()).unwrap();
        assert_eq!(*visibility, Visibility::Visible);
        let id = mesh.0.id();
        app.world_mut().resource_mut::<ExplorerScene>().image_points[1].position = Vec3::Y * 4.;
        app.update();
        assert!(
            positions(app.world().resource::<Assets<Mesh>>().get(id).unwrap())
                .iter()
                .any(|p| p[1] == 4.)
        );
        for enabled in [false, true] {
            app.world_mut()
                .resource_mut::<DebugSettings>()
                .show_distance_indicator = enabled;
            app.update();
            let (current, visibility, mesh) = overlay.single(app.world()).unwrap();
            assert_eq!(current, entity);
            assert_eq!(mesh.0.id(), id);
            assert_eq!(
                *visibility,
                if enabled {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                }
            );
            assert_eq!(app.world().resource::<Assets<Mesh>>().len(), 1);
            assert_eq!(
                app.world().resource::<Assets<DistanceFillMaterial>>().len(),
                1
            );
        }
        app.world_mut()
            .resource_mut::<ExplorerScene>()
            .image_points
            .clear();
        app.update();
        assert_eq!(*overlay.single(app.world()).unwrap().1, Visibility::Hidden);
    }
}
