//! Ergonomic 3D Surface A scene primitive helpers.

use std::collections::BTreeSet;

use crate::scene::{
    self, BoxFramePrim, LabelPrim, MarkerPrim, PolylinePrim, PrimTransform, QuadPrim,
    ScenePrimitive,
};
use crate::types::{
    BillboardMode, ColorRgba, CoordSpace, MarkerShape, PrimId, Quat, SurfaceId, UiTone, Vec2, Vec3,
};

pub const fn vec2(x: f32, y: f32) -> Vec2 {
    Vec2 { x, y }
}

pub const fn vec3(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3 { x, y, z }
}

pub const fn quat_identity() -> Quat {
    Quat {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    }
}

pub const fn color_rgba(r: f32, g: f32, b: f32, a: f32) -> ColorRgba {
    ColorRgba { r, g, b, a }
}

pub const fn transform_cube(translation: Vec3) -> PrimTransform {
    PrimTransform {
        space: CoordSpace::Cube,
        translation,
        rotation: quat_identity(),
        scale: vec3(1.0, 1.0, 1.0),
        billboard: BillboardMode::Fixed,
    }
}

pub const fn transform_world(translation: Vec3) -> PrimTransform {
    PrimTransform {
        space: CoordSpace::World,
        translation,
        rotation: quat_identity(),
        scale: vec3(1.0, 1.0, 1.0),
        billboard: BillboardMode::Fixed,
    }
}

/// One retained 3D primitive specification ready to sync to the viewer host.
#[derive(Debug, Clone)]
pub struct ScenePrimEntry {
    pub id: PrimId,
    pub transform: PrimTransform,
    pub prim: ScenePrimitive,
    pub visible: bool,
}

/// Retained Surface A 3D primitive batch builder.
#[derive(Debug, Default)]
pub struct SceneBuilder {
    prims: Vec<ScenePrimEntry>,
}

impl SceneBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn prims(&self) -> &[ScenePrimEntry] {
        &self.prims
    }

    pub fn into_prims(self) -> Vec<ScenePrimEntry> {
        self.prims
    }

    pub fn push(
        &mut self,
        id: PrimId,
        transform: PrimTransform,
        prim: ScenePrimitive,
        visible: bool,
    ) -> &mut Self {
        self.prims.push(ScenePrimEntry {
            id,
            transform,
            prim,
            visible,
        });
        self
    }

    #[allow(clippy::too_many_arguments)]
    pub fn box_frame(
        &mut self,
        id: PrimId,
        transform: PrimTransform,
        half_extents: Vec3,
        color: ColorRgba,
        fill_alpha: f32,
        line_thickness: f32,
        interactive: bool,
    ) -> &mut Self {
        self.push(
            id,
            transform,
            ScenePrimitive::BoxFrame(BoxFramePrim {
                half_extents,
                color,
                fill_alpha,
                line_thickness,
                interactive,
            }),
            true,
        )
    }

    pub fn polyline(
        &mut self,
        id: PrimId,
        transform: PrimTransform,
        points: Vec<Vec3>,
        thickness: f32,
        color: ColorRgba,
        closed: bool,
    ) -> &mut Self {
        self.push(
            id,
            transform,
            ScenePrimitive::Polyline(PolylinePrim {
                points,
                thickness,
                color,
                closed,
            }),
            true,
        )
    }

    pub fn marker(
        &mut self,
        id: PrimId,
        transform: PrimTransform,
        shape: MarkerShape,
        radius: f32,
        color: ColorRgba,
        interactive: bool,
    ) -> &mut Self {
        self.push(
            id,
            transform,
            ScenePrimitive::Marker(MarkerPrim {
                shape,
                radius,
                color,
                interactive,
            }),
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn label(
        &mut self,
        id: PrimId,
        transform: PrimTransform,
        text: impl Into<String>,
        badge: Option<String>,
        tone: UiTone,
        height_cubes: f32,
        interactive: bool,
    ) -> &mut Self {
        self.push(
            id,
            transform,
            ScenePrimitive::Label(LabelPrim {
                text: text.into(),
                badge,
                tone,
                height_cubes,
                interactive,
            }),
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quad(
        &mut self,
        id: PrimId,
        transform: PrimTransform,
        size: Vec2,
        color: ColorRgba,
        surface: Option<SurfaceId>,
        double_sided: bool,
        unlit: bool,
        interactive: bool,
        draggable: bool,
    ) -> &mut Self {
        self.push(
            id,
            transform,
            ScenePrimitive::Quad(QuadPrim {
                size,
                color,
                surface,
                double_sided,
                unlit,
                interactive,
                draggable,
            }),
            true,
        )
    }

    /// Upserts all primitives onto the viewer host 3D scene.
    pub fn apply_to_host(&self) -> Result<(), String> {
        for entry in &self.prims {
            scene::upsert_prim(entry.id, entry.transform, &entry.prim, entry.visible)?;
        }
        Ok(())
    }

    /// Removes stale primitive IDs, upserts active ones, and updates `previous_ids`
    /// incrementally so partial host errors never drift tracked IDs.
    pub fn sync_to_host(&self, previous_ids: &mut BTreeSet<PrimId>) -> Result<(), String> {
        let current_ids: BTreeSet<PrimId> = self.prims.iter().map(|p| p.id).collect();
        let stale: Vec<PrimId> = previous_ids.difference(&current_ids).copied().collect();
        for stale_id in stale {
            scene::remove_prim(stale_id);
            previous_ids.remove(&stale_id);
        }
        for entry in &self.prims {
            scene::upsert_prim(entry.id, entry.transform, &entry.prim, entry.visible)?;
            previous_ids.insert(entry.id);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_cube_and_world_primitives_with_unit_identity_quaternions() {
        let mut scene = SceneBuilder::new();
        scene
            .box_frame(
                1,
                transform_cube(vec3(0.0, 0.0, 0.0)),
                vec3(2.0, 1.5, 2.0),
                color_rgba(0.2, 0.8, 1.0, 0.9),
                0.05,
                0.03,
                false,
            )
            .polyline(
                2,
                transform_cube(vec3(0.0, 0.0, 0.0)),
                vec![vec3(0.0, 0.0, 0.0), vec3(1.0, 0.5, 1.0)],
                0.02,
                color_rgba(1.0, 0.7, 0.2, 0.85),
                false,
            )
            .marker(
                3,
                transform_cube(vec3(1.0, 0.5, 1.0)),
                MarkerShape::Diamond,
                0.15,
                color_rgba(1.0, 0.3, 0.3, 1.0),
                true,
            )
            .quad(
                4,
                PrimTransform {
                    billboard: BillboardMode::FaceCameraY,
                    ..transform_world(vec3(0.0, 2.0, 0.0))
                },
                vec2(1.2, 1.2),
                color_rgba(1.0, 1.0, 1.0, 1.0),
                Some(1),
                true,
                true,
                true,
                false,
            );

        let prims = scene.into_prims();
        assert_eq!(prims.len(), 4);
        assert_eq!(prims[0].transform.space, CoordSpace::Cube);
        assert_eq!(prims[3].transform.space, CoordSpace::World);
        assert_eq!(prims[3].transform.billboard, BillboardMode::FaceCameraY);
        for p in &prims {
            let q = p.transform.rotation;
            let norm = (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w).sqrt();
            assert!((norm - 1.0).abs() < 1e-6);
        }
    }
}
