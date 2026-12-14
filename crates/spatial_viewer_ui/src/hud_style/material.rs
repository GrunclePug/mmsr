//! Keeps each styled node's UI material in step with its spec component,
//! its layout size, the window scale factor, its interaction state and the
//! theme.
//!
//! # Ownership
//!
//! The sync owns only what it creates. The first time it sees a spec on a
//! node without a `MaterialNode` of the spec's material, it adds one and
//! records the handle in [`HudMaterialOwner`]. It updates that handle in
//! place afterwards, and removes the `MaterialNode` (and the box shadow it
//! added, if any) when the spec component goes away. A `MaterialNode` the
//! app attached itself is never written or removed.

use std::marker::PhantomData;

use bevy::prelude::*;
use bevy::ui_render::prelude::{MaterialNode, UiMaterial};
use spatial_theme::Theme;

use super::interaction::HudInteraction;
use super::theme::HudTheme;

/// Size and scale factor of the node a material draws.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NodeMetrics {
    /// Node size in logical pixels.
    pub size: Vec2,
    /// Physical pixels per logical pixel.
    pub scale: f32,
}

impl NodeMetrics {
    /// Metrics of a laid-out node.
    pub fn of(node: &ComputedNode) -> Self {
        let inverse = node.inverse_scale_factor();
        let scale = if inverse > 0.0 { inverse.recip() } else { 1.0 };
        Self {
            size: node.size() * inverse,
            scale,
        }
    }
}

/// A component describing a themed UI node that one material draws.
pub trait HudMaterialSpec: Component {
    /// Material the spec renders with.
    type Material: UiMaterial + PartialEq;

    /// Material for this spec under `theme`, for a node with `node` metrics
    /// in the momentary interaction `state`.
    fn material(&self, theme: &Theme, node: NodeMetrics, state: HudInteraction) -> Self::Material;

    /// Shadows and glows the node casts. Specs that return `Some` own the
    /// node's [`BoxShadow`]; the default leaves it to the app.
    fn box_shadow(&self, _theme: &Theme, _state: HudInteraction) -> Option<BoxShadow> {
        None
    }

    /// Corner radii for the node's own `border_radius`, so Bevy's shadows,
    /// outlines and hit tests follow the silhouette. Specs that return
    /// `Some` own the field; the default leaves it to the app.
    fn border_radius(&self, _theme: &Theme) -> Option<BorderRadius> {
        None
    }
}

/// The material and shadow the sync created for spec `S` on this node.
#[derive(Component, Debug)]
pub struct HudMaterialOwner<S: HudMaterialSpec> {
    material: AssetId<S::Material>,
    shadow: Option<BoxShadow>,
    spec: PhantomData<fn() -> S>,
}

impl<S: HudMaterialSpec> HudMaterialOwner<S> {
    /// The material asset the sync created.
    pub fn material(&self) -> AssetId<S::Material> {
        self.material
    }

    /// Update the shadow snapshot owned by the sync, when a companion system
    /// (such as lamp animation) modulates the owned shadow.
    pub(super) fn set_shadow(&mut self, shadow: Option<BoxShadow>) {
        self.shadow = shadow;
    }
}

/// A styled node: its spec, layout, interaction, material and ownership.
type StyledNode<S> = (
    Entity,
    Ref<'static, S>,
    Ref<'static, ComputedNode>,
    Option<Ref<'static, HudInteraction>>,
    Option<&'static MaterialNode<<S as HudMaterialSpec>::Material>>,
    Option<&'static HudMaterialOwner<S>>,
    Option<&'static BoxShadow>,
);

/// Create or update the material of every spec whose inputs changed.
///
/// Runs after layout so a node's first material already has its size, and
/// before Bevy turns queued asset changes into events, so the renderer sees
/// a new or changed material in the frame that caused it. Writes an asset
/// only when its parameters differ.
pub fn sync_hud_materials<S: HudMaterialSpec>(
    mut commands: Commands,
    theme: Res<HudTheme>,
    mut materials: ResMut<Assets<S::Material>>,
    nodes: Query<StyledNode<S>>,
) {
    let theme_changed = theme.is_changed();
    for (entity, spec, node, state, handle, owner, shadow) in &nodes {
        let state_changed = state.as_ref().is_some_and(DetectChanges::is_changed);
        let stale = theme_changed || spec.is_changed() || node.is_changed() || state_changed;
        let owned = match (handle, owner) {
            (Some(handle), Some(owner)) => handle.id() == owner.material,
            (Some(_), None) => false,
            (None, _) => true,
        };
        if !owned || (!stale && handle.is_some()) {
            continue;
        }
        let state = state.map_or_else(HudInteraction::default, |state| *state);
        let material = spec.material(&theme, NodeMetrics::of(&node), state);
        let mut entity = commands.entity(entity);
        let material_id = match handle.map(|handle| handle.id()) {
            Some(id) => {
                update_material(&mut materials, id, material);
                id
            }
            None => {
                let handle = materials.add(material);
                let id = handle.id();
                entity.insert(MaterialNode(handle));
                id
            }
        };
        let previous = owner.and_then(|owner| owner.shadow.as_ref());
        let owned_shadow = if previous == shadow {
            let next = spec.box_shadow(&theme, state);
            if next.as_ref() != shadow {
                if let Some(shadow) = &next {
                    entity.insert(shadow.clone());
                } else {
                    entity.remove::<BoxShadow>();
                }
            }
            next
        } else {
            previous.cloned()
        };
        if owner.is_none_or(|owner| owner.material != material_id || owner.shadow != owned_shadow) {
            entity.insert(HudMaterialOwner::<S> {
                material: material_id,
                shadow: owned_shadow,
                spec: PhantomData,
            });
        }
    }
}

/// Replace the asset's parameters if they differ. Only `get_mut` marks the
/// asset changed, so it is taken once the parameters are known to differ.
fn update_material<M: UiMaterial + PartialEq>(
    materials: &mut Assets<M>,
    id: AssetId<M>,
    material: M,
) {
    if materials.get(id).is_some_and(|old| *old == material) {
        return;
    }
    if let Some(old) = materials.get_mut(id) {
        *old = material;
    }
}

/// A node that lost its spec: its material, if any, and what the sync owns.
type ReleasedNode<S> = (
    Option<&'static MaterialNode<<S as HudMaterialSpec>::Material>>,
    &'static HudMaterialOwner<S>,
    Option<&'static BoxShadow>,
);

/// Remove what the sync created when a node loses its spec `S`. Runs before
/// [`sync_hud_materials`], so a spec swapped for another in one frame
/// leaves only the new spec's material.
pub fn release_hud_materials<S: HudMaterialSpec>(
    mut commands: Commands,
    mut removed: RemovedComponents<S>,
    nodes: Query<ReleasedNode<S>, Without<S>>,
) {
    for entity in removed.read() {
        let Ok((handle, owner, shadow)) = nodes.get(entity) else {
            continue;
        };
        let mut entity = commands.entity(entity);
        entity.remove::<HudMaterialOwner<S>>();
        if handle.is_some_and(|handle| handle.id() == owner.material) {
            entity.remove::<MaterialNode<S::Material>>();
        }
        if shadow.is_some() && owner.shadow.as_ref() == shadow {
            entity.remove::<BoxShadow>();
        }
    }
}

/// Give each spec's node the corner radii its silhouette needs. Runs before
/// layout, which resolves them, and writes only when they differ.
pub fn sync_hud_corners<S: HudMaterialSpec>(
    theme: Res<HudTheme>,
    mut nodes: Query<(Ref<S>, &mut Node)>,
) {
    let theme_changed = theme.is_changed();
    for (spec, mut node) in &mut nodes {
        if !theme_changed && !spec.is_changed() {
            continue;
        }
        if let Some(radius) = spec.border_radius(&theme) {
            if node.border_radius != radius {
                node.border_radius = radius;
            }
        }
    }
}
