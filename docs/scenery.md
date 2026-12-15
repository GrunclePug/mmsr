# Scenery

Open **Pause → Scenery**, choose **Sunset**, then **Horizon**. The camera
flies down to the water and looks across the collection toward the sun.
Try **Overlook** to see the same pictures from above. **Return** takes you
back to where you started, even after several changes of view.

With **Terrain** on, try **Lagoon → Horizon** or **Alpine → Horizon** for
a daylight view across the sunlit peaks. **Horizon** uses the current sun
angle each time you press it. Changing the light leaves the camera in place.

Scenery starts off. The full controls live in the viewer. To keep a small
panel of presets, tools and camera buttons on screen while flying, enable
**Scenery** in **Pause → Plugins**, then confirm the permissions.
Disabling the panel keeps the scene.
Choose **Off** to remove it and put the pictures back.

## Choose a background

| Option | What you see |
| --- | --- |
| Sky | Clouds, an adjustable sun and stars after dark |
| Panorama | A 360° equirectangular picture that turns with the camera. Use a 2∶1 photo and adjust **Rotation** to line up the horizon. |
| Image | A stationary picture, cropped to fill the window without stretching |

Switching from Sky or Off to a picture turns off terrain, water and physics.
You can turn each one back on over a photograph. Switching between Image
and Panorama keeps the same file. The viewer loads it locally in the
background. A failed choice keeps the last good picture, or shows the sky if
there isn't one. The texture is scaled to fit the GPU, at most 8192 pixels
on a side and about 33.5 megapixels in total.

The four presets also set lighting and physics. **Lagoon** has a turquoise
lake and Earth gravity. **Sunset** lowers the sun and softens the waves.
**Alpine** replaces the lake with a dry valley. **Midnight** uses cold
moonlight and Moon gravity. Applying a preset keeps your last photo,
panorama rotation and Solari preference.

## Light, water and motion

Choose **Sky**, **Sun**, **Shadow** or **Sea** above the RGB sliders. The
swatches and hex readout show the result. Azimuth moves the sun around
the horizon. Elevation changes the length of the shadows. The sky and sun
controls light the landscape while photos and videos retain their own
colors. A photographic background supplies its own sky pixels.

The water reflects the scene in a second camera at up to half resolution
and 960 pixels wide. The wave heights used to float pictures follow the
same swells and impact rings as the visible surface. **Tide** raises or
lowers that surface in billboard widths. Lowering it far enough exposes
the lake bed.

**Physics** releases full-size pictures from their layout positions.
Positive gravity pulls down, zero allows free vertical drift and negative
gravity lifts pictures toward a ceiling. Try 1.62 for the Moon or 9.81 for
Earth. Underwater drag and buoyancy settle the pictures with their lower
edges submerged. A light horizontal spring keeps each picture near its
original area. With water, downward gravity and collisions on, a vertical
wall spreads its rows across the lake so they can all float. **Collisions**
uses upright cylinders sized to each picture,
so turning the camera to face a new direction does not shove its neighbors.
The ground follows the same triangles as the rendered terrain.

The mountain range grows with the collection. Runoff cuts gullies into the
slopes, snow collects on sheltered faces and conifers grow in stands below
the tree line. The same landscape appears in the lake. Distance haze picks
up the sky, sun and shadow colors without tinting the pictures.

## Tools

Right-click a picture to act on it directly. Panel tools act on the
selection. With nothing selected, they prefer the nearest picture in view,
then the nearest in the scene. **Douse** clears all fires in that case.

| Tool | Effect |
| --- | --- |
| Ignite | Animate flames, light and sparks on the picture. Media files and textures stay intact. |
| Douse | Extinguish the fire. |
| Toss | Throw the picture up and away from the camera. Requires physics. |
| Ripple | Send a ring across the water at the picture's position. |
| Restore | Clear fires and ripples, stop physics and put pictures back while keeping the background. |

Movement and fire are temporary. They never change a saved arrangement.
Restore before dragging pictures into new layout positions. Image Morph
and Gaussian splats take over placement while active, suspending physics
and clearing fires. The simulation tracks up to 2,048 nearby pictures and
prioritizes selected and directly targeted items. Other items remain in
the layout. Up to 32 pictures can burn at once, with four local lights
and eight concurrent ripple rings.

## Launch options

Add any of these examples to the viewer command in the
[quick start](../README.md#quick-start).

```sh
--scenery sunset
--scenery alpine --gravity 1.62
--scenery midnight --gravity -3
--scenery sky
--panorama "/pictures/coast-360.jpg"
--background-image "/pictures/studio.png"
--scenery off
```

`--scenery sky` starts with just the sky. `--gravity` accepts -20 through
40 in world units per second squared and enables physics. If the saved
scene is off, `--gravity` or `--solari` alone starts Lagoon. Launch options
apply to the session. Editing scenery in the viewer saves the resulting
settings locally, including a chosen file path. The optional
[panel](viewer_plugins.md#changing-the-scenery-spatialviewerscenery)
cannot read the path or the picture.

## Solari and DLSS

The default build uses raster lighting and shadow maps. Build with
`cargo build --release -p spatial_viewer --features solari` to enable
Bevy Solari without the NVIDIA SDK. With a Vulkan device that supports
the required ray queries, select **Solari ray-traced lighting** or pass
`--solari`. Keep **Terrain** and **Cast shadows** on in billboard mode.
The lighting status shows when the viewer falls back to raster lighting.

Solari calculates direct and indirect illumination on the terrain and
trees. A two-pass filter smooths the lighting on those surfaces when
Ray Reconstruction is inactive. Up to 256 nearby loaded pictures contribute to ray-traced lighting
and occlusion. Burning pictures are emissive. Water uses a planar
reflection and shadow maps. The viewer falls back to raster lighting
if the resident material textures approach Solari's binding limit.

For NVIDIA reconstruction, follow the [DLSS build instructions](../DLSS.md#building).
The `dlss` feature includes `solari`. On a supported GPU, choose a quality
level and **Ray Reconstruction** in the **DLSS** tray, or launch with
`--scenery sunset --solari --dlss quality --dlss-feature rr`. The status
reports the working model and resolution. The tray shares its settings
with **Experimental**. The [guide buffers](../DLSS.md#the-guide-buffers)
use deferred material data where available.

DLSS 5 Neural Rendering is not included. [NVIDIA reports that its SDK is
limited to development partners](https://forums.developer.nvidia.com/t/official-dlss-5-neural-rendering-plugin-access-for-unreal-engine-5-8-2/382731).
