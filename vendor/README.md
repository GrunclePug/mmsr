# Naga backport

Bevy 0.18 and wgpu 27 resolve Naga 27. The published 27.0.0 and 27.0.3
crates and the [upstream wgpu 27 branch](https://github.com/gfx-rs/wgpu/blob/af91efa93da2af9366b252ed7b9a089175f4874e/naga/src/back/spv/helpers.rs)
still emit the invalid semantics. The upstream fix landed on a trunk
revision with other compiler changes. The workspace path patch keeps the
backport on the published Naga 27.0.3 source and ships with the standalone
viewer.

The `naga/` directory contains the build sources, README, and licenses from
the published [Naga 27.0.3 crate](https://crates.io/crates/naga/27.0.3).
The crate SHA-256 is
`066cf25f0e8b11ee0df221219010f213ad429855f57c494f995590c861a9a7d8`.

`src/back/spv/helpers.rs` carries the relaxed storage and workgroup atomic
semantics fix from [wgpu PR #8391](https://github.com/gfx-rs/wgpu/pull/8391).
The backport preserves all Naga 27.0.3 address-space scopes. Vulkan validation
rejects storage-class memory semantics bits with relaxed ordering.
The six inverse polyfills under `src/back/wgsl/polyfill/inverse/` also have
whitespace-only edits for repository hygiene checks.

To compare the local copy with the published sources, run from the viewer
workspace root.

```sh
scratch=$(mktemp -d)
curl -fL https://static.crates.io/crates/naga/naga-27.0.3.crate \
    -o "$scratch/naga.crate"
printf '%s  %s\n' \
    066cf25f0e8b11ee0df221219010f213ad429855f57c494f995590c861a9a7d8 \
    "$scratch/naga.crate" | sha256sum -c -
mkdir "$scratch/upstream"
tar xf "$scratch/naga.crate" -C "$scratch/upstream" --strip-components=1 \
    naga-27.0.3/Cargo.toml naga-27.0.3/LICENSE.APACHE naga-27.0.3/LICENSE.MIT \
    naga-27.0.3/README.md naga-27.0.3/build.rs naga-27.0.3/src
git diff --no-index "$scratch/upstream" vendor/naga
```

The source comparison should show the single helper patch and the polyfill
whitespace edits.

Remove the workspace patch and this copy when the Bevy/wgpu dependency stack
uses a released Naga with the atomic fix.
