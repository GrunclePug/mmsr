#!/usr/bin/env python3
"""Idempotent setup script for NVIDIA DLSS, Vulkan headers, and DLSS 5 Neural Rendering.

Installs everything under `<viewer>/.sdks/` (gitignored) so default Cargo builds
with Solari + DLSS (`cargo build`, `cargo test`) work with zero manual environment
configuration, and downloads + extracts the RTX 40/50-series patched DLSS 5
(build 310.8.0) weights and compiles the OpenDLSS-NR Vulkan compute engine.

Safe to re-run at any time: each step validates existing artifacts via version
markers / SHA-256 digests and skips already-installed components.

Modes:
  default       Install DLSS SDK v310.4.0, Vulkan headers + volk, Ada-patched
                DLSS 5 runtime binaries & extracted weights, and build the
                OpenDLSS-NR Vulkan runtime library + shaders + PTX kernels.
  --ci          Install only the build-time SDKs (DLSS SDK v310.4.0 + Vulkan
                headers) required by `cargo build` / `cargo clippy` / `cargo test`.
  --no-models   Skip downloading DLSS 5 runtime binaries / weights and building
                the DLSS 5 compute runtime.
  --force       Re-run extraction and engine compilation even if markers match.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

DLSS_SDK_REPO = "https://github.com/NVIDIA/DLSS.git"
DLSS_SDK_TAG = "v310.4.0"

VULKAN_HEADERS_REPO = "https://github.com/KhronosGroup/Vulkan-Headers.git"
VULKAN_HEADERS_TAG = "v1.4.365"

VOLK_REPO = "https://github.com/zeux/volk.git"
VOLK_TAG = "vulkan-sdk-1.4.363.0"

OPENDLSS_NR_REPO = "https://github.com/maanHimself/OpenDLSS-NR.git"
OPENDLSS_NR_COMMIT = "9d08f4184bbcb9d858e2fb7a7834ec0837a9d2f1"

# Patched RTX 40/50-series (Ada/Blackwell) DLSS 5 (310.8.0) runtime binaries pinned to
# an immutable revision and verified by exact SHA-256 digest.
DLSS5_HF_REV = "93ca8dc71342592e6d17546da7d59ff3d3c63864"
DLSS5_HF_BASE = f"https://huggingface.co/Bandukids/DLSS-Runtimes/resolve/{DLSS5_HF_REV}"
DLSS5_RUNTIME_FILES = (
    # Tuples of filename, required flag, and expected SHA-256 digest.
    (
        "nvngx_dlssnr.dll",
        True,
        "8270b350cd82de5ce89806872cdd6b6a9249b80836b91bbeb3573470744cc206",
    ),  # Required: holds WEIGHTS_HT (DLSS 5 build 310.8.0, Ada patched)
    (
        "nvngx_dlss.dll",
        False,
        "c85f971ce023c9f3492fc7455f0b01a24ba18ea39636407a846902c4360b0b7e",
    ),  # Optional Windows patched SR runtime
    (
        "nvngx_dlssg.dll",
        False,
        "5d5cbf14d2727d47f93fd10bf77bd91708ae122482a6f86fd564971641ebd47b",
    ),  # Optional Windows patched FG runtime
)

WEIGHTS_RESOURCE_NAME = "WEIGHTS_HT"
RECORD_RE = re.compile(r"block(\d+)\.layer(\d+)\.(\w+)")


def log(msg: str) -> None:
    print(f"[setup-sdks] {msg}", flush=True)


def run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    log(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, expected_sha256: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"Downloading {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "spatial-viewer-sdk-setup/1.0"})
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            written = 0
            last_pct = -1
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                digest.update(chunk)
                written += len(chunk)
                if total > 0:
                    pct = (written * 100) // total
                    if pct >= last_pct + 10:
                        last_pct = pct
                        log(f"  {dest.name}: {pct}% ({written // (1 << 20)}/{total // (1 << 20)} MiB)")
        got = digest.hexdigest()
        if expected_sha256 and got != expected_sha256:
            raise RuntimeError(f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {got}")
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def git_checkout_pinned(repo: str, dest: Path, commit: str) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "init", str(dest)])
    run(["git", "-C", str(dest), "remote", "add", "origin", repo])
    run(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", commit])
    run(["git", "-C", str(dest), "checkout", "--detach", "FETCH_HEAD"])
    actual = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
    if actual != commit:
        raise RuntimeError(f"Pinned commit mismatch for {repo}: expected {commit}, got {actual}")


def git_shallow_clone(repo: str, dest: Path, tag: str | None = None) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--depth", "1"]
    if tag:
        cmd.extend(["--branch", tag])
    cmd.extend([repo, str(dest)])
    run(cmd)


def is_valid_dlss_sdk(root: Path) -> bool:
    header = root / "include" / "nvsdk_ngx_helpers_dlssd_vk.h"
    if not header.is_file():
        return False
    if platform.system() == "Windows":
        return (root / "lib" / "Windows_x86_64" / "x64" / "nvsdk_ngx_d.lib").is_file()
    return (root / "lib" / "Linux_x86_64" / "libnvsdk_ngx.a").is_file()


def is_exact_dlss_sdk_tag(root: Path, expected_tag: str) -> bool:
    if not is_valid_dlss_sdk(root) or not (root / ".git").exists():
        return False
    try:
        tags = subprocess.check_output(
            ["git", "-C", str(root), "tag", "--points-at", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()
    except Exception:
        return False
    return expected_tag in {t.strip() for t in tags}


def install_dlss_sdk(viewer_root: Path, sdk_root: Path, force: bool) -> Path:
    _ = viewer_root
    dest = sdk_root / "dlss"
    marker = dest / f".installed_{DLSS_SDK_TAG}"
    if not force and marker.is_file() and is_valid_dlss_sdk(dest):
        log(f"NVIDIA DLSS SDK {DLSS_SDK_TAG} already installed at {dest}")
        return dest

    # Reuse an existing $DLSS_SDK checkout only when its git tag matches DLSS_SDK_TAG.
    env_sdk = os.environ.get("DLSS_SDK")
    if env_sdk:
        cand = Path(env_sdk).resolve()
        if cand != dest.resolve() and is_exact_dlss_sdk_tag(cand, DLSS_SDK_TAG):
            log(f"Copying verified NVIDIA DLSS SDK {DLSS_SDK_TAG} from {cand} -> {dest}")
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(cand, dest, symlinks=True)
            marker.write_text(f"{DLSS_SDK_TAG}\n", encoding="utf-8")
            return dest

    log(f"Installing NVIDIA DLSS SDK {DLSS_SDK_TAG} into {dest}")
    git_shallow_clone(DLSS_SDK_REPO, dest, tag=DLSS_SDK_TAG)
    if not is_valid_dlss_sdk(dest):
        raise RuntimeError(f"Cloned DLSS SDK at {dest} is missing required headers or libs")
    marker.write_text(f"{DLSS_SDK_TAG}\n", encoding="utf-8")
    return dest


def install_vulkan_headers(sdk_root: Path, force: bool) -> tuple[Path, Path]:
    vk_root = sdk_root / "vulkan"
    inc_dir = vk_root / ("Include" if platform.system() == "Windows" else "include")
    volk_dir = vk_root / "volk"
    vk_marker = vk_root / f".installed_{VULKAN_HEADERS_TAG}"

    if not force and vk_marker.is_file() and (inc_dir / "vulkan" / "vulkan.h").is_file():
        log(f"Vulkan headers ({VULKAN_HEADERS_TAG}) already installed at {vk_root}")
    else:
        hdr_repo = vk_root / "_headers_src"
        log(f"Installing Khronos Vulkan-Headers {VULKAN_HEADERS_TAG} into {vk_root}")
        git_shallow_clone(VULKAN_HEADERS_REPO, hdr_repo, tag=VULKAN_HEADERS_TAG)
        src_include = hdr_repo / "include"
        if inc_dir.exists():
            shutil.rmtree(inc_dir)
        shutil.copytree(src_include, inc_dir)
        # On Unix keep both lowercase `include` and symlink/copy if needed; on
        # Windows `Include` is used by dlss_wgpu's build.rs.
        shutil.rmtree(hdr_repo, ignore_errors=True)
        vk_marker.write_text(f"{VULKAN_HEADERS_TAG}\n", encoding="utf-8")

    volk_marker = volk_dir / f".installed_{VOLK_TAG}"
    if not force and volk_marker.is_file() and (volk_dir / "volk.c").is_file():
        log(f"volk ({VOLK_TAG}) already installed at {volk_dir}")
    else:
        log(f"Installing volk {VOLK_TAG} into {volk_dir}")
        git_shallow_clone(VOLK_REPO, volk_dir, tag=VOLK_TAG)
        volk_marker.write_text(f"{VOLK_TAG}\n", encoding="utf-8")

    return vk_root, volk_dir


# ---------------------------------------------------------------------------
# Pure-stdlib PE resource extractor: nvngx_dlssnr.dll -> OpenDLSS-NR manifest
# ---------------------------------------------------------------------------


def _pe_sections(image: mmap.mmap) -> tuple[list[tuple[int, int, int]], tuple[int, int]]:
    if image[:2] != b"MZ":
        raise ValueError("Not a Windows PE file (missing MZ header)")
    (pe_offset,) = struct.unpack_from("<I", image, 0x3C)
    if image[pe_offset : pe_offset + 4] != b"PE\0\0":
        raise ValueError("Not a Windows PE file (missing PE signature)")
    (section_count,) = struct.unpack_from("<H", image, pe_offset + 6)
    (optional_size,) = struct.unpack_from("<H", image, pe_offset + 20)
    optional = pe_offset + 24
    (magic,) = struct.unpack_from("<H", image, optional)
    if magic != 0x20B:
        raise ValueError("Expected a 64-bit PE32+ library")
    resource_rva, resource_size = struct.unpack_from("<II", image, optional + 128)
    table = optional + optional_size
    sections: list[tuple[int, int, int]] = []
    for i in range(section_count):
        _, _, rva, size, offset = struct.unpack_from("<8sIIII", image, table + 40 * i)
        sections.append((rva, offset, size))
    return sections, (resource_rva, resource_size)


def _find_pe_resource(image: mmap.mmap, resource_name: str) -> tuple[int, int]:
    sections, (resource_rva, resource_size) = _pe_sections(image)
    if not resource_rva:
        raise ValueError(f"PE library has no resource table ({resource_name} missing)")

    def rva_to_offset(rva: int, size: int) -> int:
        for start, offset, available in sections:
            if start <= rva and rva + size <= start + available:
                return offset + rva - start
        raise ValueError(f"Resource RVA {rva:#x} is outside PE sections")

    root = rva_to_offset(resource_rva, resource_size)

    def walk(directory: int, path: tuple[str, ...], depth: int):
        if depth > 6:
            raise ValueError("PE resource tree too deep")
        named, numbered = struct.unpack_from("<HH", image, root + directory + 12)
        for i in range(named + numbered):
            name, target = struct.unpack_from("<II", image, root + directory + 16 + 8 * i)
            if name & 0x80000000:
                at = root + (name & 0x7FFFFFFF)
                (length,) = struct.unpack_from("<H", image, at)
                label = image[at + 2 : at + 2 + 2 * length].decode("utf-16le")
            else:
                label = str(name)
            if target & 0x80000000:
                yield from walk(target & 0x7FFFFFFF, (*path, label), depth + 1)
            else:
                rva, size = struct.unpack_from("<II", image, root + target)
                yield (*path, label), rva, size

    for path, rva, size in walk(0, (), 0):
        if resource_name in path:
            return rva_to_offset(rva, size), size
    raise ValueError(f"Resource {resource_name!r} not found in PE library")


def extract_dlss5_model(dll_path: Path, model_dir: Path, force: bool) -> Path:
    manifest_path = model_dir / "manifest.json"
    stage_path = model_dir / "model" / "weights.bin"
    marker = model_dir / ".extracted_sha256"

    dll_hash = sha256_file(dll_path)
    if (
        not force
        and marker.is_file()
        and marker.read_text(encoding="utf-8").strip() == dll_hash
        and manifest_path.is_file()
        and stage_path.is_file()
    ):
        log(f"DLSS 5 model already extracted at {model_dir}")
        return model_dir

    log(f"Extracting DLSS 5 weights ({WEIGHTS_RESOURCE_NAME}) from {dll_path} -> {model_dir}")
    (model_dir / "model").mkdir(parents=True, exist_ok=True)
    tensors: list[dict[str, object]] = []
    stage_bytes = bytearray()
    max_block = -1

    with dll_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as image:
        offset, size = _find_pe_resource(image, WEIGHTS_RESOURCE_NAME)
        (total,) = struct.unpack_from("<Q", image, offset)
        if total != size:
            raise ValueError(f"WEIGHTS_HT header declares {total} bytes but resource is {size}")
        pos = offset + 8
        end = offset + size
        while pos < end:
            (name_len,) = struct.unpack_from("<Q", image, pos)
            if not 0 < name_len <= 4096:
                raise ValueError(f"Corrupt record name length: {name_len}")
            name = bytes(image[pos + 8 : pos + 8 + name_len]).decode("utf-8")
            pos += 8 + name_len
            (body_len,) = struct.unpack_from("<Q", image, pos)
            pos += 8
            inner_len, payload_len, device = struct.unpack_from("<QQI", image, pos)
            if inner_len != body_len or device not in (0, 1) or not 0 < payload_len <= body_len:
                raise ValueError(f"Corrupt record header for {name!r}")
            match = RECORD_RE.fullmatch(name)
            if match:
                block = int(match.group(1))
                layer = int(match.group(2))
                parameter = match.group(3)
                max_block = max(max_block, block)
                # Keep 16-byte alignment between packed tensors inside the stage blob.
                while len(stage_bytes) & 15:
                    stage_bytes.append(0)
                stage_offset = len(stage_bytes)
                stage_bytes.extend(image[pos + 20 : pos + 20 + payload_len])
                tensors.append(
                    {
                        "name": name,
                        "block": block,
                        "layer": layer,
                        "parameter": parameter,
                        "stage": "weights",
                        "stageOffset": stage_offset,
                        "byteLength": payload_len,
                    }
                )
            pos += body_len
        if pos != end:
            raise ValueError("Weight records did not terminate cleanly at resource boundary")

    block_count = max_block + 1
    if block_count != 71:
        raise ValueError(f"Expected 71-block DLSS 5 (310.8.0) network, found {block_count} blocks")

    stage_sha256 = hashlib.sha256(stage_bytes).hexdigest()
    stage_path.write_bytes(stage_bytes)
    manifest = {
        "format": "open-dlss-nr-v1",
        "sourceDllSha256": dll_hash,
        "totals": {
            "blockCount": block_count,
            "tensorCount": len(tensors),
            "packedByteLength": len(stage_bytes),
        },
        "stages": [
            {
                "id": "weights",
                "file": "weights.bin",
                "packedByteLength": len(stage_bytes),
                "sha256": stage_sha256,
            }
        ],
        "tensors": tensors,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    marker.write_text(dll_hash + "\n", encoding="utf-8")
    log(
        f"Extracted {len(tensors)} tensors ({block_count} blocks, "
        f"{len(stage_bytes) / (1 << 20):.1f} MiB) to {model_dir}"
    )
    return model_dir


def download_dlss5_runtimes(sdk_root: Path, force: bool) -> Path:
    runtimes_dir = sdk_root / "dlss5" / "runtimes"
    runtimes_dir.mkdir(parents=True, exist_ok=True)
    for filename, required, expected_sha256 in DLSS5_RUNTIME_FILES:
        dest = runtimes_dir / filename
        if not force and dest.is_file():
            actual = sha256_file(dest)
            if actual == expected_sha256:
                log(
                    f"Patched DLSS 5 runtime {filename} verified ({dest.stat().st_size // (1 << 20)} MiB, "
                    f"sha256 {actual[:12]}...)"
                )
                continue
            log(f"Existing {filename} failed SHA-256 check ({actual[:12]}...), re-downloading")
            dest.unlink(missing_ok=True)
        url = f"{DLSS5_HF_BASE}/{filename}"
        try:
            download_file(url, dest, expected_sha256=expected_sha256)
        except Exception as exc:
            if required:
                raise RuntimeError(f"Failed to download required DLSS 5 runtime {filename}: {exc}") from exc
            log(f"Warning: optional runtime {filename} download failed: {exc}")
    return runtimes_dir / "nvngx_dlssnr.dll"


def find_glslang() -> str:
    for candidate in ("glslangValidator", "glslang"):
        found = shutil.which(candidate)
        if found:
            return found
    raise RuntimeError("glslangValidator (or glslang) is required to compile DLSS 5 Vulkan compute shaders")


def build_opendlss_nr_runtime(
    viewer_root: Path,
    sdk_root: Path,
    vk_root: Path,
    volk_dir: Path,
    force: bool,
) -> Path:
    engine_src = sdk_root / "dlss5" / "open-dlss-nr"
    runtime_dir = sdk_root / "dlss5" / "runtime"
    shaders_out = runtime_dir / "shaders"
    viewer_shaders_out = runtime_dir / "viewer_shaders"
    ptx_out = runtime_dir / "ptx"
    lib_name = "dlss5_nr.dll" if platform.system() == "Windows" else "libdlss5_nr.so"
    lib_out = runtime_dir / lib_name

    bridge_src = viewer_root / "crates" / "spatial_viewer" / "src" / "splat" / "dlss5" / "bridge.cpp"
    comp_src = viewer_root / "crates" / "spatial_viewer" / "src" / "splat" / "dlss5" / "nr_viewer_composite.comp"

    needs_checkout = not (engine_src / "src" / "nr_graph.cpp").is_file()
    if not needs_checkout:
        try:
            current_head = subprocess.check_output(
                ["git", "-C", str(engine_src), "rev-parse", "HEAD"], text=True
            ).strip()
            needs_checkout = current_head != OPENDLSS_NR_COMMIT
        except Exception:
            needs_checkout = True
    if needs_checkout:
        log(f"Checking out pinned OpenDLSS-NR ({OPENDLSS_NR_COMMIT[:12]}) into {engine_src}")
        git_checkout_pinned(OPENDLSS_NR_REPO, engine_src, OPENDLSS_NR_COMMIT)

    build_key_parts = [
        sha256_file(bridge_src),
        sha256_file(comp_src),
        subprocess.check_output(["git", "-C", str(engine_src), "rev-parse", "HEAD"], text=True).strip(),
    ]
    build_sig = hashlib.sha256(":".join(build_key_parts).encode()).hexdigest()
    build_marker = runtime_dir / ".built_sig"
    if (
        not force
        and build_marker.is_file()
        and build_marker.read_text(encoding="utf-8").strip() == build_sig
        and lib_out.is_file()
        and (shaders_out / "gemm_fp8.spv").is_file()
        and (viewer_shaders_out / "nr_viewer_composite.comp.spv").is_file()
        and any(ptx_out.glob("*.ptx"))
    ):
        log(f"OpenDLSS-NR runtime already built at {lib_out}")
        return runtime_dir

    glslang = find_glslang()
    shaders_out.mkdir(parents=True, exist_ok=True)
    viewer_shaders_out.mkdir(parents=True, exist_ok=True)
    ptx_out.mkdir(parents=True, exist_ok=True)

    # 1. Compile all OpenDLSS-NR compute shaders -> runtime/shaders/*.spv
    log("Compiling OpenDLSS-NR GLSL compute shaders...")
    for shader in sorted((engine_src / "shaders").glob("*.comp")):
        target = shaders_out / f"{shader.stem}.spv"
        if not force and target.is_file() and target.stat().st_size > 0:
            continue
        run(
            [
                glslang,
                "-V",
                "--target-env",
                "vulkan1.3",
                f"-I{engine_src / 'shaders'}",
                str(shader),
                "-o",
                str(target),
            ]
        )

    # 2. Compile preprocess + linear-HDR viewer composite shaders -> runtime/viewer_shaders/*.spv
    log("Compiling DLSS 5 viewer preprocess & linear-HDR composite shaders...")
    demo_shaders = engine_src / "demo" / "shaders"
    preprocess_spv = viewer_shaders_out / "nr_preprocess.comp.spv"
    if force or not preprocess_spv.is_file() or preprocess_spv.stat().st_size == 0:
        run(
            [
                glslang,
                "-V",
                "--target-env",
                "vulkan1.3",
                f"-I{demo_shaders}",
                str(demo_shaders / "nr_preprocess.comp"),
                "-o",
                str(preprocess_spv),
            ]
        )
    run(
        [
            glslang,
            "-V",
            "--target-env",
            "vulkan1.3",
            f"-I{demo_shaders}",
            str(comp_src),
            "-o",
            str(viewer_shaders_out / "nr_viewer_composite.comp.spv"),
        ]
    )

    # 3. Generate PTX kernels via OpenDLSS-NR's Python emitters (fast FP8 MMA path).
    log("Generating OpenDLSS-NR PTX kernels...")
    ptx_dir = engine_src / "scripts" / "ptx"
    py = sys.executable

    def emit_ptx(script: str, args: list[str]) -> None:
        out_path = next((Path(a) for a in args if a.endswith(".ptx")), None)
        if not force and out_path is not None and out_path.is_file() and out_path.stat().st_size > 0:
            return
        subprocess.run(
            [py, str(ptx_dir / script), *args],
            check=True,
            stdout=subprocess.DEVNULL,
        )

    for k in (64, 128, 256):
        emit_ptx("mlp_e4m3.py", [str(k), str(ptx_out / f"mlp_e4m3_K{k}.ptx"), "3", "1", "1"])
    for c in (64, 128, 256, 512):
        emit_ptx("qkv_e4m3.py", [str(c), str(ptx_out / f"qkv_e4m3_K{c}.ptx"), "80"])
    for k in (32, 64, 128, 256, 512, 1024):
        for f in (5, 13, 4, 8, 6):
            emit_ptx("gemm2_e4m3.py", [str(k), str(f), str(ptx_out / f"gemm2_e4m3_K{k}_f{f}.ptx")])
    for c, r, lim in ((64, 4, 0), (128, 4, 0), (256, 3, 80), (256, 4, 64)):
        emit_ptx("ffn_e4m3.py", [str(c), str(r), str(ptx_out / f"ffn_e4m3_C{c}_R{r}.ptx"), str(lim)])
        emit_ptx(
            "ffn_e4m3.py",
            [str(c), str(r), str(ptx_out / f"ffn_e4m3_C{c}_R{r}_proj.ptx"), str(lim), "1"],
        )
    for k, f, p, s in ((4096, 1, 32, 4), (1024, 0, 16, 2), (1024, 1, 8, 4), (1024, 0, 8, 4)):
        emit_ptx(
            "gemmt_e4m3.py",
            [str(k), str(f), str(p), str(s), str(ptx_out / f"gemmt_e4m3_K{k}_f{f}_p{p}_s{s}.ptx")],
        )
    for s, f in ((4, 4), (2, 8), (4, 8)):
        emit_ptx("reduce_e4m3.py", [str(s), str(f), str(ptx_out / f"reduce_e4m3_s{s}_f{f}.ptx")])
    for k, f, s in ((1024, 6, 1), (4096, 5, 4), (1024, 8, 2), (1024, 5, 4)):
        emit_ptx("gemmv_e4m3.py", [str(k), str(f), str(s), str(ptx_out / f"gemmv_e4m3_K{k}_f{f}_s{s}.ptx")])
        emit_ptx(
            "gemmv_e4m3.py",
            [
                str(k),
                str(f),
                str(s),
                str(ptx_out / f"gemmv_e4m3_K{k}_f{f}_s{s}_m96.ptx"),
                "4",
                "6",
                "0",
                "0",
                "0",
                "96",
            ],
        )
    for padded in (64, 128, 192, 256):
        emit_ptx(
            "global_attention_e4m3.py",
            [str(padded), str(ptx_out / f"global_attention_e4m3_p{padded}.ptx")],
        )
    emit_ptx(
        "global_attention_stream_e4m3.py",
        ["normalize", str(ptx_out / "global_normalize_e4m3.ptx")],
    )
    emit_ptx(
        "global_attention_stream_e4m3.py",
        ["attention", str(ptx_out / "global_attention_stream_e4m3.ptx"), "4"],
    )
    for k, f in ((512, 4), (512, 5), (512, 13), (256, 5), (4096, 5), (1024, 8), (1024, 5)):
        emit_ptx(
            "gemmv_e4m3.py",
            [
                str(k),
                str(f),
                "1",
                str(ptx_out / f"gemmv_e4m3_K{k}_f{f}_s1_m96.ptx"),
                "4",
                "6",
                "0",
                "0",
                "0",
                "96",
            ],
        )
    for f in (2, 66, 74, 130, 48):
        emit_ptx("block32_e4m3.py", [str(f), str(ptx_out / f"block32_e4m3_f{f}.ptx")])

    # 4. Patch upstream C++20 portability issue for Clang (nested struct default-member-init
    #    used in a default function argument inside the enclosing class `Kernels`).
    kernels_h = engine_src / "src" / "kernels.h"
    kh_text = kernels_h.read_text(encoding="utf-8")
    nested_chain = (
        "  struct Chain {\n"
        "    VkDeviceAddress waitRows = 0; uint32_t waitExpected = 0, waitShiftY = 0;"
        "   // window-row counters (attention output)\n"
        "    VkDeviceAddress waitBands = 0; uint32_t waitMul = 1, waitGroupRows = 64;"
        "   // row-band counters (FFN / projection output), signals per row group,"
        " the producer's rows per workgroup\n"
        "    VkDeviceAddress signal = 0;"
        "                                                // counters to increment\n"
        "    bool chained = false;"
        "                                                      // no barrier after this launch\n"
        "  };"
    )
    if nested_chain in kh_text and "struct KernelChain {" not in kh_text:
        hoisted = (
            "struct KernelChain {\n"
            "  VkDeviceAddress waitRows = 0; uint32_t waitExpected = 0, waitShiftY = 0;\n"
            "  VkDeviceAddress waitBands = 0; uint32_t waitMul = 1, waitGroupRows = 64;\n"
            "  VkDeviceAddress signal = 0;\n"
            "  bool chained = false;\n"
            "};\n\n"
            "class Kernels {"
        )
        kh_text = kh_text.replace("class Kernels {", hoisted, 1).replace(
            nested_chain, "  using Chain = KernelChain;", 1
        )
        kernels_h.write_text(kh_text, encoding="utf-8")

    # 5. Compile shared C-ABI bridge library.
    log(f"Compiling OpenDLSS-NR bridge library -> {lib_out}")
    vk_inc = vk_root / ("Include" if platform.system() == "Windows" else "include")
    cpp_sources = [
        engine_src / "src" / "vk_context.cpp",
        engine_src / "src" / "nr_model.cpp",
        engine_src / "src" / "kernels.cpp",
        engine_src / "src" / "nr_graph.cpp",
        engine_src / "src" / "reference.cpp",
        bridge_src,
    ]
    volk_c = volk_dir / "volk.c"

    with tempfile.TemporaryDirectory(prefix="dlss5-build-") as tmp_str:
        tmp = Path(tmp_str)
        if platform.system() == "Windows":
            cl = shutil.which("cl")
            if not cl:
                raise RuntimeError("MSVC cl.exe not found in PATH; run from a Developer Command Prompt")
            cmd = [
                cl,
                "/nologo",
                "/std:c++20",
                "/EHsc",
                "/O2",
                "/LD",
                "/DNOMINMAX",
                "/DWIN32_LEAN_AND_MEAN",
                "/D_CRT_SECURE_NO_WARNINGS",
                "/DVK_ENABLE_BETA_EXTENSIONS",
                f"/I{vk_inc}",
                f"/I{volk_dir}",
                f"/I{engine_src / 'src'}",
                f"/Fo{tmp}\\",
                *(str(s) for s in cpp_sources),
                str(volk_c),
                f"/Fe:{lib_out}",
            ]
            run(cmd)
        else:
            cxx = shutil.which("clang++") or shutil.which("g++")
            cc = shutil.which("clang") or shutil.which("gcc")
            if not cxx or not cc:
                raise RuntimeError("A C++20 compiler (clang++ or g++) is required to build libdlss5_nr.so")
            volk_obj = tmp / "volk.o"
            run(
                [
                    cc,
                    "-O2",
                    "-fPIC",
                    "-DVK_ENABLE_BETA_EXTENSIONS",
                    f"-I{vk_inc}",
                    f"-I{volk_dir}",
                    "-c",
                    str(volk_c),
                    "-o",
                    str(volk_obj),
                ]
            )
            objs = [volk_obj]
            for src in cpp_sources:
                obj = tmp / f"{src.stem}.o"
                run(
                    [
                        cxx,
                        "-std=c++20",
                        "-O2",
                        "-fPIC",
                        "-DVK_ENABLE_BETA_EXTENSIONS",
                        "-include",
                        "cstring",
                        "-include",
                        "cstdlib",
                        "-include",
                        "cstdint",
                        "-include",
                        "algorithm",
                        f"-I{vk_inc}",
                        f"-I{volk_dir}",
                        f"-I{engine_src / 'src'}",
                        "-c",
                        str(src),
                        "-o",
                        str(obj),
                    ]
                )
                objs.append(obj)
            run([cxx, "-shared", "-o", str(lib_out), *(str(o) for o in objs), "-ldl", "-lpthread"])

    build_marker.write_text(build_sig + "\n", encoding="utf-8")
    log(f"OpenDLSS-NR runtime ready: {lib_out}")
    return runtime_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sdk-dir",
        type=Path,
        default=None,
        help="Target SDK root directory (default: <viewer>/.sdks or $SPATIAL_VIEWER_SDK_DIR)",
    )
    parser.add_argument(
        "--ci",
        action="store_true",
        help="Install only build-time SDKs (NVIDIA DLSS SDK v310.4.0 + Vulkan headers) for CI.",
    )
    parser.add_argument(
        "--no-models",
        action="store_true",
        help="Skip downloading DLSS 5 models and building the DLSS 5 compute runtime.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run downloads, extraction, and builds even if markers exist.",
    )
    args = parser.parse_args()

    viewer_root = Path(__file__).resolve().parent.parent
    env_dir = os.environ.get("SPATIAL_VIEWER_SDK_DIR")
    sdk_root = args.sdk_dir.resolve() if args.sdk_dir else Path(env_dir).resolve() if env_dir else viewer_root / ".sdks"
    if sdk_root.is_symlink():
        # A worktree borrows the main checkout's SDKs through this link. Installing
        # through it would replace the ones the main checkout builds and runs with.
        log(f"Replacing the link to {sdk_root.readlink()} with this checkout's own SDKs")
        sdk_root.unlink()
    sdk_root.mkdir(parents=True, exist_ok=True)
    log(f"SDK root: {sdk_root}")

    dlss_dir = install_dlss_sdk(viewer_root, sdk_root, args.force)
    vk_root, volk_dir = install_vulkan_headers(sdk_root, args.force)

    if not args.ci and not args.no_models:
        dll_path = download_dlss5_runtimes(sdk_root, args.force)
        model_dir = extract_dlss5_model(dll_path, sdk_root / "dlss5" / "model", args.force)
        runtime_dir = build_opendlss_nr_runtime(viewer_root, sdk_root, vk_root, volk_dir, args.force)
        log("DLSS 5 Neural Rendering setup complete:")
        log(f"  Model:   {model_dir}")
        log(f"  Runtime: {runtime_dir}")

    log("Build SDK setup complete:")
    log(f"  DLSS_SDK={dlss_dir}")
    log(f"  VULKAN_SDK={vk_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
