#!/usr/bin/env bash
# Capture the viewer's exhaustive UI pages/panels gallery under an isolated
# headless sway compositor so it never touches the user's live desktop or audio.
#
# Usage:
#   ./scripts/ui_gallery.sh [--bin <path>] [--out <dir>] [--res WxH]
#
# Defaults:
#   --bin  builds and runs `spatial_viewer` from `target/debug/spatial_viewer`
#   --out  `target/ui-gallery`
#   --res  `1600x1000`
#
# Exit codes:
#   0   gallery captured and verified
#   77  headless compositor or GPU adapter unavailable (treated as skip in tests)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VIEWER_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN=""
OUT_DIR="$VIEWER_ROOT/target/ui-gallery"
RES="1600x1000"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin)
      BIN="$2"
      shift 2
      ;;
    --out)
      OUT_DIR="$2"
      shift 2
      ;;
    --res)
      RES="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if ! command -v sway >/dev/null 2>&1; then
  echo "ui_gallery.sh: headless capture requires 'sway' on PATH." >&2
  exit 77
fi

if [[ -z "$BIN" ]]; then
  (cd "$VIEWER_ROOT" && cargo build --bin spatial_viewer)
  BIN="$VIEWER_ROOT/target/debug/spatial_viewer"
fi

if [[ ! -x "$BIN" ]]; then
  echo "ui_gallery.sh: viewer binary not executable: $BIN" >&2
  exit 1
fi

# Short fixed base path under /tmp so the Unix domain socket never exceeds
# sun_path (108 bytes) when TMPDIR is long.
RT_DIR="$(mktemp -d "/tmp/sg.XXXXXX")"
chmod 700 "$RT_DIR"
SWAY_PID=""
HEADLESS_WAYLAND_DISPLAY=""

stop_sway() {
  if [[ -n "$SWAY_PID" ]] && kill -0 "$SWAY_PID" 2>/dev/null; then
    kill "$SWAY_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 "$SWAY_PID" 2>/dev/null; then
        break
      fi
      sleep 0.05
    done
    if kill -0 "$SWAY_PID" 2>/dev/null; then
      kill -9 "$SWAY_PID" 2>/dev/null || true
    fi
    wait "$SWAY_PID" 2>/dev/null || true
  fi
  SWAY_PID=""
  rm -f "$RT_DIR"/wayland-* "$RT_DIR"/sway-ipc.* 2>/dev/null || true
}

cleanup() {
  stop_sway
  rm -rf "$RT_DIR"
}
trap cleanup EXIT

# Strictly isolate from the user's live desktop, audio, and session bus.
export XDG_RUNTIME_DIR="$RT_DIR"
unset WAYLAND_DISPLAY DISPLAY NIRI_SOCKET SWAYSOCK PIPEWIRE_REMOTE PIPEWIRE_RUNTIME_DIR WAYLAND_SOCKET || true
export DBUS_SESSION_BUS_ADDRESS="disabled:"
export XDG_CONFIG_HOME="$RT_DIR/config"
export XDG_STATE_HOME="$RT_DIR/state"
export XDG_DATA_HOME="$RT_DIR/data"
export XDG_CACHE_HOME="$RT_DIR/cache"
mkdir -p "$XDG_CONFIG_HOME" "$XDG_STATE_HOME" "$XDG_DATA_HOME" "$XDG_CACHE_HOME"
# Expose read-only user fonts and fontconfig so UTF-8 fallback matches the
# real desktop while keeping app state/config strictly isolated in $RT_DIR.
if [[ -d "${HOME:-}/.local/share/fonts" ]]; then
  ln -s "$HOME/.local/share/fonts" "$XDG_DATA_HOME/fonts"
fi
if [[ -d "${HOME:-}/.config/fontconfig" ]]; then
  ln -s "$HOME/.config/fontconfig" "$XDG_CONFIG_HOME/fontconfig"
fi

cat >"$RT_DIR/sway.conf" <<EOF
xwayland disable
output HEADLESS-1 mode $RES
default_border none
for_window [app_id=".*"] fullscreen enable
EOF

# Keeps the first 200 MiB of stdin in the given file and discards the rest.
# The cap is on the log, not the process (`ulimit -f`), because software Vulkan
# allocates its buffers from files that such a limit would also cover.
bounded_log() {
  head -c 209715200 >"$1"
  cat >/dev/null
}

# Must run directly in this shell (never in a command substitution subshell)
# so SWAY_PID is visible to stop_sway and cleanup.
start_sway() {
  local renderer="$1"
  stop_sway
  HEADLESS_WAYLAND_DISPLAY=""
  WLR_BACKENDS=headless WLR_RENDERER="$renderer" WLR_LIBINPUT_NO_DEVICES=1 \
    sway -c "$RT_DIR/sway.conf" > >(bounded_log "$RT_DIR/sway.log") 2>&1 &
  SWAY_PID=$!
  local socket=""
  for _ in $(seq 1 50); do
    socket="$(ls "$RT_DIR" 2>/dev/null | grep -E '^wayland-[0-9]+$' | head -n 1 || true)"
    if [[ -n "$socket" ]]; then
      HEADLESS_WAYLAND_DISPLAY="$socket"
      return 0
    fi
    if ! kill -0 "$SWAY_PID" 2>/dev/null; then
      return 1
    fi
    sleep 0.1
  done
  stop_sway
  return 1
}

if ! start_sway gles2; then
  if ! start_sway pixman; then
    echo "ui_gallery.sh: headless sway unavailable:" >&2
    tail -n 30 "$RT_DIR/sway.log" >&2 || true
    exit 77
  fi
fi

export WAYLAND_DISPLAY="$HEADLESS_WAYLAND_DISPLAY"
export ALSA_CONFIG_PATH=/dev/null
export PULSE_SERVER=/dev/null

mkdir -p "$OUT_DIR"

set +e
# llvmpipe took 66 s on 16 cores, so leave room for smaller machines.
timeout 600 "$BIN" --api http://127.0.0.1:1 --ui-gallery "$OUT_DIR" 2>&1 | bounded_log "$RT_DIR/app.log"
status=${PIPESTATUS[0]}
set -e

if [[ "$status" -ne 0 ]]; then
  if [[ "$status" -ne 124 ]] && grep -qiE 'Unable to find a GPU|No suitable adapter|No graphics adapter|NoAdapterFound' "$RT_DIR/app.log"; then
    echo "ui_gallery.sh: no usable GPU adapter in headless environment; skipping gallery capture." >&2
    exit 77
  fi
  echo "ui_gallery.sh: viewer exited with $status; tail of app.log:" >&2
  tail -n 40 "$RT_DIR/app.log" >&2 || true
  exit "$status"
fi
