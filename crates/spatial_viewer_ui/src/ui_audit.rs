//! Source checks that keep viewer screens on the theme and shared widgets.
//!
//! Each rule's error names the system to use instead. `ALLOWED` records the
//! exact legacy counts when the check was added and acts as a strict ratchet:
//! any increase fails, and any decrease fails with a reminder to tighten the
//! ceiling so the file cannot regress back to its old count.

use std::path::{Path, PathBuf};

struct Rule {
    name: &'static str,
    instead: &'static str,
    count: fn(&str) -> usize,
    /// `spatial_viewer` tracks pointer positions for its 3D views; UI menus
    /// use shared slider widgets instead.
    menus_only: bool,
    allowed: &'static [(&'static str, usize)],
}

/// Calls that construct a Bevy color from numeric or hex literals rather than
/// from theme tokens or runtime data.
fn literal_colors(source: &str) -> usize {
    const COLOR_MAKERS: [&str; 25] = [
        "srgb(",
        "srgba(",
        "srgb_u8(",
        "srgba_u8(",
        "srgb_from_array(",
        "srgb_from_u8_array(",
        "linear_rgb(",
        "linear_rgba(",
        "linear_rgb_from_array(",
        "hsl(",
        "hsla(",
        "hsv(",
        "hsva(",
        "hwb(",
        "hwba(",
        "lab(",
        "laba(",
        "lch(",
        "lcha(",
        "oklab(",
        "oklaba(",
        "oklch(",
        "oklcha(",
        "xyz(",
        "xyza(",
    ];
    const SRGBA_MAKERS: [&str; 5] = ["new(", "rgb(", "rgb_u8(", "rgba_u8(", "hex("];
    const LINEAR_MAKERS: [&str; 2] = ["new(", "rgb("];

    let count_for = |prefix: &str, makers: &[&str]| -> usize {
        source
            .split(prefix)
            .skip(1)
            .filter_map(|rest| makers.iter().find_map(|maker| rest.strip_prefix(maker)))
            .filter(|rest| {
                rest.trim_start()
                    .starts_with(|c: char| c.is_ascii_digit() || c == '.' || c == '[' || c == '"')
            })
            .count()
    };

    count_for("Color::", &COLOR_MAKERS)
        + count_for("Srgba::", &SRGBA_MAKERS)
        + count_for("LinearRgba::", &LINEAR_MAKERS)
}

/// UI nodes that track cursor position directly, which is how a hand-made
/// slider starts.
fn pointer_tracks(source: &str) -> usize {
    source.matches("RelativeCursorPosition::default()").count()
}

/// Checkboxes typed into a text label instead of using `HudToggle`.
fn text_checkboxes(source: &str) -> usize {
    ["\"[x]", "\"[ ]", "\"[{}] "]
        .iter()
        .map(|mark| source.matches(mark).count())
        .sum()
}

/// Targeted `#[allow(clippy::disallowed_methods)]` exemptions so new files
/// cannot quietly bypass the `clippy.toml` color-token ban.
fn disallowed_method_allows(source: &str) -> usize {
    source.matches("clippy::disallowed_methods").count()
}

/// Raw `TextFont { ... }` struct literals that bypass [`HudFonts`] and ignore
/// theme typography and the user's Settings > Display > Font selection.
fn raw_text_fonts(source: &str) -> usize {
    source.matches("TextFont {").count()
}

const RULES: &[Rule] = &[
    Rule {
        name: "a literal color",
        instead: "take colors from `HudTheme` via `ui_color(theme.…)` / `ui_color_scaled` \
                  (axes: `theme.axes`, accents: `theme.search`, states: `theme.status`)",
        count: literal_colors,
        menus_only: false,
        allowed: &[
            ("spatial_viewer/src/axis_gizmo.rs", 1),
            ("spatial_viewer/src/folders.rs", 2),
            ("spatial_viewer/src/live_windows/mod.rs", 5),
            ("spatial_viewer/src/main.rs", 1),
            ("spatial_viewer/src/manual_spacing.rs", 4),
            ("spatial_viewer/src/point_cloud.rs", 7),
            ("spatial_viewer/src/scores.rs", 9),
            ("spatial_viewer/src/trajectories.rs", 1),
            ("spatial_viewer/src/video_strip.rs", 5),
            ("spatial_viewer_ui/src/lib.rs", 9),
            ("spatial_viewer_ui/src/look_crosshair.rs", 2),
            ("spatial_viewer_ui/src/notices.rs", 3),
            ("spatial_viewer_ui/src/selection_box.rs", 2),
            ("spatial_viewer_ui/src/text_entry.rs", 7),
        ],
    },
    Rule {
        name: "a `clippy::disallowed_methods` exemption",
        instead:
            "use `HudTheme` (`ui_color` / `ui_color_scaled`) instead of bypassing `clippy.toml`",
        count: disallowed_method_allows,
        menus_only: false,
        allowed: &[
            ("spatial_viewer/src/axis_gizmo.rs", 4),
            ("spatial_viewer/src/distance_indicator.rs", 1),
            ("spatial_viewer/src/folders.rs", 3),
            ("spatial_viewer/src/live_windows/mod.rs", 2),
            ("spatial_viewer/src/main.rs", 1),
            ("spatial_viewer/src/manual_spacing.rs", 2),
            ("spatial_viewer/src/point_cloud.rs", 2),
            ("spatial_viewer/src/scores.rs", 6),
            ("spatial_viewer/src/trajectories.rs", 2),
            ("spatial_viewer/src/video_strip.rs", 5),
            ("spatial_viewer/src/viewer_plugins/scene_3d.rs", 2),
            ("spatial_viewer_ui/src/distance_legend.rs", 1),
            ("spatial_viewer_ui/src/lib.rs", 5),
            ("spatial_viewer_ui/src/look_crosshair.rs", 2),
            ("spatial_viewer_ui/src/notices.rs", 1),
            ("spatial_viewer_ui/src/selection_box.rs", 2),
            ("spatial_viewer_ui/src/text_entry.rs", 1),
        ],
    },
    Rule {
        name: "a hand-made pointer track",
        instead: "use `menu_style::spawn_slider` / `menu_style::spawn_slider_with_head`, \
                  which own the drag, steps, and themed `DotMatrix` display",
        count: pointer_tracks,
        menus_only: true,
        allowed: &[
            ("spatial_viewer_ui/src/control_panel/view.rs", 2),
            ("spatial_viewer_ui/src/controls_sheet.rs", 1),
            // The render-to-image 3D Target viewport: aims directly by pointer position.
            ("spatial_viewer_ui/src/discovery_panel/target.rs", 1),
            ("spatial_viewer_ui/src/lib.rs", 3),
            ("spatial_viewer_ui/src/plugin_surfaces.rs", 2),
            ("spatial_viewer_ui/src/session_hud.rs", 1),
        ],
    },
    Rule {
        name: "a checkbox typed as text",
        instead: "use `menu_style::spawn_toggle_row` (`HudToggle`)",
        count: text_checkboxes,
        menus_only: false,
        allowed: &[],
    },
    Rule {
        name: "a raw `TextFont` struct literal",
        instead: "use `MenuText`, `HudKeyLabel`, `HudInk`, `EngravedLabel`, or `HudFonts::text_font` so text follows the active theme and Settings > Display > Font",
        count: raw_text_fonts,
        menus_only: true,
        allowed: &[],
    },
];

fn collect_sources(directory: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(directory).expect("source directory") {
        let path = entry.expect("source entry").path();
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        if path.is_dir() {
            // Theme-to-Bevy conversion and shader shadows live here.
            if name != "hud_style" {
                collect_sources(&path, out);
            }
        } else if name.ends_with(".rs")
            && !name.ends_with("tests.rs")
            && !matches!(name, "menu_style.rs" | "ui_audit.rs")
        {
            out.push(path);
        }
    }
}

#[test]
fn screens_use_the_theme_and_shared_widgets() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates directory");
    let mut files = Vec::new();
    for name in ["spatial_viewer_ui/src", "spatial_viewer/src"] {
        collect_sources(&crates.join(name), &mut files);
    }
    files.sort();

    let mut seen_names = std::collections::HashSet::new();
    let mut problems = Vec::new();
    for path in files {
        let source = std::fs::read_to_string(&path).expect("source file");
        let name = path
            .strip_prefix(crates)
            .expect("relative to crates")
            .to_string_lossy()
            .replace('\\', "/");
        seen_names.insert(name.clone());

        for rule in RULES {
            if rule.menus_only && !name.starts_with("spatial_viewer_ui/") {
                continue;
            }
            let found = (rule.count)(&source);
            let allowed = rule
                .allowed
                .iter()
                .find(|(file, _)| *file == name)
                .map_or(0, |entry| entry.1);
            if found > allowed {
                problems.push(format!(
                    "{name} has {} more of {} ({found} > allowed {allowed}); {} instead",
                    found - allowed,
                    rule.name,
                    rule.instead
                ));
            } else if found < allowed {
                problems.push(format!(
                    "{name} dropped from {allowed} to {found} for {}; \
                     tighten its ALLOWED entry in ui_audit.rs to {found} so it cannot regress",
                    rule.name
                ));
            }
        }
    }

    for rule in RULES {
        for &(file, _) in rule.allowed {
            if !seen_names.contains(file) {
                problems.push(format!(
                    "ui_audit ALLOWED entry {file:?} (for {}) no longer exists; remove it",
                    rule.name
                ));
            }
        }
    }

    assert!(problems.is_empty(), "\n{}\n", problems.join("\n"));
}

#[test]
fn audit_detectors_catch_violations_and_pass_clean_code() {
    assert_eq!(
        literal_colors("BackgroundColor(Color::srgb(0.2, 0.7, 0.7))"),
        1
    );
    assert_eq!(
        literal_colors("BorderColor::all(Color::srgba(.1, .2, .3, 1.0))"),
        1
    );
    assert_eq!(
        literal_colors("BackgroundColor(Color::srgb_from_array([0.1, 0.2, 0.3]))"),
        1
    );
    assert_eq!(
        literal_colors("Color::oklcha(0.5, 0.1, 0.2, 1.0) + Srgba::hex(\"#112233\")"),
        2
    );
    assert_eq!(literal_colors("LinearRgba::new(0.1, 0.2, 0.3, 1.0)"), 1);
    assert_eq!(
        literal_colors("BackgroundColor(ui_color(theme.surface.panel))"),
        0
    );
    assert_eq!(
        literal_colors("BackgroundColor(Color::srgb_u8(r, g, b))"),
        0
    );

    assert_eq!(pointer_tracks("RelativeCursorPosition::default()"), 1);
    assert_eq!(pointer_tracks("menu_style::spawn_slider_with_head("), 0);

    assert_eq!(text_checkboxes("Text::new(\"[ ] Enable\")"), 1);
    assert_eq!(text_checkboxes("format!(\"[{}] {}\", mark, label)"), 1);
    assert_eq!(text_checkboxes("HudToggle::new(enabled)"), 0);

    assert_eq!(
        disallowed_method_allows("#[allow(clippy::disallowed_methods)]"),
        1
    );
    assert_eq!(disallowed_method_allows("#[allow(dead_code)]"), 0);

    assert_eq!(
        raw_text_fonts("TextFont { font_size: 12.0, ..default() }"),
        1
    );
    assert_eq!(raw_text_fonts("MenuText::font_only(TextRole::Body)"), 0);
}

#[test]
fn viewer_crates_share_identical_color_clippy_config() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates directory");
    let ui_cfg = std::fs::read_to_string(crates.join("spatial_viewer_ui/clippy.toml"))
        .expect("spatial_viewer_ui/clippy.toml");
    let viewer_cfg = std::fs::read_to_string(crates.join("spatial_viewer/clippy.toml"))
        .expect("spatial_viewer/clippy.toml");
    assert_eq!(
        ui_cfg, viewer_cfg,
        "spatial_viewer_ui/clippy.toml and spatial_viewer/clippy.toml must stay in sync"
    );
    for required in [
        "bevy::color::Color::srgb",
        "bevy::color::Color::oklab",
        "bevy::color::Srgba::new",
        "bevy::color::LinearRgba::rgb",
    ] {
        assert!(ui_cfg.contains(required), "clippy.toml must ban {required}");
    }
}

/// Clippy reads only the nearest clippy.toml, so the viewer crates' own files
/// must repeat the workspace's rules (the bevy asset bans behind deny.toml's
/// RUSTSEC-2026-0344 ignore), each in the same list.
#[test]
fn viewer_clippy_configs_repeat_the_workspace_rules() {
    /// Each `{ path = … }` rule with the list (`disallowed-types = [` …) it is in.
    fn rules(config: &str) -> Vec<(&str, &str)> {
        let mut list = "";
        let mut rules = Vec::new();
        for line in config.lines().map(str::trim) {
            if line.ends_with("= [") {
                list = line;
            } else if line.starts_with("{ path = ") {
                rules.push((list, line));
            }
        }
        rules
    }
    let crates = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates directory");
    let root = std::fs::read_to_string(crates.join("../clippy.toml")).expect("clippy.toml");
    let required = rules(&root);
    assert!(
        !required.is_empty(),
        "no rules found in the root clippy.toml"
    );
    for config in [
        "spatial_viewer_ui/clippy.toml",
        "spatial_viewer/clippy.toml",
    ] {
        let text = std::fs::read_to_string(crates.join(config)).expect(config);
        let present = rules(&text);
        for rule in &required {
            assert!(
                present.contains(rule),
                "{config} must repeat the root clippy.toml rule {rule:?}"
            );
        }
    }
}
