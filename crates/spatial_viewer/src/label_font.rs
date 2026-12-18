//! The fonts gizmo, billboard and video labels are drawn with: a chain of
//! system fonts ending in one embedded in the binary, so labels always render
//! and a character one font lacks comes from the next that has it.

use std::{
    env, fs,
    io::Read,
    path::PathBuf,
    process::{Command, Stdio},
    sync::{mpsc, Arc},
    time::Duration,
};

use ab_glyph::{Font, FontArc, GlyphId};

/// System fonts loaded besides the override, before the embedded one.
const MAX_SYSTEM_FONTS: usize = 4;
/// How long startup waits on fontconfig before going without it.
const FONTCONFIG_TIMEOUT: Duration = Duration::from_millis(800);
const FONT_OVERRIDE_VAR: &str = "SPATIAL_VIEWER_GIZMO_FONT";

/// Label fonts in fallback order. Metrics (line height, ascent) come from the
/// first; each character comes from the first font that has a glyph for it.
#[derive(Clone)]
pub(crate) struct LabelFont {
    chain: Arc<[FontArc]>,
}

impl LabelFont {
    fn new(chain: Vec<FontArc>) -> Self {
        assert!(!chain.is_empty(), "a label font chain needs a font");
        Self {
            chain: chain.into(),
        }
    }

    /// The font line metrics come from.
    pub(crate) fn primary(&self) -> &FontArc {
        &self.chain[0]
    }

    /// The font to draw `character` with and its glyph there: the first
    /// font that has it, else the primary font's missing-glyph box.
    pub(crate) fn resolve(&self, character: char) -> (&FontArc, GlyphId) {
        self.chain
            .iter()
            .find_map(|font| {
                let glyph = font.glyph_id(character);
                (glyph != GlyphId(0)).then_some((font, glyph))
            })
            .unwrap_or_else(|| (self.primary(), self.primary().glyph_id(character)))
    }
}

/// Loads the label fonts: the `SPATIAL_VIEWER_GIZMO_FONT` override first,
/// then system fonts in fontconfig's fallback order and at well-known paths,
/// then the font embedded in the binary.
pub(crate) fn load_label_font() -> LabelFont {
    let override_path = env::var_os(FONT_OVERRIDE_VAR).map(PathBuf::from);
    build_label_font(override_path, || {
        fontconfig_fallbacks()
            .into_iter()
            .chain(well_known_font_paths())
            .collect()
    })
}

/// Chains the override, the first loadable `system_candidates`, and the
/// embedded font. Only the given candidates are probed.
fn build_label_font(
    override_path: Option<PathBuf>,
    system_candidates: impl FnOnce() -> Vec<PathBuf>,
) -> LabelFont {
    let mut chain = Vec::new();
    if let Some(path) = &override_path {
        match load_font(path) {
            Some(font) => chain.push(font),
            None => eprintln!(
                "{FONT_OVERRIDE_VAR} names no usable font: {}",
                path.display()
            ),
        }
    }
    let mut seen = Vec::new();
    let system = system_candidates()
        .into_iter()
        .filter(|path| Some(path) != override_path.as_ref());
    for path in system {
        if seen.len() == MAX_SYSTEM_FONTS {
            break;
        }
        if seen.contains(&path) {
            continue;
        }
        if let Some(font) = load_font(&path) {
            chain.push(font);
            seen.push(path);
        }
    }
    if chain.is_empty() {
        eprintln!(
            "No system label font found; using the built-in one, which covers ASCII only. Set {FONT_OVERRIDE_VAR} to a TrueType/OpenType font path."
        );
    }
    chain.push(
        FontArc::try_from_slice(bevy::text::DEFAULT_FONT_DATA).expect("embedded font parses"),
    );
    LabelFont::new(chain)
}

fn load_font(path: &PathBuf) -> Option<FontArc> {
    let bytes = fs::read(path).ok()?;
    match FontArc::try_from_vec(bytes) {
        Ok(font) => Some(font),
        Err(error) => {
            eprintln!("Failed to load label font {}: {error}", path.display());
            None
        }
    }
}

fn well_known_font_paths() -> [PathBuf; 13] {
    [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\seguisym.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        // Debian and Ubuntu.
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        // Arch.
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        // Fedora.
        "/usr/share/fonts/google-noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    ]
    .map(PathBuf::from)
}

/// Fontconfig's fallback list for regular sans-serif, best match first, where
/// fontconfig exists and answers within [`FONTCONFIG_TIMEOUT`].
fn fontconfig_fallbacks() -> Vec<PathBuf> {
    if cfg!(any(target_os = "windows", target_os = "macos")) {
        return Vec::new();
    }
    let mut command = Command::new("fc-match");
    command.args(["--sort", "--format=%{file}\n", "sans-serif:style=Regular"]);
    run_bounded(command, FONTCONFIG_TIMEOUT)
        .map(|output| {
            output
                .lines()
                .filter(|line| !line.is_empty())
                .map(PathBuf::from)
                .collect()
        })
        .unwrap_or_default()
}

/// Runs `command` and returns its standard output, or `None` when it fails
/// to start, fails, or is still running after `timeout` (it is then killed).
fn run_bounded(mut command: Command, timeout: Duration) -> Option<String> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut stdout = child.stdout.take()?;
    let (send, receive) = mpsc::channel();
    // Read on a thread so a long output cannot fill the pipe and stall the
    // child while this thread waits.
    std::thread::spawn(move || {
        let mut output = String::new();
        let read = stdout.read_to_string(&mut output).map(|_| output);
        let _ = send.send(read);
    });
    match receive.recv_timeout(timeout) {
        Ok(Ok(output)) => child
            .wait()
            .ok()
            .filter(|status| status.success())
            .map(|_| output),
        _ => {
            let _ = child.kill();
            let _ = child.wait();
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn embedded_only() -> LabelFont {
        build_label_font(Some(PathBuf::from("/nonexistent/override.ttf")), || {
            vec![PathBuf::from("/nonexistent/system.ttf")]
        })
    }

    /// Only the candidates passed in are probed, so tests do not depend on the
    /// fonts installed on the machine that runs them.
    #[test]
    fn with_no_candidates_only_the_embedded_font_loads() {
        let font = build_label_font(None, Vec::new);
        assert_eq!(font.chain.len(), 1);
        assert_eq!(font.primary().glyph_id('↔'), GlyphId(0));
    }

    /// Labels never vanish for lack of a system font.
    #[test]
    fn with_no_usable_font_the_embedded_one_draws_ascii() {
        let font = embedded_only();
        for character in ['X', 'z', '0', '-'] {
            assert_ne!(font.resolve(character).1, GlyphId(0), "{character}");
        }
    }

    /// The override is read before any system probe runs.
    #[test]
    fn the_override_font_comes_first() {
        let Some(system) = well_known_font_paths()
            .into_iter()
            .find(|path| path.exists())
        else {
            eprintln!("skipped: no well-known system font installed");
            return;
        };
        // Other installed fonts would come first if the override were not.
        let font = build_label_font(Some(system.clone()), || well_known_font_paths().to_vec());
        let expected = load_font(&system).unwrap();
        assert_eq!(font.primary().glyph_id('A'), expected.glyph_id('A'));
        assert_eq!(
            font.primary().codepoint_ids().count(),
            expected.codepoint_ids().count()
        );
    }

    /// A character the first font lacks comes from a later one that has it.
    #[test]
    fn a_missing_glyph_falls_through_to_a_font_that_has_it() {
        let Some(arrow_font) = fontconfig_fallbacks()
            .into_iter()
            .chain(well_known_font_paths())
            .filter_map(|path| load_font(&path))
            .find(|font| font.glyph_id('↔') != GlyphId(0))
        else {
            eprintln!("skipped: no installed font has U+2194");
            return;
        };
        let embedded = embedded_only().primary().clone();
        assert_eq!(embedded.glyph_id('↔'), GlyphId(0));
        let font = LabelFont::new(vec![embedded.clone(), arrow_font]);
        let (from, glyph) = font.resolve('↔');
        assert_ne!(glyph, GlyphId(0));
        assert_eq!(from.glyph_id('↔'), glyph);
        assert_eq!(font.resolve('A').1, embedded.glyph_id('A'));
    }

    #[cfg(unix)]
    #[test]
    fn a_stalled_probe_is_abandoned_after_the_timeout() {
        use std::time::Instant;

        let mut command = Command::new("sleep");
        command.arg("5");
        let started = Instant::now();
        assert_eq!(run_bounded(command, Duration::from_millis(200)), None);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_probe_returns_its_output() {
        let mut command = Command::new("printf");
        command.arg("a\nb\n");
        assert_eq!(
            run_bounded(command, Duration::from_secs(2)).as_deref(),
            Some("a\nb\n")
        );
    }
}
