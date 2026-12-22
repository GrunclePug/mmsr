//! The optional programs the viewer uses but does not ship: what each is
//! needed for, whether this machine has it, and how to install it.
//!
//! [`COMPONENTS`] is the one list. Detection, the Components screen, the
//! question asked when something first needs a missing one and the install all
//! read it, so another component is one more entry.
//!
//! An install runs only after the user presses Install under the command
//! shown. That command is the entry's own constant arguments, picked by the
//! operating system and `/etc/os-release` ([`Machine::way`]). It never passes
//! through a shell, and nothing a catalog, plugin or server says reaches it.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use bevy::prelude::*;
use crossbeam_channel::{bounded, Receiver};
use serde::{Deserialize, Serialize};
use spatial_api::programs::{find_program, find_user_program, is_program};
use spatial_api::SpatialApiClient;
use spatial_viewer_ui::{
    BillboardStats, ComponentAction, ComponentRow, ComponentsPage, ComponentsRequest, ControlInput,
    ControlPanelState, MenuInk, PauseMenuState, PauseScreen, SessionHudState, UiInputCapture,
    ViewerNotices, COMPONENT_ROWS,
};

use crate::billboard_menu::{open_url_in_browser, ClipboardHandle};
use crate::catalog_session::user_state_directory;
use crate::component_install::{command_line, readable_start, Failure, Install};
use crate::image_loading::ImageLoadingState;
use crate::image_morph::ImageMorph;
use crate::media_settings::{read_state_file, SettingsWriter};
use crate::plugins_client::fill_setting;
use crate::ExplorerScene;

/// What the card of a video says while there is no FFmpeg.
pub(crate) const NEEDS_FFMPEG: &str = "Needs FFmpeg to play";
/// The same as a sentence, for menus and notices.
pub(crate) const VIDEOS_NEED_FFMPEG: &str = "Videos need FFmpeg, which is not installed. Open \
                                             Menu > Settings > Components to install it.";
const PLUGINS_ELSEWHERE: &str =
    "The plugins run on another computer, so it has to be installed there.";

const DECLINED_FILE_NAME: &str = "components.json";
/// How long nothing in view may be loading before the user is asked, and how
/// long the question waits for that at most.
const SETTLED_SECONDS: f32 = 1.0;
const PATIENCE_SECONDS: f32 = 10.0;
/// The polkit front end every distribution installs here. Naming the file
/// keeps `PATH` out of what may ask for the password.
const PKEXEC: &str = "/usr/bin/pkexec";

/// A program the viewer can do without.
struct Component {
    /// Names it to plugins and in the user's saved answers.
    id: &'static str,
    name: &'static str,
    /// Examples of what needs it, worded so nobody reads them as all.
    used_for: &'static str,
    /// Said once it can be used.
    ready: &'static str,
    /// The executables that make it up.
    programs: &'static [&'static str],
    installers: &'static [Installer],
    /// Why some platforms have no installer.
    unsupported: &'static [(System, &'static str)],
    /// The project's own install instructions.
    page: &'static str,
    /// The plugin setting that takes the program's path once it is there.
    setup: Option<PluginSetting>,
}

/// One supported way to install a component.
struct Installer {
    on: System,
    tool: Tool,
    /// Its arguments, with a space between two, and the last one.
    args: &'static str,
    package: &'static str,
    /// What it costs or needs, said above the command.
    note: &'static str,
    /// What may help when it fails.
    hint: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum System {
    Windows,
    MacOs,
    Linux,
    /// A Linux whose `/etc/os-release` names this in `ID` or `ID_LIKE`.
    Distro(&'static str),
}

/// The program that installs.
enum Tool {
    /// The distribution's package manager at its fixed path, run as root
    /// through polkit's password prompt.
    AsRoot(&'static str),
    /// Looked up and run as the user.
    AsUser(Helper),
}

/// A program an install needs, which the user gets from its own page.
#[derive(Debug, PartialEq)]
struct Helper {
    program: &'static str,
    name: &'static str,
    /// Without `https://`.
    page: &'static str,
}

struct PluginSetting {
    plugin_id: &'static str,
    plugin_name: &'static str,
    setting: &'static str,
}

const FEWER_CODECS: &str =
    "The distribution's build leaves out some patented formats, so some videos may not play.";

const FFMPEG: usize = 0;
static COMPONENTS: [Component; 2] = [
    Component {
        id: "ffmpeg",
        name: "FFmpeg",
        used_for:
            "Used for features such as video playback, sound and the pictures shown for videos.",
        ready: "Videos can now play.",
        programs: &["ffmpeg", "ffprobe"],
        installers: &[
            Installer {
                on: System::Windows,
                tool: Tool::AsUser(Helper {
                    program: "winget",
                    name: "App Installer",
                    page: "apps.microsoft.com/detail/9nblggh4nns1",
                }),
                args: "install --exact --source winget --accept-package-agreements \
                       --accept-source-agreements --disable-interactivity --id",
                package: "Gyan.FFmpeg",
                note: "It downloads about 260 MB.",
                hint: "",
            },
            Installer {
                on: System::MacOs,
                tool: Tool::AsUser(Helper {
                    program: "brew",
                    name: "Homebrew",
                    page: "brew.sh",
                }),
                args: "install",
                package: "ffmpeg",
                note: "",
                hint: "",
            },
            Installer {
                on: System::Distro("arch"),
                tool: Tool::AsRoot("/usr/bin/pacman"),
                args: "-S --needed --noconfirm",
                package: "ffmpeg",
                note: "",
                hint: "If a package was not found, update your system first.",
            },
            Installer {
                on: System::Distro("debian"),
                tool: Tool::AsRoot("/usr/bin/apt-get"),
                args: "install -y",
                package: "ffmpeg",
                note: "",
                hint: "If a package was not found, first run sudo apt-get update in a terminal.",
            },
            Installer {
                on: System::Distro("fedora"),
                tool: Tool::AsRoot("/usr/bin/dnf"),
                args: "install -y",
                package: "ffmpeg-free",
                note: FEWER_CODECS,
                hint: "",
            },
            // Its packages are called ffmpeg-7 and so on. Each also provides
            // `ffmpeg`, the name that stays.
            Installer {
                on: System::Distro("suse"),
                tool: Tool::AsRoot("/usr/bin/zypper"),
                args: "--non-interactive install --capability",
                package: "ffmpeg",
                note: FEWER_CODECS,
                hint: "",
            },
        ],
        unsupported: &[],
        page: "https://ffmpeg.org/download.html",
        setup: None,
    },
    // The daemon the Embeddings plugin talks to.
    Component {
        id: "media-index",
        name: "media-index",
        used_for: "Used for features such as the Embeddings layout and searching media by meaning.",
        ready: "Ready to use. The first use downloads a 4 GB model.",
        programs: &["media-index"],
        installers: &[Installer {
            on: System::Linux,
            tool: Tool::AsUser(Helper {
                program: "uv",
                name: "uv",
                page: "docs.astral.sh/uv",
            }),
            // From its repository: the name is not taken on PyPI, so asking
            // for it there would run whatever someone uploads under it.
            args: "tool install",
            package: "media-index[gpu] @ git+https://github.com/poipoi300/media-index",
            note: "No password is needed. It downloads about 3 GB now and a 4 GB model on first \
                   use. It works best on an NVIDIA GPU with about 7 GB of free memory; without \
                   one it runs on the processor, slowly.",
            hint: "",
        }],
        unsupported: &[
            (
                System::Windows,
                "It has no Windows version, so these features need Linux.",
            ),
            (
                System::MacOs,
                "It has no supported install on macOS. Its page says what it needs.",
            ),
        ],
        page: "https://github.com/poipoi300/media-index#setup--run",
        setup: Some(PluginSetting {
            plugin_id: "builtin:embeddings",
            plugin_name: "Embeddings",
            setting: "daemon_command",
        }),
    },
];
const _: () = assert!(COMPONENTS.len() <= COMPONENT_ROWS);

/// How a missing component can be had on this machine.
#[derive(Clone, Debug, PartialEq)]
enum Way {
    /// Install runs this.
    Run(Vec<String>),
    /// The user runs this: nothing here can ask for their password.
    Type(Vec<String>),
    /// This has to be there first.
    Get(&'static Helper),
    /// The viewer knows no command for this system.
    Page,
    /// It can't be had here, for this reason.
    Never(&'static str),
}

/// This computer, as far as installs depend on it.
struct Machine {
    system: System,
    /// `ID` and `ID_LIKE` of `/etc/os-release`, nearest first.
    distros: Vec<String>,
    /// The server the viewer uses, and so its plugins, run here too.
    runs_plugins: bool,
    find: Box<FindProgram>,
}

/// Where a program is, given its full path or a name to look up in `PATH`. With
/// `true`, also where uv puts programs, which `PATH` may lack.
type FindProgram = dyn Fn(&str, bool) -> Option<PathBuf> + Send + Sync;

impl Machine {
    fn this() -> Self {
        let system = if cfg!(target_os = "windows") {
            System::Windows
        } else if cfg!(target_os = "macos") {
            System::MacOs
        } else {
            System::Linux
        };
        let release = ["/etc/os-release", "/usr/lib/os-release"]
            .iter()
            .find_map(|file| fs::read_to_string(file).ok())
            .unwrap_or_default();
        Self {
            system,
            distros: distro_names(&release),
            runs_plugins: true,
            find: Box::new(|program, beyond_path| {
                let path = Path::new(program);
                if path.is_absolute() {
                    is_program(path).then(|| path.to_owned())
                } else if beyond_path {
                    find_user_program(program)
                } else {
                    find_program(program)
                }
            }),
        }
    }

    /// Where the first program of `component` is when all of them are here,
    /// or how to get it.
    fn place(&self, component: &'static Component) -> Result<PathBuf, Way> {
        let for_plugins = component.setup.is_some();
        if for_plugins && !self.runs_plugins {
            return Err(Way::Never(PLUGINS_ELSEWHERE));
        }
        // The viewer starts its own programs by name, so for those only
        // `PATH` counts. A plugin is given the full path.
        let mut found = component
            .programs
            .iter()
            .map(|program| (self.find)(program, for_plugins));
        match found.next().flatten() {
            Some(first) if found.all(|program| program.is_some()) => Ok(first),
            _ => Err(self.way(component)),
        }
    }

    fn installer(&self, component: &'static Component) -> Option<&'static Installer> {
        let installers = component.installers.iter();
        let mut of_distros = self.distros.iter().filter_map(|distro| {
            let is_for = |on| matches!(on, System::Distro(name) if name == distro);
            installers.clone().find(|installer| is_for(installer.on))
        });
        of_distros.next().or_else(|| {
            installers
                .clone()
                .find(|installer| installer.on == self.system)
        })
    }

    fn way(&self, component: &'static Component) -> Way {
        let Some(installer) = self.installer(component) else {
            let mut reasons = component.unsupported.iter();
            let reason = reasons.find(|(system, _)| *system == self.system);
            return reason.map_or(Way::Page, |(_, reason)| Way::Never(reason));
        };
        let command = |start: &[&str]| {
            let args = installer.args.split_whitespace().chain([installer.package]);
            let parts = start.iter().copied().chain(args);
            parts.map(str::to_owned).collect()
        };
        match &installer.tool {
            Tool::AsRoot(tool) if (self.find)(tool, false).is_none() => Way::Page,
            Tool::AsRoot(tool) if (self.find)(PKEXEC, false).is_none() => {
                Way::Type(command(&["sudo", tool]))
            }
            // Its own agent would ask on a terminal nobody is looking at.
            Tool::AsRoot(tool) => Way::Run(command(&[PKEXEC, "--disable-internal-agent", tool])),
            Tool::AsUser(helper) => (self.find)(helper.program, true)
                .and_then(|tool| Some(Way::Run(command(&[tool.to_str()?]))))
                .unwrap_or(Way::Get(helper)),
        }
    }
}

/// The names in `ID` and `ID_LIKE` of an `os-release` file.
fn distro_names(release: &str) -> Vec<String> {
    let value = |key: &str| {
        release
            .lines()
            .find_map(|line| line.trim().strip_prefix(key)?.strip_prefix('='))
            .unwrap_or_default()
            .trim_matches(['"', '\''])
    };
    [value("ID"), value("ID_LIKE")]
        .iter()
        .flat_map(|names| names.split_whitespace())
        .map(str::to_owned)
        .collect()
}

/// `command` for a terminal, where `sudo` asks for the password.
fn for_terminal(command: &[String]) -> String {
    match command.strip_prefix(&[PKEXEC, "--disable-internal-agent"].map(str::to_owned)) {
        Some(command) => format!("sudo {}", command_line(command)),
        None => command_line(command),
    }
}

/// The components the user said "Not now" to.
#[derive(Serialize, Deserialize, Default)]
#[serde(default)]
struct Declined {
    declined: BTreeSet<String>,
}

/// What came of the last thing done to a component.
#[derive(Clone, Debug, PartialEq)]
struct Note {
    ink: MenuInk,
    text: String,
    /// What an installer said, below it.
    output: String,
}

impl Note {
    fn new(ink: MenuInk, text: impl Into<String>) -> Self {
        Self {
            ink,
            text: text.into(),
            output: String::new(),
        }
    }
}

/// The first program of a component, and when it was last written.
type Written = (PathBuf, Option<SystemTime>);

fn written(program: &Path) -> Written {
    let file = fs::metadata(program);
    let time = file.and_then(|file| file.modified()).ok();
    (program.to_owned(), time)
}

struct State {
    /// Where it is, or how to get it.
    place: Result<PathBuf, Way>,
    /// Its programs are there, though a failed install may have left them.
    has_programs: bool,
    install: Option<Install>,
    has_failed: bool,
    /// What a failed install left. Until that changes, it is not installed.
    leftover: Option<Written>,
    /// The plugin's setting being saved, and whether it was.
    saving: Option<Receiver<Result<Option<String>, String>>>,
    is_set_up: bool,
    note: Option<Note>,
    /// Something shown needs it, and it was missing.
    is_needed: bool,
    /// The user pressed Install, so there is nothing left to ask.
    is_wanted: bool,
    /// The open screen asks about it: leaving means "not now".
    is_asked: bool,
}

/// Which optional components this machine has, and what is being done about
/// the others. Runs that measure or photograph the viewer go without: nothing
/// is then looked for or asked.
#[derive(Resource)]
pub(crate) struct Components {
    machine: Machine,
    states: [State; COMPONENTS.len()],
    declined: BTreeSet<String>,
    /// Where the answers are kept; `None` keeps them in memory only.
    file: Option<PathBuf>,
    writer: SettingsWriter,
    /// A video was asked to play without FFmpeg.
    video_was_stopped: bool,
    /// The component a press asked to see, whatever was answered before.
    pressed: Option<usize>,
    /// FFmpeg is there now, so videos can be read again.
    videos_to_retry: bool,
}

impl Components {
    /// Looks for every component. A look at a few folders, so it runs before
    /// the first file is decoded rather than beside it.
    pub(crate) fn load() -> Self {
        let file = user_state_directory().map(|directory| directory.join(DECLINED_FILE_NAME));
        Self::new(Machine::this(), file)
    }

    fn new(machine: Machine, file: Option<PathBuf>) -> Self {
        let saved = file.as_deref().map_or(Ok(None), |file| {
            read_state_file::<Declined>(file, "component answers")
        });
        Self {
            states: std::array::from_fn(|index| {
                let place = machine.place(&COMPONENTS[index]);
                State {
                    has_programs: place.is_ok(),
                    place,
                    install: None,
                    has_failed: false,
                    leftover: None,
                    saving: None,
                    is_set_up: false,
                    note: None,
                    is_needed: false,
                    is_wanted: false,
                    is_asked: false,
                }
            }),
            machine,
            // A file that can't be read is not written over.
            file: file.filter(|_| saved.is_ok()),
            declined: saved.ok().flatten().unwrap_or_default().declined,
            writer: SettingsWriter::new("component answers"),
            video_was_stopped: false,
            pressed: None,
            videos_to_retry: false,
        }
    }

    /// Whether FFmpeg is missing for a video the user wants to play. They are
    /// then told.
    pub(crate) fn stops_video(&mut self) -> bool {
        self.video_was_stopped = !self.states[FFMPEG].has_programs;
        self.video_was_stopped
    }

    /// Looks for all but those being installed, which may be there in part.
    fn look(&mut self) {
        for index in 0..COMPONENTS.len() {
            if self.states[index].install.is_none() {
                self.look_for(index);
            }
        }
    }

    fn look_for(&mut self, index: usize) {
        let component = &COMPONENTS[index];
        let mut place = self.machine.place(component);
        let state = &mut self.states[index];
        let has_programs = place.is_ok();
        self.videos_to_retry |= index == FFMPEG && has_programs && !state.has_programs;
        state.has_programs = has_programs;
        let found = place.as_deref().ok().map(written);
        if found.is_some() && found == state.leftover {
            place = Err(self.machine.way(component));
        } else {
            state.leftover = None;
        }
        state.has_failed &= place.is_err();
        state.is_set_up &= state.place == place;
        state.place = place;
    }

    /// Something shown needs component `index`. Says so in the log.
    fn need(&mut self, index: usize) {
        let state = &mut self.states[index];
        if !state.has_programs && !state.is_needed {
            state.is_needed = true;
            let component = &COMPONENTS[index];
            println!("{} was not found. {}", component.name, component.used_for);
        }
    }

    /// Whether the user has yet to say if they want component `index`, which
    /// something needs. One that can't be had here is not asked about.
    fn is_unanswered(&self, index: usize) -> bool {
        let state = &self.states[index];
        state.is_needed
            && !state.is_wanted
            && matches!(&state.place, Err(way) if !matches!(way, Way::Never(_)))
            && !self.declined.contains(COMPONENTS[index].id)
    }

    fn decline(&mut self, index: usize) {
        self.states[index].is_asked = false;
        if !self.declined.insert(COMPONENTS[index].id.to_owned()) {
            return;
        }
        let Some(file) = self.file.clone() else {
            return;
        };
        let answers = Declined {
            declined: self.declined.clone(),
        };
        match serde_json::to_string_pretty(&answers) {
            // Waited for: it is one click, and the next may close the app.
            Ok(contents) => self.writer.write(file, contents, true),
            Err(error) => eprintln!("Failed to encode component answers: {error}"),
        }
    }

    /// Leaving the screen without an answer is one: not now. Having pressed
    /// Install is another.
    fn answer_by_leaving(&mut self) {
        for index in 0..COMPONENTS.len() {
            let state = &mut self.states[index];
            let was_asked = std::mem::take(&mut state.is_asked);
            if state.place.is_ok() {
                // Read by now; what went wrong stays for the next look.
                state.note = None;
            } else if was_asked && !state.is_wanted {
                self.decline(index);
            }
        }
    }

    /// Runs the install command on the screen, unless it is no longer the one
    /// to run: a tool may have moved since.
    fn install(&mut self, index: usize) {
        self.states[index].is_wanted = true;
        let shown = self.states[index].place.clone();
        self.look_for(index);
        let state = &mut self.states[index];
        let Err(Way::Run(command)) = &state.place else {
            return;
        };
        if state.place != shown {
            state.note = Some(Note::new(
                MenuInk::Warning,
                "Nothing was installed. The install command changed since it was shown. Check the \
                 new command above, then press Install again.",
            ));
        } else if state.install.is_none() {
            let folder = self.file.as_deref().and_then(Path::parent);
            let log = folder
                .map_or_else(std::env::temp_dir, Path::to_owned)
                .join(format!("install-{}.log", COMPONENTS[index].id));
            state.install = Some(Install::start(command.clone(), log));
            state.has_failed = false;
            state.note = None;
            state.is_asked = false;
        }
    }

    /// Has the plugin that uses component `index` start it from where it is.
    fn set_up(&mut self, index: usize, client: &SpatialApiClient) {
        let state = &mut self.states[index];
        let (Some(setup), Ok(path)) = (&COMPONENTS[index].setup, &state.place) else {
            return;
        };
        // Another computer's plugins would look for this path over there.
        let Some(path) = path.to_str().filter(|_| client.on_this_computer()) else {
            return;
        };
        let (client, command) = (client.clone(), command_line(&[path.to_owned()]));
        let (send, saving) = bounded(1);
        std::thread::spawn(move || {
            let _ = send.send(fill_setting(
                &client,
                setup.plugin_id,
                setup.setting,
                command,
            ));
        });
        state.saving = Some(saving);
        state.note = None;
    }

    /// Every component, or when `asking` those there is something to do about.
    /// The plugins say they miss those that `is_missed` names.
    fn rows(&self, asking: bool, is_missed: impl Fn(&Component) -> bool) -> Vec<ComponentRow> {
        (0..COMPONENTS.len())
            .filter(|&index| {
                let state = &self.states[index];
                !asking || state.place.is_err() || state.is_asked || state.note.is_some()
            })
            .map(|index| self.row(index, asking, is_missed(&COMPONENTS[index])))
            .collect()
    }

    fn row(&self, index: usize, asking: bool, is_missed: bool) -> ComponentRow {
        use ComponentAction::{CopyCommand, GetTool, Install, NotNow, OpenPage, SetUp};

        let (component, state) = (&COMPONENTS[index], &self.states[index]);
        // One that only plugins use may run from anywhere.
        let may_run = component.setup.is_some() && !is_missed;
        let (status, status_ink) = match &state.place {
            _ if state.install.is_some() => ("Installing", MenuInk::Info),
            Ok(_) => ("Installed", MenuInk::Ok),
            Err(Way::Never(_)) => ("Not available", MenuInk::MUTED),
            Err(_) if state.has_failed => ("Install failed", MenuInk::Error),
            Err(_) if may_run => (NOT_FOUND, MenuInk::MUTED),
            Err(_) => ("Not installed", MenuInk::Warning),
        };
        let note = state.note.clone();
        let mut note = note.unwrap_or_else(|| Note::new(MenuInk::Info, ""));
        let cost = self.machine.installer(component).map_or("", |it| it.note);
        let (mut about, mut command, mut actions) = (String::new(), String::new(), Vec::new());
        let mut offer = |action, label: &str| actions.push((action, label.to_owned()));
        match &state.place {
            Err(Way::Run(install)) => {
                let password = if install[0] == PKEXEC {
                    " Your system asks for your password first."
                } else {
                    ""
                };
                about = format!("Install runs the command below.{password} {cost}");
                command = command_line(install);
                offer(Install, "Install");
                offer(CopyCommand, "Copy command");
            }
            Err(Way::Type(install)) => {
                about =
                    format!("Run the command below in a terminal, then press Check again. {cost}");
                command = command_line(install);
                offer(CopyCommand, "Copy command");
            }
            Err(Way::Get(helper)) => {
                about = cost.to_owned();
                note = Note::new(
                    MenuInk::Warning,
                    format!(
                        "To install this, you first need a program called {}. Get it from {}, \
                         then press Check again.",
                        helper.name, helper.page
                    ),
                );
                offer(GetTool, &format!("Get {}", helper.name));
            }
            Err(Way::Page) => {
                about = "The viewer has no install command for this system. The web page has the \
                         options."
                    .to_owned();
            }
            Err(Way::Never(reason)) => about = (*reason).to_owned(),
            Ok(path) => {
                if let (Some(setup), Some(path), false) =
                    (&component.setup, path.to_str(), state.is_set_up)
                {
                    let (plugin, name) = (setup.plugin_name, component.name);
                    about = format!(
                        "{plugin} can start it when it needs it. The button below saves this \
                         command in its settings."
                    );
                    command = command_line(&[path.to_owned()]);
                    if state.saving.is_none() {
                        offer(SetUp, &format!("Let {plugin} start {name}"));
                    }
                }
            }
        }
        if status == NOT_FOUND {
            about =
                format!("If you run it from a folder of your own, nothing is needed here. {about}");
        }
        if state.place.is_err() {
            offer(OpenPage, "Open web page");
            if asking && !self.declined.contains(component.id) {
                offer(NotNow, "Not now");
            }
        }
        if let Some(install) = &state.install {
            actions.clear();
            about = "You can close this page while it runs. It can't be stopped from here: \
                     stopping an installer halfway can leave broken files behind."
                .to_owned();
            let seconds = install.elapsed.as_secs();
            let time = format!("Installing ({}:{:02})", seconds / 60, seconds % 60);
            note = Note::new(MenuInk::Info, time);
            // Always a line, so the keys below stay where they are.
            note.output = install.line.clone();
            if note.output.is_empty() {
                note.output.push_str("Starting");
            }
        }
        ComponentRow {
            id: component.id,
            name: component.name.to_owned(),
            status: status.to_owned(),
            status_ink,
            used_for: component.used_for.to_owned(),
            about: about.trim_end().to_owned(),
            command,
            note: note.text,
            note_ink: note.ink,
            output: note.output,
            actions,
        }
    }
}

/// The status of a component that nobody said is missing.
const NOT_FOUND: &str = "Not found";

fn on_screen(menu: &PauseMenuState) -> bool {
    menu.paused && menu.screen == PauseScreen::Components
}

fn index_of(id: &str) -> Option<usize> {
    COMPONENTS.iter().position(|component| component.id == id)
}

pub(crate) struct ComponentsPlugin;

impl Plugin for ComponentsPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(spatial_viewer_ui::ComponentsPagePlugin)
            .add_systems(
                Update,
                (
                    notice_needs,
                    answer_requests,
                    follow_work,
                    ask_about_missing,
                    show_components,
                )
                    .chain()
                    .run_if(resource_exists::<Components>),
            );
    }
}

/// Notes what on screen, or just pressed, needs a component. Has the videos
/// read again once FFmpeg is there.
fn notice_needs(
    mut components: ResMut<Components>,
    scene: Res<ExplorerScene>,
    loading: Option<ResMut<ImageLoadingState>>,
    mut panel: ResMut<ControlPanelState>,
    mut notices: ResMut<ViewerNotices>,
) {
    let runs_plugins = scene.client.on_this_computer();
    if components.machine.runs_plugins != runs_plugins {
        components.machine.runs_plugins = runs_plugins;
        components.look();
    }
    if std::mem::take(&mut components.video_was_stopped) {
        notices.post(VIDEOS_NEED_FFMPEG);
        components.need(FFMPEG);
    }
    let points = scene.projection.points.iter();
    let mut videos = points.filter(|point| point.media_type == "video");
    if std::mem::take(&mut components.videos_to_retry) {
        if let Some(mut loading) = loading {
            videos.for_each(|video| loading.broken.retry(video.image_id));
        }
    } else if scene.is_changed() && videos.next().is_some() {
        components.need(FFMPEG);
    }
    if panel.is_changed() {
        let missing = panel.missing_components();
        for (index, component) in COMPONENTS.iter().enumerate() {
            // What another computer lacks is not this one's to install.
            if runs_plugins && missing.contains(&component.id) {
                components.need(index);
            } else if component.setup.is_some() {
                components.states[index].is_needed = false;
            }
        }
        let pressed = panel.bypass_change_detection().take_component_request();
        components.pressed = pressed.as_deref().and_then(index_of);
        if let Some(index) = components.pressed.take_if(|_| !runs_plugins) {
            let name = COMPONENTS[index].name;
            notices.post(format!("{name} is not installed. {PLUGINS_ELSEWHERE}"));
        }
    }
}

/// Runs the keys pressed on the screen.
fn answer_requests(
    mut components: ResMut<Components>,
    mut page: ResMut<ComponentsPage>,
    mut menu: ResMut<PauseMenuState>,
    scene: Res<ExplorerScene>,
    mut clipboard: NonSendMut<ClipboardHandle>,
    mut notices: ResMut<ViewerNotices>,
) {
    let requests = page.bypass_change_detection().take_requests();
    if requests.contains(&ComponentsRequest::CheckAgain) || menu.is_changed() && on_screen(&menu) {
        components.look();
    }
    for request in requests {
        let ComponentsRequest::Row(id, action) = request else {
            continue;
        };
        let index = index_of(id).expect("a row is a component's");
        match (action, &components.states[index].place) {
            (ComponentAction::Install, _) => components.install(index),
            (ComponentAction::SetUp, _) => components.set_up(index, &scene.client),
            (ComponentAction::GetTool, Err(Way::Get(helper))) => {
                open_url_in_browser(&format!("https://{}", helper.page));
            }
            (ComponentAction::CopyCommand, Err(Way::Run(command) | Way::Type(command))) => {
                let command = for_terminal(command);
                clipboard.copy(&command);
                notices.post(format!("Copied {command}"));
            }
            (ComponentAction::GetTool | ComponentAction::CopyCommand, _) => {}
            (ComponentAction::OpenPage, _) => open_url_in_browser(COMPONENTS[index].page),
            (ComponentAction::NotNow, _) => {
                components.decline(index);
                let mut states = components.states.iter();
                let is_done = !states.any(|state| state.is_asked || state.install.is_some());
                if menu.components_over_scene && is_done {
                    menu.resume();
                }
            }
        }
    }
    if !on_screen(&menu) {
        components.answer_by_leaving();
    }
}

/// Takes in how installs and saved settings end.
fn follow_work(
    mut components: ResMut<Components>,
    mut notices: ResMut<ViewerNotices>,
    menu: Res<PauseMenuState>,
) {
    for (index, component) in COMPONENTS.iter().enumerate() {
        let state = &mut components.states[index];
        if let Some(saved) = state.saving.as_ref().and_then(|it| it.try_recv().ok()) {
            state.saving = None;
            state.is_set_up = saved.is_ok();
            state.note = Some(match saved {
                Ok(None) => Note::new(MenuInk::Ok, component.ready),
                Ok(Some(replaced)) => Note {
                    output: format!("The command it replaces: {}", readable_start(&replaced)),
                    ..Note::new(MenuInk::Ok, component.ready)
                },
                Err(error) => Note {
                    output: readable_start(&error),
                    ..Note::new(MenuInk::Error, "The setting could not be saved. Try again.")
                },
            });
        }
        let Some(result) = state.install.as_mut().and_then(Install::ended) else {
            continue;
        };
        state.install = None;
        #[cfg(windows)]
        crate::component_install::adopt_new_path_folders();
        let has_failed = matches!(result, Err(Failure::Failed(_)));
        let found = components.machine.place(component);
        let state = &mut components.states[index];
        state.has_failed = has_failed;
        state.leftover = found.ok().filter(|_| has_failed).as_deref().map(written);
        let has_leftover = state.leftover.is_some();
        components.look_for(index);
        let is_here = components.states[index].place.is_ok();
        let note = if !is_here {
            let installer = components.machine.installer(component);
            let hint = if has_leftover {
                "Some of its files are there, but may be incomplete."
            } else {
                installer.map_or("", |installer| installer.hint)
            };
            failed(component, hint, result)
        } else if let Some(setup) = &component.setup {
            let plugin = setup.plugin_name;
            let next = format!("One step is left: let {plugin} start it with the button below.");
            Note::new(MenuInk::Ok, next)
        } else {
            Note::new(MenuInk::Ok, component.ready)
        };
        let ending = if is_here {
            "installed"
        } else {
            "not installed"
        };
        println!(
            "{} is {ending}. {} {}",
            component.name, note.text, note.output
        );
        if !on_screen(&menu) {
            notices.post(format!(
                "{} is {ending}. Open Menu > Settings > Components for more.",
                component.name
            ));
        }
        components.states[index].note = Some(note);
    }
}

/// What to say when `component` is not there after its installer ended.
fn failed(component: &Component, hint: &str, result: Result<(), Failure>) -> Note {
    let output =
        match result {
            Err(Failure::Dismissed) => return Note::new(
                MenuInk::SECONDARY,
                "You closed the password prompt, so nothing was installed. Press Install to try \
                 again.",
            ),
            Err(Failure::Failed(output)) => output,
            Ok(()) => format!(
                "The installer finished, but {} was not found. Restarting the viewer may help.",
                component.programs.join(" and ")
            ),
        };
    let text = format!(
        "{} could not be installed. Try again, or copy the command and run it in a \
         terminal.\n{hint}",
        component.name
    );
    Note {
        output,
        ..Note::new(MenuInk::Error, text.trim_end())
    }
}

/// Opens the screen once something needs a component the user has not
/// answered about. It pauses the viewer, loading included, so it waits for
/// the pictures in view and for the user to be doing nothing else.
#[allow(clippy::too_many_arguments)]
fn ask_about_missing(
    mut components: ResMut<Components>,
    mut menu: ResMut<PauseMenuState>,
    stats: Res<BillboardStats>,
    time: Res<Time<Real>>,
    mut settled: Local<f32>,
    mut waited: Local<f32>,
    input: ControlInput,
    capture: Res<UiInputCapture>,
    morph: Res<ImageMorph>,
    mouse: Res<ButtonInput<MouseButton>>,
) {
    if let Some(index) = components.pressed.take() {
        // Nothing is asked about the others, so leaving says nothing of them.
        components.states[index].is_asked = true;
        menu.open_components(true);
        return;
    }
    let is_busy = menu.paused
        || menu.discovering()
        || capture.context_menu_open
        || morph.is_displacing()
        || input.typing()
        || mouse.get_pressed().next().is_some();
    if is_busy || !(0..COMPONENTS.len()).any(|index| components.is_unanswered(index)) {
        (*settled, *waited) = (0.0, 0.0);
        return;
    }
    let is_loading = stats.in_flight + stats.schedulable_pending > 0;
    *waited += time.delta_secs();
    *settled = if is_loading {
        0.0
    } else {
        *settled + time.delta_secs()
    };
    if *settled >= SETTLED_SECONDS || *waited >= PATIENCE_SECONDS {
        for index in 0..COMPONENTS.len() {
            components.states[index].is_asked = components.is_unanswered(index);
        }
        menu.open_components(true);
    }
}

/// Draws the state on the screen.
fn show_components(
    components: Res<Components>,
    mut page: ResMut<ComponentsPage>,
    menu: Res<PauseMenuState>,
    panel: Res<ControlPanelState>,
    hud: Res<SessionHudState>,
) {
    if !on_screen(&menu) {
        return;
    }
    let missing = panel.missing_components();
    let tasks = hud.tasks.iter().flat_map(|summary| &summary.tasks);
    let reasons: Vec<_> = tasks.filter_map(|task| task.reason.as_deref()).collect();
    let is_missed = |component: &Component| {
        let reason = format!("{} is not installed", component.name);
        missing.contains(&component.id) || reasons.contains(&reason.as_str())
    };
    let asking = menu.components_over_scene;
    let intro = if asking && components.states.iter().any(|state| state.place.is_err()) {
        "Some features need programs that are not on this computer. Do you want to install them? \
         You can also do it later from Menu > Settings > Components."
    } else {
        "Optional programs the viewer uses. Nothing is installed until you press Install."
    };
    let rows = components.rows(asking, is_missed);
    if page.intro != intro || page.rows != rows {
        page.intro = intro.to_owned();
        page.rows = rows;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use spatial_viewer_ui::{
        Action, ComponentsKey, ControlBindings, ControlInputState, Input, TypingFocus,
        ViewerUiButton,
    };

    use super::*;
    use crate::ffmpeg_pipe::test_support::TempDirGuard;

    const MEDIA_INDEX: usize = 1;
    /// The full paths of the programs on a pretend machine.
    type Programs = Arc<Mutex<Vec<String>>>;

    fn programs(paths: &[&str]) -> Programs {
        Arc::new(Mutex::new(paths.iter().map(|&path| path.into()).collect()))
    }

    fn machine(system: System, distros: &[&str], programs: &Programs) -> Machine {
        let programs = programs.clone();
        Machine {
            system,
            distros: distros.iter().map(|name| (*name).to_owned()).collect(),
            runs_plugins: true,
            find: Box::new(move |program, _| {
                let programs = programs.lock().unwrap();
                let name = format!("/{program}");
                let mut paths = programs.iter();
                paths
                    .find(|path| *path == program || path.ends_with(&name))
                    .map(PathBuf::from)
            }),
        }
    }

    fn way(index: usize, system: System, distros: &[&str], paths: &[&str]) -> Way {
        let machine = machine(system, distros, &programs(paths));
        machine.place(&COMPONENTS[index]).unwrap_err()
    }

    fn command(text: &str) -> Vec<String> {
        text.split(' ').map(str::to_owned).collect()
    }

    #[test]
    fn each_system_gets_its_own_ffmpeg_command() {
        const PKEXEC_ALONE: &str = "/usr/bin/pkexec --disable-internal-agent";
        for (distros, tool, args) in [
            (
                &["cachyos", "arch"][..],
                "/usr/bin/pacman",
                "-S --needed --noconfirm ffmpeg",
            ),
            (
                &["linuxmint", "ubuntu", "debian"],
                "/usr/bin/apt-get",
                "install -y ffmpeg",
            ),
            (&["fedora"], "/usr/bin/dnf", "install -y ffmpeg-free"),
            (
                &["opensuse-tumbleweed", "opensuse", "suse"],
                "/usr/bin/zypper",
                "--non-interactive install --capability ffmpeg",
            ),
        ] {
            let on = |paths: &[&str]| way(FFMPEG, System::Linux, distros, paths);
            let run = command(&format!("{PKEXEC_ALONE} {tool} {args}"));
            assert_eq!(for_terminal(&run), format!("sudo {tool} {args}"));
            assert_eq!(on(&[PKEXEC, tool]), Way::Run(run));
            // Without a way to ask for the password, the user runs it.
            let typed = command(&format!("sudo {tool} {args}"));
            assert_eq!(on(&[tool]), Way::Type(typed));
            // A name alone does not make a package manager.
            let elsewhere = tool.replace("/usr/bin", "/tmp");
            assert_eq!(on(&[PKEXEC, &elsewhere]), Way::Page);
        }
        assert_eq!(way(FFMPEG, System::Linux, &["nixos"], &[PKEXEC]), Way::Page);
        assert_eq!(
            way(FFMPEG, System::MacOs, &[], &["/opt/homebrew/bin/brew"]),
            Way::Run(command("/opt/homebrew/bin/brew install ffmpeg"))
        );
        assert_eq!(
            way(FFMPEG, System::Windows, &[], &["/apps/winget"]),
            Way::Run(command(
                "/apps/winget install --exact --source winget --accept-package-agreements \
                 --accept-source-agreements --disable-interactivity --id Gyan.FFmpeg"
            ))
        );
    }

    #[test]
    fn media_index_installs_from_its_repository_where_the_plugins_run() {
        let on = |system, paths: &[&str]| way(MEDIA_INDEX, system, &["arch"], paths);
        let source = "media-index[gpu] @ git+https://github.com/poipoi300/media-index";
        let run = ["/home/me/.local/bin/uv", "tool", "install", source];
        assert_eq!(
            on(System::Linux, &["/home/me/.local/bin/uv"]),
            Way::Run(run.map(str::to_owned).to_vec())
        );
        assert!(matches!(on(System::Linux, &[]), Way::Get(helper) if helper.name == "uv"));
        for system in [System::Windows, System::MacOs] {
            assert!(matches!(
                way(MEDIA_INDEX, system, &[], &["/uv"]),
                Way::Never(_)
            ));
        }
        let mut machine = machine(System::Linux, &[], &programs(&["/uv", "/media-index"]));
        assert!(machine.place(&COMPONENTS[MEDIA_INDEX]).is_ok());
        machine.runs_plugins = false;
        let elsewhere = machine.place(&COMPONENTS[MEDIA_INDEX]);
        assert!(matches!(elsewhere, Err(Way::Never(_))));
    }

    #[test]
    fn distributions_are_read_nearest_first() {
        let release = "NAME=\"Linux Mint\"\nID=linuxmint\nID_LIKE=\"ubuntu debian\"\nVERSION_ID=22";
        assert_eq!(distro_names(release), ["linuxmint", "ubuntu", "debian"]);
        assert_eq!(distro_names("ID='arch'"), ["arch"]);
        assert!(distro_names("VERSION_ID=1").is_empty());
    }

    /// A viewer showing a video, on a pretend machine with `programs`.
    struct Viewer {
        app: App,
        folder: TempDirGuard,
        programs: Programs,
    }

    impl Viewer {
        fn new(paths: &[&str]) -> Self {
            Self::again(TempDirGuard::new("components"), programs(paths))
        }

        /// Another session with the same state folder.
        fn again(folder: TempDirGuard, programs: Programs) -> Self {
            let mut scene = crate::tests::test_scene();
            let video = serde_json::json!({
                "image_id": 1, "path": "/m/a.mp4", "position": [0.0, 0.0, 0.0],
                "media_type": "video", "status": "ready", "coordinate_labels": [null, null, null]
            });
            Arc::make_mut(&mut scene.projection).points =
                vec![serde_json::from_value(video).unwrap()];
            let file = folder.path().join(DECLINED_FILE_NAME);
            let machine = machine(System::Linux, &["arch"], &programs);
            let mut app = App::new();
            app.add_plugins((MinimalPlugins, ComponentsPlugin))
                .insert_resource(Components::new(machine, Some(file)))
                .insert_resource(scene)
                .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
                    Duration::from_millis(100),
                ))
                .init_resource::<PauseMenuState>()
                .init_resource::<ControlPanelState>()
                .init_resource::<SessionHudState>()
                .init_resource::<ViewerNotices>()
                .init_resource::<BillboardStats>()
                .init_resource::<UiInputCapture>()
                .init_resource::<ImageMorph>()
                .init_resource::<ControlBindings>()
                .init_resource::<ControlInputState>()
                .init_resource::<TypingFocus>()
                .init_resource::<ButtonInput<KeyCode>>()
                .init_resource::<ButtonInput<MouseButton>>()
                .init_non_send_resource::<ClipboardHandle>();
            // The key of the row the tests press.
            let install = ComponentsKey::Row(MEDIA_INDEX, ComponentAction::Install);
            app.world_mut()
                .spawn((Button, ViewerUiButton::Components(install)));
            Self {
                app,
                folder,
                programs,
            }
        }

        fn wait(&mut self, seconds: f32) {
            for _ in 0..(seconds * 10.0).round() as usize {
                self.app.update();
            }
        }

        fn get<R: Resource>(&mut self) -> Mut<'_, R> {
            self.app.world_mut().resource_mut::<R>()
        }

        #[cfg(unix)]
        fn state(&mut self, index: usize) -> &mut State {
            &mut self
                .app
                .world_mut()
                .resource_mut::<Components>()
                .into_inner()
                .states[index]
        }

        #[cfg(unix)]
        fn frame_time(&mut self, milliseconds: u64) {
            let frame = Duration::from_millis(milliseconds);
            self.app
                .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(frame));
        }

        /// The panel of a layout that misses `component`.
        fn show_panel(&mut self, component: &str) {
            let key = serde_json::json!({
                "kind": "local_action", "id": "set_up", "label": "Set up",
                "action": {"kind": "missing_component", "component": component}
            });
            let panel = serde_json::json!({"revision": 1, "title": "Panel", "widgets": [key]});
            let panel = serde_json::from_value(panel).unwrap();
            self.get::<ControlPanelState>().apply_panel(panel, 0, 0);
        }

        /// Lets the running installer end.
        #[cfg(unix)]
        fn finish_install(&mut self) {
            while self.state(MEDIA_INDEX).install.is_some() {
                self.app.update();
                std::thread::sleep(Duration::from_millis(5));
            }
        }

        fn is_open(&mut self) -> bool {
            on_screen(&self.get::<PauseMenuState>())
        }

        fn row(&mut self, index: usize) -> ComponentRow {
            self.app.update();
            self.get::<ComponentsPage>().rows[index].clone()
        }

        /// A click on Install for media-index: pressed in one frame, let go in
        /// the next.
        #[cfg(unix)]
        fn click_install(&mut self) {
            for pointer in [Interaction::Pressed, Interaction::Hovered] {
                let world = self.app.world_mut();
                let mut keys = world.query_filtered::<&mut Interaction, With<Button>>();
                *keys.single_mut(world).unwrap() = pointer;
                self.app.update();
            }
        }

        fn leave(&mut self) {
            self.get::<PauseMenuState>().escape_pressed();
            self.wait(0.2);
        }
    }

    #[test]
    fn the_user_is_asked_once_and_only_when_doing_nothing_else() {
        let mut viewer = Viewer::new(&[]);
        let look = ControlBindings::default()
            .chords(Action::Look)
            .find_map(|chord| match chord.input {
                Input::Mouse(button) => Some(button),
                _ => None,
            })
            .expect("a mouse button looks around");
        viewer.get::<ButtonInput<MouseButton>>().press(look);
        viewer.wait(12.0);
        assert!(!viewer.is_open(), "looking around");
        viewer.get::<ButtonInput<MouseButton>>().release(look);
        viewer.get::<UiInputCapture>().context_menu_open = true;
        viewer.wait(12.0);
        assert!(!viewer.is_open(), "a context menu is open");
        viewer.get::<UiInputCapture>().context_menu_open = false;
        viewer.get::<BillboardStats>().in_flight = 1;
        viewer.wait(5.0);
        assert!(!viewer.is_open(), "pictures load");
        viewer.get::<BillboardStats>().in_flight = 0;
        viewer.wait(1.5);
        assert!(viewer.is_open());
        let rows = viewer.get::<ComponentsPage>().rows.clone();
        let listed: Vec<_> = rows.iter().map(|row| row.id).collect();
        assert_eq!(listed, ["ffmpeg", "media-index"]);

        viewer.leave();
        viewer.wait(12.0);
        assert!(!viewer.is_open(), "leaving is an answer");

        // Another session: FFmpeg was answered about, media-index was not.
        let mut viewer = Viewer::again(viewer.folder, viewer.programs);
        viewer.wait(12.0);
        assert!(!viewer.is_open());
        viewer.get::<Components>().need(MEDIA_INDEX);
        viewer.wait(1.5);
        assert!(viewer.is_open());
    }

    #[test]
    fn opening_the_screen_for_one_component_answers_for_no_other() {
        let mut viewer = Viewer::new(&[]);
        viewer.app.update();
        viewer.get::<Components>().pressed = Some(MEDIA_INDEX);
        viewer.app.update();
        assert!(viewer.is_open());
        viewer.leave();
        let declined = viewer.get::<Components>().declined.clone();
        assert_eq!(declined, BTreeSet::from(["media-index".to_owned()]));
    }

    /// A pretend `uv` that notes its command in the state folder, then does
    /// what `body` says there.
    #[cfg(unix)]
    fn viewer_with_uv(body: &str) -> (Viewer, PathBuf, PathBuf) {
        let mut viewer = Viewer::new(&[]);
        let (uv, ran) = (
            viewer.folder.path().join("uv"),
            viewer.folder.path().join("ran"),
        );
        let folder = viewer.folder.path().display();
        let script = format!("#!/bin/sh\ncd '{folder}'\necho \"$*\" >> ran\n{body}\n");
        crate::ffmpeg_pipe::test_support::write_script(&uv, &script);
        let path = uv.to_str().unwrap().to_owned();
        viewer.programs.lock().unwrap().push(path);
        viewer.get::<Components>().look();
        (viewer, uv, ran)
    }

    #[cfg(unix)]
    #[test]
    fn a_click_as_the_screen_opens_installs_nothing() {
        let (mut viewer, _, ran) = viewer_with_uv("");
        while !viewer.is_open() {
            viewer.app.update();
        }
        // The frame it is handled in may be a slow one.
        viewer.wait(0.3);
        viewer.frame_time(1000);
        viewer.click_install();
        viewer.frame_time(100);
        viewer.wait(1.0);
        assert!(viewer.state(MEDIA_INDEX).install.is_none() && !ran.exists());

        // One that was meant for it.
        viewer.wait(1.0);
        viewer.click_install();
        assert!(viewer.state(MEDIA_INDEX).install.is_some());
        // The other can be installed meanwhile.
        assert!(viewer.state(FFMPEG).install.is_none());
        let found = viewer.programs.clone();
        found
            .lock()
            .unwrap()
            .push("/home/me/my tools/media-index".into());
        viewer.finish_install();
        let command = fs::read_to_string(ran).unwrap();
        assert!(command.starts_with("tool install media-index[gpu] @ git+"));

        // The plugin is told nothing until the user says so.
        let row = viewer.row(MEDIA_INDEX);
        assert_eq!(row.status, "Installed");
        assert_eq!(row.command, "'/home/me/my tools/media-index'");
        let let_it = "Let Embeddings start media-index".to_owned();
        assert_eq!(row.actions, [(ComponentAction::SetUp, let_it)]);
        assert!(viewer.state(MEDIA_INDEX).saving.is_none());
        let remote = SpatialApiClient::new("http://192.0.2.10:8766");
        viewer.get::<Components>().set_up(MEDIA_INDEX, &remote);
        assert!(viewer.state(MEDIA_INDEX).saving.is_none());
    }

    #[cfg(unix)]
    #[test]
    fn a_command_that_changed_since_it_was_shown_is_shown_again() {
        let (mut viewer, uv, ran) = viewer_with_uv("");
        viewer.get::<PauseMenuState>().open_components(false);
        viewer.wait(2.0);
        let moved = uv.with_file_name("moved").join("uv");
        let moved = moved.to_str().unwrap().to_owned();
        *viewer.programs.lock().unwrap() = vec![moved.clone()];
        viewer.click_install();
        let row = viewer.row(MEDIA_INDEX);
        assert!(viewer.state(MEDIA_INDEX).install.is_none() && !ran.exists());
        assert!(row.command.starts_with(&moved), "{}", row.command);
        assert!(row.note.starts_with("Nothing was installed."));
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_install_shows_as_failed_whatever_it_left() {
        for (end, says) in [("exit 1", "(exit status: 1)"), ("kill -9 $$", "(signal: 9")] {
            let body = format!("[ -e whole ] && exit\nprintf half > media-index\n{end}");
            let (mut viewer, _, _) = viewer_with_uv(&body);
            let there = viewer.folder.path().join("media-index");
            let path = there.to_str().unwrap().to_owned();
            viewer.programs.lock().unwrap().push(path);
            let find = std::mem::replace(
                &mut viewer.get::<Components>().machine.find,
                Box::new(|_, _| None),
            );
            viewer.get::<Components>().machine.find = Box::new(move |program, beyond_path| {
                find(program, beyond_path).filter(|path| path.exists())
            });
            viewer.get::<Components>().look();
            viewer.get::<PauseMenuState>().open_components(false);
            viewer.wait(2.0);
            viewer.click_install();
            viewer.finish_install();
            // Looking again finds the same half.
            viewer.get::<Components>().look();
            let row = viewer.row(MEDIA_INDEX);
            assert_eq!(row.status, "Install failed");
            assert!(row.note.contains("may be incomplete"), "{}", row.note);
            assert!(row.output.starts_with(says), "{}", row.output);
            assert_eq!(row.actions[0].0, ComponentAction::Install);

            // One that goes well, though it finds nothing left to write.
            fs::write(viewer.folder.path().join("whole"), "").unwrap();
            viewer.wait(2.0);
            viewer.click_install();
            viewer.finish_install();
            assert_eq!(viewer.row(MEDIA_INDEX).status, "Installed");
        }
    }

    #[cfg(unix)]
    #[test]
    fn having_pressed_install_the_user_is_not_asked_again() {
        for body in ["sleep 1", "exit 1"] {
            let (mut viewer, _, ran) = viewer_with_uv(body);
            viewer.get::<ExplorerScene>().projection = Arc::default();
            viewer.show_panel("media-index");
            viewer.wait(4.0);
            assert!(viewer.is_open());
            viewer.click_install();
            if body == "exit 1" {
                viewer.finish_install();
                assert_eq!(viewer.row(MEDIA_INDEX).status, "Install failed");
            }
            viewer.leave();
            viewer.wait(12.0);
            assert!(!viewer.is_open(), "{body}");
            // Nor does it count as a refusal to look at how it goes.
            viewer.get::<Components>().pressed = Some(MEDIA_INDEX);
            viewer.wait(0.1);
            viewer.leave();
            viewer.finish_install();
            assert!(viewer.get::<Components>().declined.is_empty(), "{body}");
            assert!(ran.exists());
        }
    }

    #[test]
    fn a_server_elsewhere_does_not_say_what_to_install_here() {
        for (server, asks) in [
            ("http://192.0.2.10:8766", false),
            ("http://127.0.0.1:8766", true),
        ] {
            let mut viewer = Viewer::new(&[]);
            let mut scene = viewer.get::<ExplorerScene>();
            scene.projection = Arc::default();
            scene.client = SpatialApiClient::new(server);
            viewer.show_panel("ffmpeg");
            viewer.wait(3.0);
            assert_eq!(viewer.is_open(), asks, "{server}");
        }
    }

    #[test]
    fn only_a_component_a_plugin_misses_is_called_not_installed() {
        const MAY_RUN: &str = "If you run it from a folder of your own, nothing is needed here.";
        let mut viewer = Viewer::new(&["/bin/uv"]);
        viewer.get::<PauseMenuState>().open_components(false);
        let row = viewer.row(MEDIA_INDEX);
        assert_eq!(
            (&*row.status, row.status_ink),
            ("Not found", MenuInk::MUTED)
        );
        assert!(row.about.starts_with(MAY_RUN), "{}", row.about);
        assert_eq!(row.actions[0].0, ComponentAction::Install);
        // The viewer starts FFmpeg itself, and only from `PATH`.
        assert_eq!(viewer.row(FFMPEG).status, "Not installed");

        // By its layout's panel, or by its task on any other layout.
        viewer.show_panel("media-index");
        let row = viewer.row(MEDIA_INDEX);
        assert_eq!(row.status, "Not installed");
        assert!(!row.about.contains(MAY_RUN));
        viewer.show_panel("");
        assert_eq!(viewer.row(MEDIA_INDEX).status, "Not found");
        assert!(!viewer.get::<Components>().is_unanswered(MEDIA_INDEX));
        viewer.get::<SessionHudState>().tasks = Some(spatial_api::TaskSummary {
            tasks: vec![spatial_api::TaskEntry {
                reason: Some("media-index is not installed".to_owned()),
                ..default()
            }],
            ..default()
        });
        assert_eq!(viewer.row(MEDIA_INDEX).status, "Not installed");
    }

    #[test]
    fn text_from_the_server_is_cut_and_cleaned() {
        let mut viewer = Viewer::new(&["/bin/media-index"]);
        viewer.get::<PauseMenuState>().open_components(false);
        let foreign = format!("a\u{202e}b\n\nPress this: {}", "c".repeat(9000));
        for answer in [Ok(Some(foreign.clone())), Err(foreign)] {
            let (send, saving) = bounded(1);
            send.send(answer).unwrap();
            viewer.get::<Components>().states[MEDIA_INDEX].saving = Some(saving);
            let row = viewer.row(MEDIA_INDEX);
            assert!(row.output.contains("ab Press this: ccc"), "{}", row.output);
            assert!(row.note.len() + row.output.len() < 260);
        }
    }

    #[test]
    fn a_plugin_on_another_computer_is_not_given_a_program_of_this_one() {
        let mut viewer = Viewer::new(&["/bin/uv"]);
        viewer.get::<ExplorerScene>().client = SpatialApiClient::new("http://192.0.2.10:8766");
        viewer.get::<PauseMenuState>().open_components(false);
        let row = viewer.row(MEDIA_INDEX);
        assert_eq!(row.status, "Not available");
        let actions: Vec<_> = row.actions.iter().map(|(action, _)| *action).collect();
        assert_eq!(actions, [ComponentAction::OpenPage]);
        // FFmpeg is the viewer's own.
        assert_eq!(viewer.row(FFMPEG).status, "Not installed");
    }

    #[test]
    fn ffmpeg_needs_both_its_programs_and_brings_the_videos_back() {
        let mut viewer = Viewer::new(&["/bin/ffmpeg"]);
        let mut components = viewer.get::<Components>();
        assert!(components.stops_video());
        components.look();
        assert!(!components.videos_to_retry);
        let programs = viewer.programs.clone();
        programs.lock().unwrap().push("/bin/ffprobe".into());
        let mut components = viewer.get::<Components>();
        components.look();
        assert!(components.videos_to_retry && !components.stops_video());
    }

    #[test]
    fn a_closed_password_prompt_is_no_error() {
        let ffmpeg = &COMPONENTS[FFMPEG];
        let dismissed = failed(ffmpeg, "", Err(Failure::Dismissed));
        assert_eq!(dismissed.ink, MenuInk::SECONDARY);
        let broken = failed(ffmpeg, "A hint.", Err(Failure::Failed("no space".into())));
        assert_eq!(broken.ink, MenuInk::Error);
        assert!(
            broken.text.ends_with("terminal.\nA hint."),
            "{}",
            broken.text
        );
        assert_eq!(broken.output, "no space");
    }
}
