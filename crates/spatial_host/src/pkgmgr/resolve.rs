//! Deterministic newest-first dependency resolution with backtracking.
//!
//! One version of each plugin is selected for the whole graph. Candidates are
//! tried newest first; a candidate whose dependencies cannot be satisfied
//! together with everything already chosen is abandoned and the next older
//! one is tried. Plugins that are already installed are preferred over newer
//! releases unless an update was asked for, so installing one plugin never
//! moves another.
//!
//! A bundled `builtin:` plugin that declares an `update_source` resolves its
//! releases from that repository, only ever moving forward from the bundled
//! (or already installed) version; its bundled copy is the fallback that needs
//! nothing installed.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use anyhow::{anyhow, Error};
use semver::{Version, VersionReq};
use spatial_plugin_protocol::{CanonicalPluginId, LockedPlugin, PluginManifest, VersionTag};

use super::fetch::{PluginSource, RemoteTag, Spec};

type Id = CanonicalPluginId;

/// An installed plugin together with its manifest.
#[derive(Debug, Clone)]
pub struct LockedNode {
    pub entry: LockedPlugin,
    pub manifest: PluginManifest,
}

/// A selected version of one plugin.
#[derive(Debug, Clone)]
pub struct Node {
    pub id: Id,
    pub version: Version,
    pub tag: String,
    pub sha: String,
    pub manifest: PluginManifest,
    pub manifest_sha256: String,
    /// The path of requirers that first asked for this plugin.
    pub chain: Vec<String>,
    /// Kept exactly as installed.
    pub locked: bool,
    /// The bundled copy of a `builtin:` plugin: nothing to install.
    pub bundled: bool,
}

/// A plugin bundled with the host.
#[derive(Debug, Clone)]
pub struct Bundled {
    pub manifest: PluginManifest,
    /// Repository its updates come from, when it opts into updates.
    pub source: Option<Id>,
}

pub struct Request<'a> {
    pub source: &'a dyn PluginSource,
    pub requested: Option<Spec>,
    pub locked: &'a [LockedNode],
    pub update_all: bool,
    /// The active versions of the `builtin:` plugins.
    pub builtins: &'a BTreeMap<Id, Version>,
    /// The bundled copies of the `builtin:` plugins.
    pub bundled: &'a BTreeMap<Id, Bundled>,
    pub host_api: &'a Version,
    /// `std::env::consts::OS`.
    pub os: &'a str,
}

#[derive(Debug)]
pub struct Resolution {
    pub nodes: BTreeMap<Id, Node>,
    pub roots: BTreeSet<Id>,
}

#[derive(Debug)]
pub enum ResolveError {
    /// No consistent selection exists.
    Conflict(String),
    /// The sources misbehaved or could not be read.
    Failed(Error),
}

impl std::fmt::Display for ResolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Conflict(message) => f.write_str(message),
            Self::Failed(error) => write!(f, "{error:#}"),
        }
    }
}

impl std::error::Error for ResolveError {}

#[derive(Clone)]
struct Req {
    req: VersionReq,
    by: Vec<String>,
}

#[derive(Clone)]
struct State {
    selected: BTreeMap<Id, Node>,
    reqs: BTreeMap<Id, Vec<Req>>,
    pending: BTreeSet<Id>,
}

enum Fail {
    Conflict(String),
    Fatal(Error),
}

impl From<Error> for Fail {
    fn from(error: Error) -> Self {
        Self::Fatal(error)
    }
}

#[derive(Clone)]
struct Candidate {
    tag: String,
    version: Version,
    sha: String,
}

struct Resolver<'a> {
    request: &'a Request<'a>,
    locked: BTreeMap<&'a Id, &'a LockedNode>,
    tags: RefCell<BTreeMap<Id, Vec<RemoteTag>>>,
}

/// Selects one version of every plugin the request and the installed roots
/// need.
pub fn resolve(request: &Request<'_>) -> Result<Resolution, ResolveError> {
    let resolver = Resolver {
        request,
        locked: request
            .locked
            .iter()
            .map(|node| (&node.entry.id, node))
            .collect(),
        tags: RefCell::new(BTreeMap::new()),
    };
    let mut state = State {
        selected: BTreeMap::new(),
        reqs: BTreeMap::new(),
        pending: BTreeSet::new(),
    };
    let mut roots = BTreeSet::new();
    let requested = request.requested.as_ref();
    for node in request.locked.iter().filter(|node| node.entry.root) {
        let id = &node.entry.id;
        if requested.is_some_and(|spec| &spec.id == id) {
            continue;
        }
        let (req, by) = if request.update_all {
            (VersionReq::STAR, "update of all plugins".to_owned())
        } else {
            (
                VersionReq::parse(&format!("={}", node.entry.version))
                    .map_err(|error| ResolveError::Failed(error.into()))?,
                format!("installed {id}@{}", node.entry.version),
            )
        };
        state
            .reqs
            .entry(id.clone())
            .or_default()
            .push(Req { req, by: vec![by] });
        state.pending.insert(id.clone());
        roots.insert(id.clone());
    }
    if request.update_all {
        let updatable = request
            .bundled
            .iter()
            .filter(|(id, bundled)| bundled.source.is_some() && !resolver.locked.contains_key(id));
        for (id, _) in updatable {
            state.reqs.entry(id.clone()).or_default().push(Req {
                req: VersionReq::STAR,
                by: vec!["update of all plugins".to_owned()],
            });
            state.pending.insert(id.clone());
            roots.insert(id.clone());
        }
    }
    if let Some(spec) = requested {
        state.reqs.entry(spec.id.clone()).or_default().push(Req {
            req: spec.req.clone(),
            by: vec!["requested install".to_owned()],
        });
        state.pending.insert(spec.id.clone());
        roots.insert(spec.id.clone());
    }
    // A bundled copy that stays as it is keeps requiring what it declares of
    // the built-ins this change resolves.
    for (id, bundled) in request.bundled {
        if state.pending.contains(id) {
            continue;
        }
        for (key, spec) in &bundled.manifest.dependencies {
            let Ok(dependency) = Id::parse(key) else {
                continue;
            };
            if dependency.is_builtin() && state.pending.contains(&dependency) {
                state.reqs.entry(dependency).or_default().push(Req {
                    req: spec.version.clone(),
                    by: vec![format!("bundled {}", label(id, &bundled.manifest.version))],
                });
            }
        }
    }
    match resolver.solve(state) {
        Ok(done) => {
            check_builtin_requirements(&done.selected, request.builtins, request.bundled)?;
            Ok(Resolution {
                nodes: done.selected,
                roots,
            })
        }
        Err(Fail::Conflict(message)) => Err(ResolveError::Conflict(format!(
            "Cannot resolve plugin dependencies: {message}"
        ))),
        Err(Fail::Fatal(error)) => Err(ResolveError::Failed(error)),
    }
}

/// Checks every requirement on a built-in against the version that will run:
/// the selected one, or the running one when it is not part of the change.
/// Bundled copies that are not part of the change are checked against the
/// built-ins that are.
fn check_builtin_requirements(
    selected: &BTreeMap<Id, Node>,
    builtins: &BTreeMap<Id, Version>,
    bundled: &BTreeMap<Id, Bundled>,
) -> Result<(), ResolveError> {
    let changed = selected
        .values()
        .map(|node| (&node.id, &node.version, &node.manifest, false));
    let unchanged = bundled
        .iter()
        .filter(|(id, _)| !selected.contains_key(id))
        .map(|(id, bundled)| (id, &bundled.manifest.version, &bundled.manifest, true));
    for (id, version, manifest, only_changed) in changed.chain(unchanged) {
        for (key, spec) in &manifest.dependencies {
            let Ok(dependency) = Id::parse(key) else {
                continue;
            };
            if !dependency.is_builtin() || (only_changed && !selected.contains_key(&dependency)) {
                continue;
            }
            let running = selected
                .get(&dependency)
                .map(|chosen| &chosen.version)
                .or_else(|| builtins.get(&dependency));
            if !running.is_some_and(|running| spec.version.matches(running)) {
                return Err(ResolveError::Conflict(format!(
                    "Cannot resolve plugin dependencies: {} requires {dependency} {}",
                    label(id, version),
                    spec.version
                )));
            }
        }
    }
    Ok(())
}

fn label(id: &Id, version: &Version) -> String {
    format!("{id}@{version}")
}

fn precedence(version: &Version) -> (u64, u64, u64, semver::Prerelease) {
    (
        version.major,
        version.minor,
        version.patch,
        version.pre.clone(),
    )
}

impl Resolver<'_> {
    fn fresh(&self, id: &Id) -> bool {
        self.request.update_all
            || self
                .request
                .requested
                .as_ref()
                .is_some_and(|spec| &spec.id == id)
    }

    fn solve(&self, mut state: State) -> Result<State, Fail> {
        let Some(id) = state.pending.pop_first() else {
            return Ok(state);
        };
        let reqs = state.reqs.get(&id).cloned().unwrap_or_default();
        let mut first_failure: Option<String> = None;
        let mut skipped: Vec<String> = Vec::new();

        let installed = self.locked.get(&id).copied();
        if let (false, Some(locked)) = (self.fresh(&id), installed) {
            if reqs
                .iter()
                .all(|req| req.req.matches(&locked.entry.version))
            {
                let node = Node {
                    id: id.clone(),
                    version: locked.entry.version.clone(),
                    tag: String::new(),
                    sha: locked.entry.commit_sha.clone(),
                    manifest: locked.manifest.clone(),
                    manifest_sha256: locked.entry.manifest_sha256.clone(),
                    chain: reqs.first().map(|req| req.by.clone()).unwrap_or_default(),
                    locked: true,
                    bundled: false,
                };
                match self.attempt(&state, node)? {
                    Ok(done) => return Ok(done),
                    Err(message) => {
                        first_failure.get_or_insert(message);
                    }
                }
            }
        }

        // An installed root pinned to its exact version has no other release to try.
        let pinned = installed.is_some_and(|locked| {
            !self.fresh(&id)
                && VersionReq::parse(&format!("={}", locked.entry.version))
                    .is_ok_and(|exact| reqs.iter().any(|req| req.req == exact))
        });
        let remote = if pinned {
            Vec::new()
        } else {
            self.candidates(&id, &reqs)?
        };
        for candidate in remote {
            if !self.fresh(&id)
                && installed.is_some_and(|locked| locked.entry.version == candidate.version)
            {
                continue;
            }
            match self.load(&id, &candidate, &reqs)? {
                Err(reason) => skipped.push(reason),
                Ok(node) => match self.attempt(&state, node)? {
                    Ok(done) => return Ok(done),
                    Err(message) => {
                        first_failure.get_or_insert(message);
                    }
                },
            }
        }

        if let Some(node) = self.baseline(&id, &reqs, installed.is_some()) {
            match self.attempt(&state, node)? {
                Ok(done) => return Ok(done),
                Err(message) => {
                    first_failure.get_or_insert(message);
                }
            }
        }

        Err(Fail::Conflict(first_failure.unwrap_or_else(|| {
            let required: Vec<_> = reqs
                .iter()
                .map(|req| format!("{} (required by {})", req.req, req.by.join(" -> ")))
                .collect();
            let mut message = format!(
                "no usable release of {id} satisfies {}",
                required.join(" and ")
            );
            if !skipped.is_empty() {
                message.push_str(&format!("; skipped: {}", skipped.join(", ")));
            }
            message
        })))
    }

    /// The repository releases of `id` come from: `id` itself, or for a
    /// built-in only the `update_source` its bundled copy declares.
    fn remote<'s>(&'s self, id: &'s Id) -> Result<&'s Id, Fail> {
        if !id.is_builtin() {
            return Ok(id);
        }
        self.request
            .bundled
            .get(id)
            .and_then(|bundled| bundled.source.as_ref())
            .ok_or_else(|| Fail::Fatal(anyhow!("{id} declares no update_source")))
    }

    /// The bundled copy of an un-updated `builtin:` plugin, when it satisfies
    /// every requirement.
    fn baseline(&self, id: &Id, reqs: &[Req], installed: bool) -> Option<Node> {
        let bundled = self.request.bundled.get(id).filter(|_| !installed)?;
        let version = &bundled.manifest.version;
        if !reqs.iter().all(|req| req.req.matches(version)) {
            return None;
        }
        // The bundled copy installs nothing, but what it requires of other
        // built-ins still has to hold.
        let mut manifest = bundled.manifest.clone();
        manifest
            .dependencies
            .retain(|key, _| Id::parse(key).is_ok_and(|dependency| dependency.is_builtin()));
        Some(Node {
            id: id.clone(),
            version: version.clone(),
            tag: String::new(),
            sha: String::new(),
            manifest,
            manifest_sha256: String::new(),
            chain: reqs.first().map(|req| req.by.clone()).unwrap_or_default(),
            locked: true,
            bundled: true,
        })
    }

    /// Releases of `id` that satisfy every requirement, newest first.
    fn candidates(&self, id: &Id, reqs: &[Req]) -> Result<Vec<Candidate>, Fail> {
        let remote = self.remote(id)?;
        if !self.tags.borrow().contains_key(id) {
            let listed = self.request.source.tags(remote).map_err(|error| {
                let from = if remote == id {
                    String::new()
                } else {
                    format!(" from {remote}")
                };
                let message = format!("Cannot list releases of {id}{from}: {error:#}");
                if reqs.iter().all(|req| req.by.len() > 1) {
                    Fail::Conflict(message)
                } else {
                    Fail::Fatal(anyhow!(message))
                }
            })?;
            self.tags.borrow_mut().insert(id.clone(), listed);
        }
        let tags = self.tags.borrow();
        let mut all: Vec<Candidate> = tags[id]
            .iter()
            .filter_map(|tag| {
                let parsed = VersionTag::parse_for_subdir(&tag.tag, remote.subdir()).ok()?;
                Some(Candidate {
                    tag: tag.tag.clone(),
                    version: parsed.version,
                    sha: tag.sha.clone(),
                })
            })
            .collect();
        let mut seen: BTreeMap<(u64, u64, u64, semver::Prerelease), &Candidate> = BTreeMap::new();
        for candidate in &all {
            if let Some(other) = seen.insert(precedence(&candidate.version), candidate) {
                if other.sha != candidate.sha {
                    return Err(Fail::Fatal(anyhow!(
                        "{id} has tags `{}` and `{}` for the same version at different commits \
                         ({} and {})",
                        other.tag,
                        candidate.tag,
                        &other.sha[..12],
                        &candidate.sha[..12]
                    )));
                }
            }
        }
        if let Some(locked) = self.locked.get(id) {
            if let Some(candidate) = all.iter().find(|candidate| {
                locked.entry.version == candidate.version
                    && locked.entry.commit_sha != candidate.sha
            }) {
                return Err(Fail::Fatal(anyhow!(
                    "{} is locked at commit {} but its tag `{}` now points at {}",
                    label(id, &candidate.version),
                    &locked.entry.commit_sha[..12.min(locked.entry.commit_sha.len())],
                    candidate.tag,
                    &candidate.sha[..12]
                )));
            }
        }
        all.retain(|candidate| reqs.iter().all(|req| req.req.matches(&candidate.version)));
        // A bundled plugin only moves forward: past its bundled copy, and
        // never below an update that is already installed.
        if let Some(bundled) = self.request.bundled.get(id) {
            let installed = self.locked.get(id).map(|locked| &locked.entry.version);
            all.retain(|candidate| {
                candidate.version > bundled.manifest.version
                    && installed.is_none_or(|installed| &candidate.version >= installed)
            });
        }
        all.sort_by(|left, right| {
            right
                .version
                .cmp(&left.version)
                .then_with(|| left.tag.cmp(&right.tag))
        });
        Ok(all)
    }

    /// Reads and vets a release's manifest; the error is the reason it was
    /// passed over.
    fn load(
        &self,
        id: &Id,
        candidate: &Candidate,
        reqs: &[Req],
    ) -> Result<Result<Node, String>, Fail> {
        let name = format!("v{}", candidate.version);
        let raw = match self
            .request
            .source
            .manifest(self.remote(id)?, &candidate.sha)
        {
            Ok(raw) => raw,
            Err(error) => return Ok(Err(format!("{name} (manifest unreadable: {error:#})"))),
        };
        let manifest = match PluginManifest::parse_toml(&raw) {
            Ok(manifest) => manifest,
            Err(error) => return Ok(Err(format!("{name} (invalid manifest: {error})"))),
        };
        if manifest.version != candidate.version {
            return Err(Fail::Fatal(anyhow!(
                "{id} tag `{}` does not match manifest version {}",
                candidate.tag,
                manifest.version
            )));
        }
        if let Id::Builtin(slug) = id {
            if &manifest.id != slug {
                return Ok(Err(format!("{name} (declares plugin `{}`)", manifest.id)));
            }
        }
        if manifest.yanked {
            return Ok(Err(format!("{name} (yanked)")));
        }
        if !manifest.host_api.matches(self.request.host_api) {
            return Ok(Err(format!(
                "{name} (needs host API {}, this host is {})",
                manifest.host_api, self.request.host_api
            )));
        }
        if !supports(&manifest, self.request.os) {
            return Ok(Err(format!(
                "{name} (supports {}, not {})",
                manifest.platforms.join("/"),
                self.request.os
            )));
        }
        for module in &manifest.viewer_modules {
            if module.sha256.is_none() {
                return Ok(Err(format!(
                    "{name} (viewer module `{}` is missing a pinned sha256)",
                    module.id
                )));
            }
        }
        Ok(Ok(Node {
            id: id.clone(),
            version: candidate.version.clone(),
            tag: candidate.tag.clone(),
            sha: candidate.sha.clone(),
            manifest_sha256: PluginManifest::sha256_of_raw(&raw),
            manifest,
            chain: reqs.first().map(|req| req.by.clone()).unwrap_or_default(),
            locked: false,
            bundled: false,
        }))
    }

    /// Selects `node` and solves the rest; the inner error is the conflict
    /// that made this candidate unusable.
    fn attempt(&self, state: &State, node: Node) -> Result<Result<State, String>, Fail> {
        let id = node.id.clone();
        let here = label(&id, &node.version);
        let mut by = node.chain.clone();
        by.push(here.clone());
        let dependencies = node.manifest.dependencies.clone();
        let mut next = state.clone();
        next.selected.insert(id.clone(), node);
        for (key, spec) in &dependencies {
            let dependency = Id::parse(key).map_err(|error| Fail::Fatal(anyhow!("{error}")))?;
            if dependency.is_builtin() && !next.selected.contains_key(&dependency) {
                // A built-in that is still to be resolved must meet this too.
                if next.pending.contains(&dependency) {
                    next.reqs.entry(dependency.clone()).or_default().push(Req {
                        req: spec.version.clone(),
                        by: by.clone(),
                    });
                    continue;
                }
                match self.request.builtins.get(&dependency) {
                    None => {
                        return Ok(Err(format!(
                            "{} requires {dependency}, which this host does not bundle",
                            by.join(" -> ")
                        )))
                    }
                    Some(bundled) if !spec.version.matches(bundled) => {
                        return Ok(Err(format!(
                            "{} requires {dependency} {}, but the bundled version is {bundled}",
                            by.join(" -> "),
                            spec.version
                        )))
                    }
                    Some(_) => continue,
                }
            }
            if let Some(chosen) = next.selected.get(&dependency) {
                if !spec.version.matches(&chosen.version) {
                    return Ok(Err(format!(
                        "{} requires {dependency} {}, but {} was already selected (required by {})",
                        by.join(" -> "),
                        spec.version,
                        label(&dependency, &chosen.version),
                        chosen.chain.join(" -> ")
                    )));
                }
            } else {
                next.reqs.entry(dependency.clone()).or_default().push(Req {
                    req: spec.version.clone(),
                    by: by.clone(),
                });
                next.pending.insert(dependency);
            }
        }
        if let Some(cycle) = find_cycle(&next, self.request.bundled, &id) {
            return Ok(Err(format!("dependency cycle: {}", cycle.join(" -> "))));
        }
        match self.solve(next) {
            Ok(done) => Ok(Ok(done)),
            Err(Fail::Conflict(message)) => Ok(Err(message)),
            Err(fatal) => Err(fatal),
        }
    }
}

fn supports(manifest: &PluginManifest, os: &str) -> bool {
    manifest.platforms.is_empty()
        || manifest
            .platforms
            .iter()
            .any(|platform| platform.eq_ignore_ascii_case(os))
}

fn effective_node<'a>(
    state: &'a State,
    bundled: &'a BTreeMap<Id, Bundled>,
    id: &Id,
) -> Option<(&'a Version, &'a PluginManifest)> {
    if let Some(node) = state.selected.get(id) {
        return Some((&node.version, &node.manifest));
    }
    if state.pending.contains(id) {
        return None;
    }
    bundled
        .get(id)
        .map(|entry| (&entry.manifest.version, &entry.manifest))
}

fn find_cycle(state: &State, bundled: &BTreeMap<Id, Bundled>, start: &Id) -> Option<Vec<String>> {
    fn visit(
        state: &State,
        bundled: &BTreeMap<Id, Bundled>,
        current: &Id,
        start: &Id,
        path: &mut Vec<Id>,
        seen: &mut BTreeSet<Id>,
    ) -> Option<Vec<Id>> {
        let (_, manifest) = effective_node(state, bundled, current)?;
        for key in manifest.dependencies.keys() {
            let Ok(dependency) = Id::parse(key) else {
                continue;
            };
            if &dependency == start {
                let mut cycle = path.clone();
                cycle.push(start.clone());
                return Some(cycle);
            }
            if effective_node(state, bundled, &dependency).is_some()
                && seen.insert(dependency.clone())
            {
                path.push(dependency.clone());
                if let Some(cycle) = visit(state, bundled, &dependency, start, path, seen) {
                    return Some(cycle);
                }
                path.pop();
            }
        }
        None
    }
    let mut path = vec![start.clone()];
    let mut seen = BTreeSet::from([start.clone()]);
    visit(state, bundled, start, start, &mut path, &mut seen).map(|cycle| {
        cycle
            .iter()
            .filter_map(|id| {
                effective_node(state, bundled, id).map(|(version, _)| label(id, version))
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn gh(name: &str) -> Id {
        Id::github("o", name, None).unwrap()
    }

    fn sha_of(id: &Id, version: &str) -> String {
        hex::encode(Sha256::digest(format!("{id}@{version}").as_bytes()))[..40].to_owned()
    }

    #[derive(Default)]
    struct Fake {
        tags: BTreeMap<Id, Vec<RemoteTag>>,
        manifests: BTreeMap<String, String>,
        listings: RefCell<Vec<String>>,
    }

    struct Release<'a> {
        deps: &'a [(&'a str, &'a str)],
        yanked: bool,
        host_api: &'a str,
        platforms: &'a str,
    }

    impl Fake {
        fn add(&mut self, name: &str, version: &str, deps: &[(&str, &str)]) -> &mut Self {
            self.release(
                name,
                version,
                Release {
                    deps,
                    yanked: false,
                    host_api: "^1",
                    platforms: "",
                },
            )
        }

        fn release(&mut self, name: &str, version: &str, release: Release<'_>) -> &mut Self {
            let id = gh(name);
            let sha = sha_of(&id, version);
            let mut raw = format!(
                "id = \"{name}\"\nversion = \"{version}\"\nruntime = \"luau\"\nentry = \"main.lua\"\n\
                 host_api = \"{}\"\nyanked = {}\n{}\n[dependencies]\n",
                release.host_api, release.yanked, release.platforms
            );
            for (dependency, req) in release.deps {
                raw.push_str(&format!("\"{dependency}\" = {{ version = \"{req}\" }}\n"));
            }
            self.manifests.insert(sha.clone(), raw);
            self.tags.entry(id).or_default().push(RemoteTag {
                tag: format!("v{version}"),
                sha,
            });
            self
        }
    }

    impl PluginSource for Fake {
        fn tags(&self, id: &Id) -> anyhow::Result<Vec<RemoteTag>> {
            self.listings.borrow_mut().push(id.to_string());
            self.tags
                .get(id)
                .cloned()
                .ok_or_else(|| anyhow!("repository not found"))
        }
        fn manifest(&self, _id: &Id, sha: &str) -> anyhow::Result<String> {
            self.manifests
                .get(sha)
                .cloned()
                .ok_or_else(|| anyhow!("no manifest"))
        }
    }
    // The fake is only used from one thread.
    unsafe impl Sync for Fake {}

    fn solve(
        fake: &Fake,
        requested: Option<&str>,
        locked: &[LockedNode],
        update_all: bool,
    ) -> Result<Resolution, ResolveError> {
        let builtins = BTreeMap::from([(
            Id::builtin("dimensions").unwrap(),
            Version::parse("1.2.0").unwrap(),
        )]);
        resolve(&Request {
            source: fake,
            requested: requested.map(|raw| super::super::fetch::parse_spec(raw).unwrap()),
            locked,
            update_all,
            builtins: &builtins,
            bundled: &BTreeMap::new(),
            host_api: &Version::parse("1.0.0").unwrap(),
            os: "linux",
        })
    }

    fn versions(resolution: &Resolution) -> BTreeMap<String, String> {
        resolution
            .nodes
            .iter()
            .map(|(id, node)| (id.to_string(), node.version.to_string()))
            .collect()
    }

    fn installed(fake: &Fake, name: &str, version: &str, root: bool) -> LockedNode {
        let id = gh(name);
        let sha = sha_of(&id, version);
        let raw = &fake.manifests[&sha];
        LockedNode {
            entry: LockedPlugin {
                id,
                alias: spatial_plugin_protocol::PluginAlias::new(name).unwrap(),
                version: Version::parse(version).unwrap(),
                commit_sha: sha,
                manifest_sha256: PluginManifest::sha256_of_raw(raw),
                permissions_digest: String::new(),
                asset_url: None,
                asset_sha256: None,
                build_recipe: "none".into(),
                install_dir: String::new(),
                data_dir: String::new(),
                dependencies: Vec::new(),
                root,
                source: None,
                viewer_module_digests: BTreeMap::new(),
            },
            manifest: PluginManifest::parse_toml(raw).unwrap(),
        }
    }

    #[test]
    fn the_newest_release_wins_and_dependencies_follow_their_ranges() {
        let mut fake = Fake::default();
        fake.add("app", "1.0.0", &[])
            .add("app", "1.4.0", &[("github.com/o/lib", "^1")])
            .add("app", "1.10.0", &[("github.com/o/lib", "^1")])
            .add("lib", "1.0.0", &[])
            .add("lib", "1.9.0", &[])
            .add("lib", "2.0.0", &[]);
        let resolved = solve(&fake, Some("o/app"), &[], false).unwrap();
        assert_eq!(
            versions(&resolved),
            BTreeMap::from([
                ("github.com/o/app".to_owned(), "1.10.0".to_owned()),
                ("github.com/o/lib".to_owned(), "1.9.0".to_owned()),
            ])
        );
        assert_eq!(resolved.roots, BTreeSet::from([gh("app")]));
        // Resolution is repeatable.
        assert_eq!(
            versions(&solve(&fake, Some("o/app"), &[], false).unwrap()),
            versions(&resolved)
        );
    }

    #[test]
    fn a_pinned_ref_restricts_the_choice() {
        let mut fake = Fake::default();
        fake.add("app", "1.0.0", &[])
            .add("app", "1.2.0", &[])
            .add("app", "2.0.0", &[]);
        for (spec, wanted) in [
            ("o/app@1.0.0", "1.0.0"),
            ("o/app@v1.2.0", "1.2.0"),
            ("o/app@^1", "1.2.0"),
            ("o/app", "2.0.0"),
        ] {
            let resolved = solve(&fake, Some(spec), &[], false).unwrap();
            assert_eq!(
                resolved.nodes[&gh("app")].version.to_string(),
                wanted,
                "{spec}"
            );
        }
    }

    #[test]
    fn it_backtracks_to_an_older_release_when_the_newest_cannot_fit() {
        let mut fake = Fake::default();
        fake.add(
            "root",
            "1.0.0",
            &[("github.com/o/a", "^1"), ("github.com/o/b", "^1")],
        )
        .add("a", "1.0.0", &[("github.com/o/c", "^1")])
        .add("a", "1.1.0", &[("github.com/o/c", "^2")])
        .add("b", "1.0.0", &[("github.com/o/c", "^1")])
        .add("c", "1.0.0", &[])
        .add("c", "1.5.0", &[])
        .add("c", "2.0.0", &[]);
        let resolved = solve(&fake, Some("o/root"), &[], false).unwrap();
        assert_eq!(resolved.nodes[&gh("a")].version.to_string(), "1.0.0");
        assert_eq!(resolved.nodes[&gh("c")].version.to_string(), "1.5.0");
    }

    #[test]
    fn an_installed_root_constrains_what_a_new_install_may_change() {
        let mut fake = Fake::default();
        fake.add("old", "1.0.0", &[("github.com/o/shared", "^1")])
            .add("new", "1.0.0", &[("github.com/o/shared", "^1")])
            .add("new", "2.0.0", &[("github.com/o/shared", "^2")])
            .add("shared", "1.0.0", &[])
            .add("shared", "1.8.0", &[])
            .add("shared", "2.0.0", &[]);
        let locked = vec![
            installed(&fake, "old", "1.0.0", true),
            installed(&fake, "shared", "1.0.0", false),
        ];
        let resolved = solve(&fake, Some("o/new"), &locked, false).unwrap();
        // `new` 2.0.0 would force shared 2.x, breaking `old`; 1.0.0 fits, and the
        // installed shared stays put rather than moving to 1.8.0.
        assert_eq!(resolved.nodes[&gh("new")].version.to_string(), "1.0.0");
        assert_eq!(resolved.nodes[&gh("shared")].version.to_string(), "1.0.0");
        assert!(resolved.nodes[&gh("shared")].locked);
        assert_eq!(resolved.roots, BTreeSet::from([gh("old"), gh("new")]));
        // The installed root is not re-fetched from its remote.
        assert!(!fake.listings.borrow().contains(&gh("old").to_string()));
    }

    #[test]
    fn installing_something_that_would_break_an_installed_root_names_the_path() {
        let mut fake = Fake::default();
        fake.add("old", "1.0.0", &[("github.com/o/shared", "^1")])
            .add("new", "1.0.0", &[("github.com/o/shared", "^2")])
            .add("shared", "1.0.0", &[])
            .add("shared", "2.0.0", &[]);
        let locked = vec![
            installed(&fake, "old", "1.0.0", true),
            installed(&fake, "shared", "1.0.0", false),
        ];
        let error = solve(&fake, Some("o/new"), &locked, false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("github.com/o/shared"), "{error}");
        assert!(
            error.contains("requested install -> github.com/o/new@1.0.0"),
            "{error}"
        );
        assert!(
            error.contains("installed github.com/o/old@1.0.0"),
            "{error}"
        );
    }

    #[test]
    fn update_all_moves_every_root_to_its_newest_compatible_release() {
        let mut fake = Fake::default();
        fake.add("one", "1.0.0", &[])
            .add("one", "1.1.0", &[])
            .add("two", "1.0.0", &[])
            .add("two", "3.0.0", &[]);
        let locked = vec![
            installed(&fake, "one", "1.0.0", true),
            installed(&fake, "two", "1.0.0", true),
        ];
        let held = solve(&fake, None, &locked, false).unwrap();
        assert_eq!(versions(&held)["github.com/o/one"], "1.0.0");
        let updated = solve(&fake, None, &locked, true).unwrap();
        assert_eq!(versions(&updated)["github.com/o/one"], "1.1.0");
        assert_eq!(versions(&updated)["github.com/o/two"], "3.0.0");
    }

    #[test]
    fn yanked_releases_and_incompatible_hosts_and_platforms_are_skipped() {
        let mut fake = Fake::default();
        fake.add("app", "1.0.0", &[]);
        fake.release(
            "app",
            "1.1.0",
            Release {
                deps: &[],
                yanked: true,
                host_api: "^1",
                platforms: "",
            },
        );
        fake.release(
            "app",
            "1.2.0",
            Release {
                deps: &[],
                yanked: false,
                host_api: "^2",
                platforms: "",
            },
        );
        fake.release(
            "app",
            "1.3.0",
            Release {
                deps: &[],
                yanked: false,
                host_api: "^1",
                platforms: "platforms = [\"windows\"]",
            },
        );
        let resolved = solve(&fake, Some("o/app"), &[], false).unwrap();
        assert_eq!(resolved.nodes[&gh("app")].version.to_string(), "1.0.0");

        let mut only_bad = Fake::default();
        only_bad.release(
            "app",
            "1.1.0",
            Release {
                deps: &[],
                yanked: true,
                host_api: "^1",
                platforms: "",
            },
        );
        only_bad.release(
            "app",
            "1.2.0",
            Release {
                deps: &[],
                yanked: false,
                host_api: "^2",
                platforms: "",
            },
        );
        let error = solve(&only_bad, Some("o/app"), &[], false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("yanked"), "{error}");
        assert!(error.contains("needs host API ^2"), "{error}");
    }

    #[test]
    fn an_installed_version_that_was_later_yanked_stays_resolvable() {
        let mut fake = Fake::default();
        fake.release(
            "app",
            "1.0.0",
            Release {
                deps: &[],
                yanked: true,
                host_api: "^1",
                platforms: "",
            },
        );
        let locked = vec![installed(&fake, "app", "1.0.0", true)];
        assert_eq!(
            versions(&solve(&fake, None, &locked, false).unwrap())["github.com/o/app"],
            "1.0.0"
        );
    }

    #[test]
    fn builtin_dependencies_resolve_against_the_bundled_version() {
        let mut fake = Fake::default();
        fake.add("app", "1.0.0", &[("builtin:dimensions", "^1")])
            .add("app", "2.0.0", &[("builtin:dimensions", "^2")])
            .add("lonely", "1.0.0", &[("builtin:missing", "*")])
            .add("strict", "1.0.0", &[("builtin:dimensions", "^2")]);
        let resolved = solve(&fake, Some("o/app"), &[], false).unwrap();
        assert_eq!(resolved.nodes[&gh("app")].version.to_string(), "1.0.0");
        assert!(!resolved.nodes.keys().any(Id::is_builtin));
        let error = solve(&fake, Some("o/lonely"), &[], false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("builtin:missing"), "{error}");
        let error = solve(&fake, Some("o/strict"), &[], false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("bundled version is 1.2.0"), "{error}");
    }

    #[test]
    fn a_bundled_plugin_updates_from_its_source_and_never_below_its_bundled_copy() {
        let shapes = Id::builtin("shapes").unwrap();
        let source = Id::github("o", "mono", Some("plugins/shapes")).unwrap();
        let mut fake = Fake::default();
        let publish = |fake: &mut Fake, version: &str, id: &str| {
            let sha = sha_of(&source, version);
            fake.manifests.insert(
                sha.clone(),
                format!(
                    "id = \"{id}\"\nversion = \"{version}\"\nruntime = \"luau\"\n\
                     entry = \"main.lua\"\nhost_api = \"^1\"\n"
                ),
            );
            fake.tags
                .entry(source.clone())
                .or_default()
                .push(RemoteTag {
                    tag: format!("plugins/shapes/v{version}"),
                    sha,
                });
        };
        publish(&mut fake, "0.0.9", "shapes");
        publish(&mut fake, "0.1.0", "shapes");
        let manifest = |version: &str, source: Option<&Id>| {
            let mut raw = format!(
                "id = \"shapes\"\nversion = \"{version}\"\nruntime = \"rust\"\n\
                 entry = \"shapes\"\nhost_api = \"^1\"\n"
            );
            if let Some(source) = source {
                raw.push_str(&format!("update_source = \"{source}\"\n"));
            }
            PluginManifest::parse_toml(&raw).unwrap()
        };
        let resolve_with = |fake: &Fake, spec: Option<&str>, opted_in: bool| {
            let bundled = BTreeMap::from([(
                shapes.clone(),
                Bundled {
                    manifest: manifest("0.1.0", opted_in.then_some(&source)),
                    source: opted_in.then(|| source.clone()),
                },
            )]);
            let builtins = BTreeMap::from([(shapes.clone(), Version::new(0, 1, 0))]);
            resolve(&Request {
                source: fake,
                requested: spec.map(|raw| super::super::fetch::parse_spec(raw).unwrap()),
                locked: &[],
                update_all: spec.is_none(),
                builtins: &builtins,
                bundled: &bundled,
                host_api: &Version::parse("1.0.0").unwrap(),
                os: "linux",
            })
            .unwrap()
        };

        // Nothing newer than the bundled copy: the bundled copy stays.
        let held = resolve_with(&fake, Some("builtin:shapes"), true);
        assert!(held.nodes[&shapes].bundled);
        assert_eq!(held.nodes[&shapes].version, Version::new(0, 1, 0));

        publish(&mut fake, "0.2.0", "shapes");
        publish(&mut fake, "0.3.0", "impostor");
        let updated = resolve_with(&fake, Some("builtin:shapes"), true);
        let node = &updated.nodes[&shapes];
        assert!(!node.bundled && !node.locked);
        assert_eq!(node.version, Version::new(0, 2, 0));
        assert!(fake.listings.borrow().contains(&source.to_string()));
        assert_eq!(
            resolve_with(&fake, None, true).nodes[&shapes].version,
            Version::new(0, 2, 0)
        );
        // Without an update source, update_all leaves the built-in alone.
        assert!(resolve_with(&fake, None, false).nodes.is_empty());
    }

    #[test]
    fn requirements_between_updated_builtins_hold_for_the_versions_selected() {
        let shapes = Id::builtin("shapes").unwrap();
        let dimensions = Id::builtin("dimensions").unwrap();
        let mut fake = Fake::default();
        let mut bundled = BTreeMap::new();
        let mut builtins = BTreeMap::new();
        for (name, id) in [("shapes", &shapes), ("dimensions", &dimensions)] {
            let source = Id::github("o", "mono", Some(&format!("plugins/{name}"))).unwrap();
            let raw = format!(
                "id = \"{name}\"\nversion = \"1.0.0\"\nruntime = \"luau\"\n\
                 entry = \"main.lua\"\nhost_api = \"^1\"\nupdate_source = \"{source}\"\n"
            );
            bundled.insert(
                id.clone(),
                Bundled {
                    manifest: PluginManifest::parse_toml(&raw).unwrap(),
                    source: Some(source.clone()),
                },
            );
            builtins.insert(id.clone(), Version::new(1, 0, 0));
            let deps = if name == "dimensions" {
                "[dependencies]\n\"builtin:shapes\" = { version = \"^1\" }\n"
            } else {
                ""
            };
            let sha = sha_of(&source, "2.0.0");
            fake.manifests.insert(
                sha.clone(),
                format!(
                    "id = \"{name}\"\nversion = \"2.0.0\"\nruntime = \"luau\"\n\
                     entry = \"main.lua\"\nhost_api = \"^1\"\n{deps}"
                ),
            );
            fake.tags.insert(
                source,
                vec![RemoteTag {
                    tag: format!("plugins/{name}/v2.0.0"),
                    sha,
                }],
            );
        }
        let resolved = resolve(&Request {
            source: &fake,
            requested: None,
            locked: &[],
            update_all: true,
            builtins: &builtins,
            bundled: &bundled,
            host_api: &Version::parse("1.0.0").unwrap(),
            os: "linux",
        })
        .unwrap();
        // Dimensions 2.0.0 keeps Shapes on a ^1 version: its bundled copy.
        assert_eq!(resolved.nodes[&dimensions].version, Version::new(2, 0, 0));
        assert!(resolved.nodes[&shapes].bundled);
        assert_eq!(resolved.nodes[&shapes].version, Version::new(1, 0, 0));
        check_builtin_requirements(&resolved.nodes, &builtins, &BTreeMap::new()).unwrap();

        let mut both = resolved.nodes.clone();
        let mut upgraded = both[&dimensions].clone();
        upgraded.id = shapes.clone();
        upgraded.version = Version::new(2, 0, 0);
        upgraded.manifest.dependencies.clear();
        both.insert(shapes.clone(), upgraded);
        let error = check_builtin_requirements(&both, &builtins, &BTreeMap::new()).unwrap_err();
        assert!(error.to_string().contains("builtin:shapes ^1"), "{error}");
    }

    #[test]
    fn an_unchanged_bundled_builtin_keeps_constraining_the_builtins_it_requires() {
        let shapes = Id::builtin("shapes").unwrap();
        let dimensions = Id::builtin("dimensions").unwrap();
        let mut fake = Fake::default();
        let mut bundled = BTreeMap::new();
        for (name, id, deps) in [
            ("shapes", &shapes, ""),
            (
                "dimensions",
                &dimensions,
                "[dependencies]\n\"builtin:shapes\" = { version = \"^1\" }\n",
            ),
        ] {
            let source = Id::github("o", "mono", Some(&format!("plugins/{name}"))).unwrap();
            let raw = format!(
                "id = \"{name}\"\nversion = \"1.0.0\"\nruntime = \"luau\"\n\
                 entry = \"main.lua\"\nhost_api = \"^1\"\nupdate_source = \"{source}\"\n{deps}"
            );
            bundled.insert(
                id.clone(),
                Bundled {
                    manifest: PluginManifest::parse_toml(&raw).unwrap(),
                    source: Some(source.clone()),
                },
            );
            fake.tags.insert(source, Vec::new());
        }
        let source = bundled[&shapes].source.clone().unwrap();
        let sha = sha_of(&source, "2.0.0");
        fake.manifests.insert(
            sha.clone(),
            "id = \"shapes\"\nversion = \"2.0.0\"\nruntime = \"luau\"\n\
             entry = \"main.lua\"\nhost_api = \"^1\"\n"
                .into(),
        );
        fake.tags.insert(
            source,
            vec![RemoteTag {
                tag: "plugins/shapes/v2.0.0".into(),
                sha,
            }],
        );
        let builtins: BTreeMap<Id, Version> = bundled
            .keys()
            .map(|id| (id.clone(), Version::new(1, 0, 0)))
            .collect();
        for (requested, update_all) in [(Some("builtin:shapes"), false), (None, true)] {
            let resolved = resolve(&Request {
                source: &fake,
                requested: requested.map(|raw| super::super::fetch::parse_spec(raw).unwrap()),
                locked: &[],
                update_all,
                builtins: &builtins,
                bundled: &bundled,
                host_api: &Version::parse("1.0.0").unwrap(),
                os: "linux",
            })
            .unwrap();
            // The bundled Dimensions 1.0.0 needs Shapes ^1, so Shapes stays bundled.
            let node = &resolved.nodes[&shapes];
            assert!(node.bundled, "{requested:?}: {}", node.version);
            assert_eq!(node.version, Version::new(1, 0, 0));
        }

        // An upgrade selected around it is still caught by the final check.
        let mut upgraded = BTreeMap::new();
        let mut node = Resolver {
            request: &Request {
                source: &fake,
                requested: None,
                locked: &[],
                update_all: false,
                builtins: &builtins,
                bundled: &bundled,
                host_api: &Version::parse("1.0.0").unwrap(),
                os: "linux",
            },
            locked: BTreeMap::new(),
            tags: RefCell::new(BTreeMap::new()),
        }
        .baseline(&shapes, &[], false)
        .unwrap();
        node.version = Version::new(2, 0, 0);
        upgraded.insert(shapes.clone(), node);
        let error = check_builtin_requirements(&upgraded, &builtins, &bundled).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("builtin:dimensions@1.0.0 requires builtin:shapes ^1"),
            "{error}"
        );
    }

    #[test]
    fn cycles_are_rejected_with_the_full_path() {
        let mut fake = Fake::default();
        fake.add("a", "1.0.0", &[("github.com/o/b", "*")])
            .add("b", "1.0.0", &[("github.com/o/c", "*")])
            .add("c", "1.0.0", &[("github.com/o/a", "*")]);
        let error = solve(&fake, Some("o/a"), &[], false)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("dependency cycle: github.com/o/c@1.0.0 -> github.com/o/a@1.0.0 -> github.com/o/b@1.0.0 -> github.com/o/c@1.0.0"),
            "{error}"
        );
        let mut selfish = Fake::default();
        selfish.add("a", "1.0.0", &[("github.com/o/a", "*")]);
        let error = solve(&selfish, Some("o/a"), &[], false)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("dependency cycle: github.com/o/a@1.0.0 -> github.com/o/a@1.0.0"),
            "{error}"
        );
    }

    #[test]
    fn a_cycle_in_the_newest_release_falls_back_to_an_older_one() {
        let mut fake = Fake::default();
        fake.add("a", "1.0.0", &[])
            .add("a", "2.0.0", &[("github.com/o/b", "*")])
            .add("b", "1.0.0", &[("github.com/o/a", "*")]);
        let resolved = solve(&fake, Some("o/a"), &[], false).unwrap();
        assert_eq!(resolved.nodes[&gh("a")].version.to_string(), "1.0.0");
    }

    #[test]
    fn two_commits_for_one_version_are_refused() {
        let mut fake = Fake::default();
        fake.add("app", "1.0.0", &[]);
        let id = gh("app");
        fake.tags.get_mut(&id).unwrap().push(RemoteTag {
            tag: "v1.0.0+rebuilt".into(),
            sha: "f".repeat(40),
        });
        let error = solve(&fake, Some("o/app"), &[], false)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("same version at different commits"),
            "{error}"
        );
    }

    #[test]
    fn a_tag_that_moved_since_it_was_locked_is_refused() {
        let mut fake = Fake::default();
        fake.add("app", "1.0.0", &[]);
        fake.add("app", "1.1.0", &[]);
        let mut locked = installed(&fake, "app", "1.0.0", true);
        locked.entry.commit_sha = "e".repeat(40);
        let error = solve(&fake, Some("o/app@1.1.0"), &[locked], false).unwrap_err();
        assert!(matches!(error, ResolveError::Failed(_)));
        assert!(error.to_string().contains("now points at"), "{error}");
    }

    #[test]
    fn an_unavailable_transitive_repo_allows_an_older_release() {
        let mut fake = Fake::default();
        fake.add("app", "1.0.0", &[])
            .add("app", "1.1.0", &[("github.com/o/missing", "^1")]);
        let resolved = solve(&fake, Some("o/app@^1"), &[], false).unwrap();
        assert_eq!(resolved.nodes[&gh("app")].version.to_string(), "1.0.0");
    }

    #[test]
    fn a_tag_that_disagrees_with_its_manifest_fails_resolution() {
        let mut fake = Fake::default();
        fake.add("app", "1.0.0", &[]).add("app", "1.1.0", &[]);
        let id = gh("app");
        let liar = sha_of(&id, "1.1.0");
        fake.manifests.insert(
            liar.clone(),
            fake.manifests[&liar].replace("version = \"1.1.0\"", "version = \"1.0.5\""),
        );
        let error = solve(&fake, Some("o/app"), &[], false).unwrap_err();
        assert!(matches!(error, ResolveError::Failed(_)));
        assert!(error
            .to_string()
            .contains("does not match manifest version"));
    }

    #[test]
    fn tags_of_other_subdirectories_and_junk_are_ignored() {
        let mut fake = Fake::default();
        let id = Id::github("o", "mono", Some("tools/one")).unwrap();
        let wanted = sha_of(&id, "1.0.0");
        fake.manifests.insert(wanted.clone(), "id = \"one\"\nversion = \"1.0.0\"\nruntime = \"luau\"\nentry = \"m.lua\"\nhost_api = \"^1\"\n".into());
        fake.tags.insert(
            id.clone(),
            vec![
                RemoteTag {
                    tag: "tools/one/v1.0.0".into(),
                    sha: wanted,
                },
                RemoteTag {
                    tag: "tools/two/v9.0.0".into(),
                    sha: "1".repeat(40),
                },
                RemoteTag {
                    tag: "v9.0.0".into(),
                    sha: "2".repeat(40),
                },
                RemoteTag {
                    tag: "nightly".into(),
                    sha: "3".repeat(40),
                },
            ],
        );
        let resolved = solve(&fake, Some("o/mono//tools/one"), &[], false).unwrap();
        assert_eq!(resolved.nodes[&id].version.to_string(), "1.0.0");
    }

    #[test]
    fn single_builtin_update_rejects_cycle_through_unchanged_bundled_plugins() {
        let a = Id::builtin("alpha").unwrap();
        let b = Id::builtin("beta").unwrap();
        let c = Id::builtin("gamma").unwrap();
        let mut fake = Fake::default();
        let mut bundled = BTreeMap::new();
        for (name, id, deps) in [
            ("alpha", &a, ""),
            (
                "beta",
                &b,
                "[dependencies]\n\"builtin:gamma\" = { version = \"*\" }\n",
            ),
            (
                "gamma",
                &c,
                "[dependencies]\n\"builtin:alpha\" = { version = \"*\" }\n",
            ),
        ] {
            let source = Id::github("o", "mono", Some(&format!("plugins/{name}"))).unwrap();
            let raw = format!(
                "id = \"{name}\"\nversion = \"1.0.0\"\nruntime = \"luau\"\n\
                 entry = \"main.lua\"\nhost_api = \"^1\"\nupdate_source = \"{source}\"\n{deps}"
            );
            bundled.insert(
                id.clone(),
                Bundled {
                    manifest: PluginManifest::parse_toml(&raw).unwrap(),
                    source: Some(source.clone()),
                },
            );
            fake.tags.insert(source, Vec::new());
        }
        let a_source = bundled[&a].source.clone().unwrap();
        let a_sha = sha_of(&a_source, "2.0.0");
        fake.manifests.insert(
            a_sha.clone(),
            "id = \"alpha\"\nversion = \"2.0.0\"\nruntime = \"luau\"\n\
             entry = \"main.lua\"\nhost_api = \"^1\"\n\
             [dependencies]\n\"builtin:beta\" = { version = \"*\" }\n"
                .into(),
        );
        fake.tags.insert(
            a_source,
            vec![RemoteTag {
                tag: "plugins/alpha/v2.0.0".into(),
                sha: a_sha,
            }],
        );
        let builtins: BTreeMap<Id, Version> = bundled
            .keys()
            .map(|id| (id.clone(), Version::new(1, 0, 0)))
            .collect();
        let single = resolve(&Request {
            source: &fake,
            requested: Some(super::super::fetch::parse_spec("builtin:alpha").unwrap()),
            locked: &[],
            update_all: false,
            builtins: &builtins,
            bundled: &bundled,
            host_api: &Version::parse("1.0.0").unwrap(),
            os: "linux",
        })
        .unwrap();
        assert!(single.nodes[&a].bundled);
        assert_eq!(single.nodes[&a].version, Version::new(1, 0, 0));

        // When beta 2.0.0 drops its edge to gamma, update_all can advance both.
        let b_source = bundled[&b].source.clone().unwrap();
        let b_sha = sha_of(&b_source, "2.0.0");
        fake.manifests.insert(
            b_sha.clone(),
            "id = \"beta\"\nversion = \"2.0.0\"\nruntime = \"luau\"\n\
             entry = \"main.lua\"\nhost_api = \"^1\"\n"
                .into(),
        );
        fake.tags.insert(
            b_source,
            vec![RemoteTag {
                tag: "plugins/beta/v2.0.0".into(),
                sha: b_sha,
            }],
        );
        let both = resolve(&Request {
            source: &fake,
            requested: None,
            locked: &[],
            update_all: true,
            builtins: &builtins,
            bundled: &bundled,
            host_api: &Version::parse("1.0.0").unwrap(),
            os: "linux",
        })
        .unwrap();
        assert_eq!(both.nodes[&a].version, Version::new(2, 0, 0));
        assert_eq!(both.nodes[&b].version, Version::new(2, 0, 0));
    }

    #[test]
    fn remote_viewer_modules_without_pinned_sha256_are_rejected() {
        let mut fake = Fake::default();
        let id = gh("radar");
        let sha1 = sha_of(&id, "1.0.0");
        let sha2 = sha_of(&id, "2.0.0");
        let pinned = "b".repeat(64);
        // v2.0.0 omits sha256 -> must be skipped; v1.0.0 pins sha256 -> selected.
        fake.manifests.insert(
            sha2.clone(),
            "id = \"radar\"\nversion = \"2.0.0\"\nruntime = \"wasm\"\nhost_api = \"^1\"\n\
             [[viewer_modules]]\nid = \"main\"\npath = \"viewer/radar.wasm\"\nsurfaces = [\"ui\"]\n\
             [permissions]\nviewer_ui = true\n"
                .into(),
        );
        fake.manifests.insert(
            sha1.clone(),
            format!(
                "id = \"radar\"\nversion = \"1.0.0\"\nruntime = \"wasm\"\nhost_api = \"^1\"\n\
                 [[viewer_modules]]\nid = \"main\"\npath = \"viewer/radar.wasm\"\n\
                 sha256 = \"{pinned}\"\nsurfaces = [\"ui\"]\n[permissions]\nviewer_ui = true\n"
            ),
        );
        fake.tags.insert(
            id.clone(),
            vec![
                RemoteTag {
                    tag: "v1.0.0".into(),
                    sha: sha1,
                },
                RemoteTag {
                    tag: "v2.0.0".into(),
                    sha: sha2,
                },
            ],
        );
        let resolution = solve(&fake, Some("o/radar"), &[], false).unwrap();
        assert_eq!(resolution.nodes[&id].version, Version::new(1, 0, 0));

        // Asking explicitly for v2.0.0 fails naming the missing sha256.
        let err = solve(&fake, Some("o/radar@2.0.0"), &[], false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("missing a pinned sha256"), "{err}");
    }
}
