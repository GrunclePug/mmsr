//! Canonical plugin identity, host-assigned aliases, SemVer tag validation,
//! and origin-keyed item identity.

use std::fmt;
use std::path::{Component, Path, PathBuf};

use semver::Version;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Separator between a plugin alias and its local widget or facet id.
pub const WIDGET_NAMESPACE_SEP: &str = "::";

/// Prefix reserved for host-synthesized widget ids (e.g. `__apply::<section>`).
pub const RESERVED_HOST_PREFIX: &str = "__";

/// Aliases a plugin manifest may never claim.
const RESERVED_ALIASES: &[&str] = &["builtin", "std", "core", "host", "reactive"];

#[derive(Debug, Error, PartialEq, Eq)]
pub enum IdentityError {
    #[error("invalid canonical plugin id `{0}`: {1}")]
    InvalidPluginId(String, &'static str),
    #[error("invalid subdirectory `{0}`: {1}")]
    InvalidSubdir(String, &'static str),
    #[error("invalid plugin alias `{0}`: {1}")]
    InvalidAlias(String, &'static str),
    #[error("invalid version tag `{0}`: {1}")]
    InvalidVersionTag(String, &'static str),
    #[error("invalid item key `{0}`: {1}")]
    InvalidItemKey(String, &'static str),
}

/// Canonical globally unique plugin identity.
///
/// Forms:
/// - `builtin:<name>`
/// - `github.com/<owner>/<repo>[//<subdir>]` (owner & repo lowercased)
/// - `path:<abs_dir>`
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CanonicalPluginId {
    Builtin(String),
    GitHub {
        owner: String,
        repo: String,
        subdir: Option<String>,
    },
    LocalPath(PathBuf),
}

impl CanonicalPluginId {
    pub fn builtin(name: impl Into<String>) -> Result<Self, IdentityError> {
        let name = name.into();
        validate_slug(&name)
            .map_err(|reason| IdentityError::InvalidPluginId(format!("builtin:{name}"), reason))?;
        Ok(Self::Builtin(name))
    }

    pub fn github(
        owner: impl AsRef<str>,
        repo: impl AsRef<str>,
        subdir: Option<&str>,
    ) -> Result<Self, IdentityError> {
        let owner = owner.as_ref().trim().to_ascii_lowercase();
        let repo = repo.as_ref().trim().to_ascii_lowercase();
        if !is_valid_github_segment(&owner) {
            return Err(IdentityError::InvalidPluginId(
                format!("github.com/{owner}/{repo}"),
                "invalid GitHub owner",
            ));
        }
        if !is_valid_github_segment(&repo) {
            return Err(IdentityError::InvalidPluginId(
                format!("github.com/{owner}/{repo}"),
                "invalid GitHub repository name",
            ));
        }
        let subdir = match subdir {
            Some(raw) if !raw.is_empty() => Some(validate_subdir(raw)?),
            _ => None,
        };
        Ok(Self::GitHub {
            owner,
            repo,
            subdir,
        })
    }

    pub fn local_path(path: impl Into<PathBuf>) -> Result<Self, IdentityError> {
        let path = path.into();
        if !path.is_absolute() {
            return Err(IdentityError::InvalidPluginId(
                format!("path:{}", path.display()),
                "local plugin path must be absolute",
            ));
        }
        Ok(Self::LocalPath(path))
    }

    /// Parses a canonical plugin id string (`builtin:...`, `github.com/...`, `path:...`,
    /// or shorthand `github:owner/repo[//subdir]`).
    pub fn parse(raw: &str) -> Result<Self, IdentityError> {
        let trimmed = raw.trim();
        if let Some(name) = trimmed.strip_prefix("builtin:") {
            return Self::builtin(name);
        }
        if let Some(path) = trimmed.strip_prefix("path:") {
            return Self::local_path(PathBuf::from(path));
        }
        let gh_body = trimmed
            .strip_prefix("github.com/")
            .or_else(|| trimmed.strip_prefix("https://github.com/"))
            .or_else(|| trimmed.strip_prefix("github:"))
            .ok_or_else(|| {
                IdentityError::InvalidPluginId(
                    trimmed.to_owned(),
                    "expected `builtin:`, `github.com/`, or `path:` prefix",
                )
            })?;
        let (repo_part, subdir) = match gh_body.split_once("//") {
            Some((left, right)) => (left, Some(right)),
            None => (gh_body, None),
        };
        let repo_part = repo_part.trim_end_matches('/').trim_end_matches(".git");
        let mut parts = repo_part.split('/');
        let owner = parts.next().unwrap_or_default();
        let repo = parts.next().unwrap_or_default();
        if parts.next().is_some() || owner.is_empty() || repo.is_empty() {
            return Err(IdentityError::InvalidPluginId(
                trimmed.to_owned(),
                "expected `owner/repo`",
            ));
        }
        Self::github(owner, repo, subdir)
    }

    /// Short 12-hex-character stable hash of the canonical id (used for storage dirs
    /// and alias collision disambiguation).
    pub fn short_hash(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.to_string().as_bytes());
        let digest = hex::encode(hasher.finalize());
        digest[..12].to_owned()
    }

    pub fn is_builtin(&self) -> bool {
        matches!(self, Self::Builtin(_))
    }

    pub fn subdir(&self) -> Option<&str> {
        match self {
            Self::GitHub { subdir, .. } => subdir.as_deref(),
            _ => None,
        }
    }
}

impl fmt::Display for CanonicalPluginId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Builtin(name) => write!(f, "builtin:{name}"),
            Self::GitHub {
                owner,
                repo,
                subdir: None,
            } => write!(f, "github.com/{owner}/{repo}"),
            Self::GitHub {
                owner,
                repo,
                subdir: Some(subdir),
            } => write!(f, "github.com/{owner}/{repo}//{subdir}"),
            Self::LocalPath(path) => write!(f, "path:{}", path.display()),
        }
    }
}

impl Serialize for CanonicalPluginId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for CanonicalPluginId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::parse(&raw).map_err(serde::de::Error::custom)
    }
}

/// Validates a GitHub monorepo subdirectory component list:
/// no `..`, not absolute, no `.git`, no backslashes, no empty segments.
pub fn validate_subdir(raw: &str) -> Result<String, IdentityError> {
    if raw.contains('\\') {
        return Err(IdentityError::InvalidSubdir(
            raw.to_owned(),
            "backslashes are not permitted",
        ));
    }
    if raw.starts_with('/') || raw.ends_with('/') {
        return Err(IdentityError::InvalidSubdir(
            raw.to_owned(),
            "must be a relative path without leading or trailing slashes",
        ));
    }
    let path = Path::new(raw);
    let mut normalized = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => {
                let text = part.to_str().ok_or_else(|| {
                    IdentityError::InvalidSubdir(raw.to_owned(), "must be valid UTF-8")
                })?;
                if text.is_empty() || text == ".git" {
                    return Err(IdentityError::InvalidSubdir(
                        raw.to_owned(),
                        "`.git` and empty segments are forbidden",
                    ));
                }
                normalized.push(text);
            }
            _ => {
                return Err(IdentityError::InvalidSubdir(
                    raw.to_owned(),
                    "must not contain `.`, `..`, or root prefixes",
                ));
            }
        }
    }
    if normalized.is_empty() {
        return Err(IdentityError::InvalidSubdir(
            raw.to_owned(),
            "subdirectory must not be empty",
        ));
    }
    if raw.contains("//") {
        return Err(IdentityError::InvalidSubdir(
            raw.to_owned(),
            "empty path segments are forbidden",
        ));
    }
    Ok(normalized.join("/"))
}

fn is_valid_github_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && segment != ".."
        && segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

pub fn validate_slug(slug: &str) -> Result<(), &'static str> {
    if slug.is_empty() || slug.len() > 64 {
        return Err("must be 1..=64 characters");
    }
    if slug.contains(WIDGET_NAMESPACE_SEP) {
        return Err("must not contain `::`");
    }
    if slug.starts_with(RESERVED_HOST_PREFIX) {
        return Err("must not start with reserved prefix `__`");
    }
    if !slug
        .bytes()
        .next()
        .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    {
        return Err("must start with a lowercase ASCII letter or digit");
    }
    if !slug
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_'))
    {
        return Err("must contain only lowercase ASCII letters, digits, `-`, or `_`");
    }
    Ok(())
}

/// Host-assigned unique local alias used to prefix widgets (`<alias>::<id>`)
/// and facets (`<alias>.<key>`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct PluginAlias(String);

impl PluginAlias {
    pub fn new(raw: impl Into<String>) -> Result<Self, IdentityError> {
        let raw = raw.into();
        if RESERVED_ALIASES.contains(&raw.as_str()) {
            return Err(IdentityError::InvalidAlias(
                raw,
                "alias is reserved by the host",
            ));
        }
        validate_slug(&raw).map_err(|reason| IdentityError::InvalidAlias(raw.clone(), reason))?;
        Ok(Self(raw))
    }

    /// Assigns a deterministic alias from `preferred_slug` and `canonical_id`,
    /// disambiguating with `-<hash6>` when `taken` already contains the base alias.
    pub fn assign(
        preferred_slug: &str,
        canonical_id: &CanonicalPluginId,
        mut is_taken: impl FnMut(&str) -> bool,
    ) -> Self {
        let mut base: String = preferred_slug
            .to_ascii_lowercase()
            .chars()
            .map(|c| {
                if c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_' {
                    c
                } else {
                    '-'
                }
            })
            .collect();
        base = base.trim_matches(['-', '_']).to_owned();
        if base.is_empty()
            || RESERVED_ALIASES.contains(&base.as_str())
            || validate_slug(&base).is_err()
        {
            base = format!("p-{}", &canonical_id.short_hash()[..6]);
        }
        if !is_taken(&base) {
            return Self(base);
        }
        let hash = canonical_id.short_hash();
        let disambiguated = format!("{}-{}", &base[..base.len().min(50)], &hash[..6]);
        if !is_taken(&disambiguated) {
            return Self(disambiguated);
        }
        let full = format!("{}-{}", &base[..base.len().min(50)], hash);
        Self(full)
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PluginAlias {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for PluginAlias {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::new(raw).map_err(serde::de::Error::custom)
    }
}

/// Validated Git release tag for a root or monorepo-subdirectory plugin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionTag {
    pub raw: String,
    pub version: Version,
    pub subdir: Option<String>,
}

impl VersionTag {
    /// Parses a tag against the plugin's optional monorepo `subdir`:
    /// - root plugins require `v<semver>`
    /// - subdir plugins require `<subdir>/v<semver>`
    pub fn parse_for_subdir(
        tag: &str,
        expected_subdir: Option<&str>,
    ) -> Result<Self, IdentityError> {
        let version_str = match expected_subdir {
            None => tag.strip_prefix('v').ok_or_else(|| {
                IdentityError::InvalidVersionTag(tag.to_owned(), "root tag must match `v<semver>`")
            })?,
            Some(subdir) => {
                let prefix = format!("{subdir}/v");
                tag.strip_prefix(&prefix).ok_or_else(|| {
                    IdentityError::InvalidVersionTag(
                        tag.to_owned(),
                        "subdirectory tag must match `<subdir>/v<semver>`",
                    )
                })?
            }
        };
        let version = Version::parse(version_str).map_err(|_| {
            IdentityError::InvalidVersionTag(tag.to_owned(), "invalid SemVer version")
        })?;
        Ok(Self {
            raw: tag.to_owned(),
            version,
            subdir: expected_subdir.map(str::to_owned),
        })
    }

    /// Ensures the tag's SemVer equals the manifest's declared version.
    pub fn verify_matches_manifest(&self, manifest_version: &Version) -> Result<(), IdentityError> {
        if &self.version != manifest_version {
            return Err(IdentityError::InvalidVersionTag(
                self.raw.clone(),
                "tag version does not match manifest version",
            ));
        }
        Ok(())
    }
}

/// Origin-keyed stable item identity (`ProjectionPoint.point_key`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct ItemKey(String);

impl ItemKey {
    pub fn file(canonical_path: &Path) -> Self {
        Self(format!("file:{}", canonical_path.to_string_lossy()))
    }

    pub fn url_catalog(catalog_hash: &str, item_hash: &str) -> Self {
        Self(format!("url:{catalog_hash}:{item_hash}"))
    }

    pub fn namespaced(alias: &PluginAlias, local_id: &str) -> Result<Self, IdentityError> {
        if local_id.is_empty() {
            return Err(IdentityError::InvalidItemKey(
                format!("{alias}:"),
                "item id must not be empty",
            ));
        }
        Ok(Self(format!("{alias}:{local_id}")))
    }

    pub fn parse(raw: impl Into<String>) -> Result<Self, IdentityError> {
        let raw = raw.into();
        let Some((prefix, rest)) = raw.split_once(':') else {
            return Err(IdentityError::InvalidItemKey(
                raw,
                "item key must have `<origin>:<id>` form",
            ));
        };
        if prefix.is_empty() || rest.is_empty() {
            return Err(IdentityError::InvalidItemKey(
                raw,
                "origin prefix and id must be non-empty",
            ));
        }
        Ok(Self(raw))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ItemKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for ItemKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::parse(raw).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_github_id_lowercases_owner_repo_and_validates_subdir() {
        let id = CanonicalPluginId::parse("github.com/Alice/My-Plugin//plugins/sample").unwrap();
        assert_eq!(id.to_string(), "github.com/alice/my-plugin//plugins/sample");
        assert_eq!(id.subdir(), Some("plugins/sample"));

        let shorthand = CanonicalPluginId::parse("github:Alice/My-Plugin").unwrap();
        assert_eq!(shorthand.to_string(), "github.com/alice/my-plugin");

        assert!(CanonicalPluginId::parse("github.com/alice/repo//../escape").is_err());
        assert!(CanonicalPluginId::parse("github.com/alice/repo///abs").is_err());
        assert!(CanonicalPluginId::parse("github.com/alice/repo//.git/hooks").is_err());
        assert!(CanonicalPluginId::parse("github.com/alice/repo//a\\b").is_err());
    }

    #[test]
    fn alias_rejects_reserved_and_disambiguates_collisions() {
        assert!(PluginAlias::new("builtin").is_err());
        assert!(PluginAlias::new("std").is_err());
        assert!(PluginAlias::new("reactive").is_err());
        assert!(PluginAlias::new("__host").is_err());
        assert!(PluginAlias::new("a::b").is_err());

        let id = CanonicalPluginId::parse("github.com/alice/shapes").unwrap();
        let alias = PluginAlias::assign("shapes", &id, |candidate| candidate == "shapes");
        assert!(alias.as_str().starts_with("shapes-"));
        assert_eq!(alias.as_str().len(), "shapes-".len() + 6);
    }

    #[test]
    fn version_tags_enforce_root_and_subdir_conventions() {
        let root = VersionTag::parse_for_subdir("v1.2.3", None).unwrap();
        assert_eq!(root.version, Version::new(1, 2, 3));
        assert!(root.verify_matches_manifest(&Version::new(1, 2, 3)).is_ok());
        assert!(root
            .verify_matches_manifest(&Version::new(1, 2, 4))
            .is_err());
        assert!(VersionTag::parse_for_subdir("1.2.3", None).is_err());

        let sub = VersionTag::parse_for_subdir("plugins/foo/v0.4.0", Some("plugins/foo")).unwrap();
        assert_eq!(sub.version, Version::new(0, 4, 0));
        assert!(VersionTag::parse_for_subdir("v0.4.0", Some("plugins/foo")).is_err());
    }
}
