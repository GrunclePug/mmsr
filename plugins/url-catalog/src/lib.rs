//! Bundled `builtin:url-catalog` source and action plugin wrapping `url_catalog`.

// The host's tests compile `crawler.rs` in place, where this crate is a
// dependency: the crawler names it the same way here.
extern crate self as spatial_plugin_url_catalog;
pub mod actions;
pub mod crawler;
mod demo;
mod lock_file;
pub mod media;
pub mod plugin;
#[doc(hidden)]
pub mod runtime;
pub mod schema;

pub use actions::{
    action_descriptors, compute_linked_page_entries, ACTION_COPY_SOURCE_URL, ACTION_DOWNLOAD,
    ACTION_OPEN_LINKED_PAGE, ACTION_OPEN_SOURCE_URL, CAP_DOWNLOADED, CAP_HAS_LINKED_PAGE,
    CAP_HAS_SOURCE_URL, CAP_ORIGIN, CAP_STREAMABLE, LABEL_DOWNLOAD, LABEL_SAVING,
    LABEL_SHOW_IN_FILE_BROWSER, LABEL_TRY_AGAIN,
};
pub use media::{
    ensure_versioned_cache, file_stamp, CachePaths, MediaBackend, UrlCatalogBackend, CACHE_VERSION,
    CACHE_VERSION_DIR,
};
pub use plugin::{catalog_hash, stable_item_key, UrlCatalogPlugin, PLUGIN_VERSION};
pub use schema::{
    config_panel, default_entry_config, parse_catalog_entry, require_http_url, source_schema,
    validate_http_url, validate_source_config, ParsedCatalogEntry, PluginSettings,
    DEFAULT_MAX_CACHE_MIB, DEFAULT_MAX_FETCH_BYTES, PLUGIN_ID, SOURCE_ID,
};
