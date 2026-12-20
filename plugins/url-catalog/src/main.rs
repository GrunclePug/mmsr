use spatial_plugin_url_catalog::UrlCatalogPlugin;
use spatial_sdk::{PluginIdentity, PluginServer};

fn main() -> spatial_sdk::Result<()> {
    let identity = PluginIdentity::from_env();
    let plugin = UrlCatalogPlugin::new();
    PluginServer::new(plugin.clone())
        .with_identity(identity)
        .with_source(plugin.clone())
        .with_crawler(spatial_plugin_url_catalog::crawler::Crawler::with_plugin(
            plugin.clone(),
        ))
        .with_action(plugin)
        .run()
}
