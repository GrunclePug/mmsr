use spatial_plugin_dimensions::Dimensions;
use spatial_sdk::{PluginServer, Result};

fn main() -> Result<()> {
    let plugin = Dimensions::new();
    PluginServer::new(plugin.clone()).with_layout(plugin).run()
}
