//! Pure-Rust WebAssembly Component packer, custom-section stripper, private-path scanner,
//! and bundled-plugin verifier for sandboxed viewer modules.

pub mod bundled;
pub mod pack;
pub mod verify;

pub use bundled::{check_bundled, check_bundled_with_forbid, BundledCheckReport};
pub use pack::{pack_guest, update_manifest_sha256, write_atomic_0644, PackOptions, PackOutput};
pub use verify::{
    is_sha256_hex, scan_forbidden_bytes, sha256_hex, strip_custom_sections, verify_component_bytes,
    verify_component_bytes_with_extra_scan, verify_file, verify_file_with_forbid,
    VerifiedComponent, ALLOWED_COMPONENT_IMPORTS, ALLOWED_COMPONENT_TYPE_IMPORTS,
    MAX_VIEWER_MODULE_BYTES, REQUIRED_COMPONENT_EXPORTS, SANDBOX_WASM_FEATURES,
    SUPPORTED_WIT_WORLD,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use wasm_encoder::{
        CodeSection, Component as EncComponent, ComponentExportKind, ComponentExportSection,
        ComponentImportSection, ComponentTypeRef, ComponentTypeSection, CustomSection, DataSection,
        Function, FunctionSection, MemorySection, MemoryType, Module as EncModule, StartSection,
        TypeSection, ValType,
    };

    /// Builds a minimal valid WebAssembly Component that imports `imports` (as empty instances)
    /// and exports `exports` (as no-op unit functions) with an optional embedded core module.
    fn build_test_component(
        imports: &[&str],
        exports: &[&str],
        core_module: Option<&[u8]>,
        custom_sections: &[(&str, &[u8])],
    ) -> Vec<u8> {
        let mut comp = EncComponent::new();

        // Type index 0: empty instance type (for imports).
        // Type index 1: `func ()` (for exports if needed).
        let mut types = ComponentTypeSection::new();
        types.instance(&wasm_encoder::InstanceType::new());
        types
            .function()
            .params::<[(&str, wasm_encoder::ComponentValType); 0], wasm_encoder::ComponentValType>(
                [],
            )
            .result(None);
        comp.section(&types);

        if !imports.is_empty() {
            let mut imp_sec = ComponentImportSection::new();
            for &name in imports {
                imp_sec.import(name, ComponentTypeRef::Instance(0));
            }
            comp.section(&imp_sec);
        }

        if let Some(core) = core_module {
            comp.section(&wasm_encoder::RawSection { id: 1, data: core });
        }

        if !exports.is_empty() {
            // Embed a minimal core module exporting a `() -> ()` function, instantiate it,
            // lift it to a component func, and export under each requested name.
            let mut stub_core = EncModule::new();
            let mut c_types = TypeSection::new();
            c_types.ty().function([], []);
            stub_core.section(&c_types);
            let mut c_funcs = FunctionSection::new();
            c_funcs.function(0);
            stub_core.section(&c_funcs);
            let mut c_exports = wasm_encoder::ExportSection::new();
            c_exports.export("f", wasm_encoder::ExportKind::Func, 0);
            stub_core.section(&c_exports);
            let mut c_code = CodeSection::new();
            let mut f = Function::new([]);
            f.instruction(&wasm_encoder::Instruction::End);
            c_code.function(&f);
            stub_core.section(&c_code);
            let stub_bytes = stub_core.finish();

            let core_mod_idx = u32::from(core_module.is_some());
            comp.section(&wasm_encoder::RawSection {
                id: 1,
                data: &stub_bytes,
            });

            let mut instances = wasm_encoder::InstanceSection::new();
            instances.instantiate(core_mod_idx, Vec::<(&str, wasm_encoder::ModuleArg)>::new());
            comp.section(&instances);

            let mut aliases = wasm_encoder::ComponentAliasSection::new();
            aliases.alias(wasm_encoder::Alias::CoreInstanceExport {
                instance: 0,
                kind: wasm_encoder::ExportKind::Func,
                name: "f",
            });
            comp.section(&aliases);

            let mut canonical = wasm_encoder::CanonicalFunctionSection::new();
            canonical.lift(0, 1, []);
            comp.section(&canonical);

            let mut exp_sec = ComponentExportSection::new();
            for &name in exports {
                exp_sec.export(name, ComponentExportKind::Func, 0, None);
            }
            comp.section(&exp_sec);
        }

        for &(name, data) in custom_sections {
            comp.section(&CustomSection {
                name: std::borrow::Cow::Borrowed(name),
                data: std::borrow::Cow::Borrowed(data),
            });
        }

        comp.finish()
    }

    fn build_minimal_core_module(with_start: bool, custom: Option<(&str, &[u8])>) -> Vec<u8> {
        let mut m = EncModule::new();
        let mut types = TypeSection::new();
        types.ty().function([], []);
        m.section(&types);
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        m.section(&funcs);
        if with_start {
            m.section(&StartSection { function_index: 0 });
        }
        let mut code = CodeSection::new();
        let mut f = Function::new([]);
        f.instruction(&wasm_encoder::Instruction::End);
        code.function(&f);
        m.section(&code);
        if let Some((name, data)) = custom {
            m.section(&CustomSection {
                name: std::borrow::Cow::Borrowed(name),
                data: std::borrow::Cow::Borrowed(data),
            });
        }
        m.finish()
    }

    #[test]
    fn strips_debug_name_and_producers_custom_sections_recursively() {
        let core_with_custom =
            build_minimal_core_module(false, Some(("producers", b"/home/dev/secret")));
        let raw_comp = build_test_component(
            &["spatial:viewer/host@1.0.0"],
            &["init", "on-event"],
            Some(&core_with_custom),
            &[
                ("producers", b"rustc /Users/dev/project"),
                ("name", b"debug_symbols"),
                (".debug_info", b"C:\\Users\\dev\\file.rs"),
            ],
        );

        // Unstripped component must fail verification (custom sections + leaked paths).
        assert!(verify_component_bytes(&raw_comp).is_err());

        // Stripped component passes cleanly with zero leaked bytes.
        let stripped = strip_custom_sections(&raw_comp).expect("strip custom sections");
        let verified = verify_component_bytes(&stripped).expect("verify stripped component");
        assert_eq!(verified.imports, vec!["spatial:viewer/host@1.0.0"]);
        assert_eq!(verified.exports, vec!["init", "on-event"]);
        assert!(stripped.len() < raw_comp.len());
    }

    #[test]
    fn rejects_raw_core_module_wasi_imports_missing_exports_and_start_section() {
        // 1. Raw core module rejected.
        let raw_core = build_minimal_core_module(false, None);
        let err = verify_component_bytes(&raw_core).unwrap_err().to_string();
        assert!(err.contains("WebAssembly Component"), "{err}");

        // 2. WASI import rejected.
        let wasi_comp =
            build_test_component(&["wasi:io/streams@0.2.0"], &["init", "on-event"], None, &[]);
        let err = verify_component_bytes(&wasi_comp).unwrap_err().to_string();
        assert!(err.contains("WASI"), "{err}");

        // 3. Unauthorized non-spatial import rejected.
        let bad_imp =
            build_test_component(&["acme:evil/fs@1.0.0"], &["init", "on-event"], None, &[]);
        let err = verify_component_bytes(&bad_imp).unwrap_err().to_string();
        assert!(err.contains("unauthorized component import"), "{err}");

        // 4. Missing required `on-event` export rejected.
        let missing_exp =
            build_test_component(&["spatial:viewer/host@1.0.0"], &["init"], None, &[]);
        let err = verify_component_bytes(&missing_exp)
            .unwrap_err()
            .to_string();
        assert!(err.contains("on-event"), "{err}");

        // 5. Core `start` section rejected.
        let start_core = build_minimal_core_module(true, None);
        let start_comp = build_test_component(
            &["spatial:viewer/host@1.0.0"],
            &["init", "on-event"],
            Some(&start_core),
            &[],
        );
        let err = verify_component_bytes(&start_comp).unwrap_err().to_string();
        assert!(err.contains("start"), "{err}");
    }

    #[test]
    fn rejects_complexity_limit_violations_and_forbidden_private_strings() {
        // Too many functions (> MAX_TOTAL_FUNCTIONS).
        let mut big_core = EncModule::new();
        let mut types = TypeSection::new();
        types.ty().function([], []);
        big_core.section(&types);
        let mut funcs = FunctionSection::new();
        let mut code = CodeSection::new();
        for _ in 0..(verify::MAX_TOTAL_FUNCTIONS + 1) {
            funcs.function(0);
            let mut f = Function::new([]);
            f.instruction(&wasm_encoder::Instruction::End);
            code.function(&f);
        }
        big_core.section(&funcs);
        big_core.section(&code);
        let big_comp = build_test_component(
            &["spatial:viewer/host@1.0.0"],
            &["init", "on-event"],
            Some(&big_core.finish()),
            &[],
        );
        let err = verify_component_bytes(&big_comp).unwrap_err().to_string();
        assert!(err.contains("function count"), "{err}");

        // Forbidden local filesystem paths embedded inside a core data segment (not a custom section!).
        for leaked in [
            b"/home/alice/project".as_slice(),
            b"/Users/alice/src".as_slice(),
            b"C:\\Users\\alice".as_slice(),
            b"/root/secret".as_slice(),
        ] {
            let mut leaky_core = EncModule::new();
            let mut mems = MemorySection::new();
            mems.memory(MemoryType {
                minimum: 1,
                maximum: Some(1),
                memory64: false,
                shared: false,
                page_size_log2: None,
            });
            leaky_core.section(&mems);
            let mut data = DataSection::new();
            data.active(
                0,
                &wasm_encoder::ConstExpr::i32_const(0),
                leaked.iter().copied(),
            );
            leaky_core.section(&data);
            let leaky_comp = build_test_component(
                &["spatial:viewer/host@1.0.0"],
                &["init", "on-event"],
                Some(&leaky_core.finish()),
                &[],
            );
            let err = verify_component_bytes(&leaky_comp).unwrap_err().to_string();
            assert!(err.contains("forbidden"), "leaked {leaked:?}: {err}");
        }

        // Caller-supplied case-insensitive private repository markers are also rejected.
        {
            let mut leaky_core = EncModule::new();
            let mut mems = MemorySection::new();
            mems.memory(MemoryType {
                minimum: 1,
                maximum: Some(1),
                memory64: false,
                shared: false,
                page_size_log2: None,
            });
            leaky_core.section(&mems);
            let mut data = DataSection::new();
            data.active(
                0,
                &wasm_encoder::ConstExpr::i32_const(0),
                b"PrivateMonorepoMarker".iter().copied(),
            );
            leaky_core.section(&data);
            let leaky_comp = build_test_component(
                &["spatial:viewer/host@1.0.0"],
                &["init", "on-event"],
                Some(&leaky_core.finish()),
                &[],
            );
            let err =
                verify_component_bytes_with_extra_scan(&leaky_comp, &["privatemonorepomarker"])
                    .unwrap_err()
                    .to_string();
            assert!(err.contains("forbidden"), "{err}");
        }

        // Too many locals in a single function.
        let mut local_core = EncModule::new();
        let mut ltypes = TypeSection::new();
        ltypes.ty().function([], []);
        local_core.section(&ltypes);
        let mut lfuncs = FunctionSection::new();
        lfuncs.function(0);
        local_core.section(&lfuncs);
        let mut lcode = CodeSection::new();
        let mut lf = Function::new([(verify::MAX_LOCALS_PER_FUNCTION + 1, ValType::I32)]);
        lf.instruction(&wasm_encoder::Instruction::End);
        lcode.function(&lf);
        local_core.section(&lcode);
        let local_comp = build_test_component(
            &["spatial:viewer/host@1.0.0"],
            &["init", "on-event"],
            Some(&local_core.finish()),
            &[],
        );
        let err = verify_component_bytes(&local_comp).unwrap_err().to_string();
        assert!(err.contains("locals"), "{err}");
    }

    #[test]
    fn check_bundled_and_atomic_write_verify_pinned_sha256_and_detect_tampering() {
        let tmp_root: PathBuf =
            std::env::temp_dir().join(format!("spatial-viewer-pack-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_root);
        let plugin_dir = tmp_root.join("plugins").join("demo");
        let wasm_path = plugin_dir.join("viewer").join("demo.wasm");

        let valid_comp = build_test_component(
            &["spatial:viewer/ui@1.0.0"],
            &["init", "on-event"],
            None,
            &[],
        );
        write_atomic_0644(&wasm_path, &valid_comp).expect("atomic write");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&wasm_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o644);
        }

        let digest = sha256_hex(&valid_comp);
        let manifest_path = plugin_dir.join("spatial-plugin.toml");
        let manifest_toml = format!(
            "id = \"demo\"\nversion = \"0.1.0\"\nruntime = \"wasm\"\nhost_api = \"^1\"\n\n\
             [[viewer_modules]]\nid = \"demo-mod\"\npath = \"viewer/demo.wasm\"\n\
             sha256 = \"{digest}\"\nwit_world = \"{SUPPORTED_WIT_WORLD}\"\n\
             surfaces = [\"ui\"]\n"
        );
        write_atomic_0644(&manifest_path, manifest_toml.as_bytes()).expect("write manifest");

        // Happy path passes.
        let reports = check_bundled(&tmp_root, false).expect("check_bundled passes");
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].sha256, digest);
        assert_eq!(reports[0].module_id, "demo-mod");

        // Updating sha256 to a wrong digest makes check_bundled fail.
        let wrong_sha = "0".repeat(64);
        update_manifest_sha256(&manifest_path, Some("demo-mod"), &wrong_sha)
            .expect("update manifest sha256");
        let err = check_bundled(&tmp_root, false).unwrap_err().to_string();
        assert!(err.contains("demo::demo-mod"), "{err}");

        let _ = std::fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn update_manifest_handles_reordered_keys_comments_subtables_and_validates_sha_and_forbid() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "spatial-viewer-pack-manifest-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let manifest_path = tmp_dir.join("spatial-plugin.toml");
        let old_sha = "a".repeat(64);
        let new_sha = "b".repeat(64);
        let content = format!(
            "id = \"demo\"\n\n\
             [[viewer_modules]]\n\
             sha256 = \"{old_sha}\" # pinned digest\n\
             id = \"mod-a\" # inline comment\n\
             [viewer_modules.limits]\n\
             max_memory_mib = 32\n\n\
             [[viewer_modules]]\n\
             id = 'mod-b'\n\
             sha256 = \"{old_sha}\"\n"
        );
        write_atomic_0644(&manifest_path, content.as_bytes()).unwrap();

        // Rejects invalid SHA-256 on public API.
        assert!(update_manifest_sha256(&manifest_path, Some("mod-a"), "not-a-sha").is_err());

        // Updates mod-a even though `sha256` precedes `id`, has inline comments, and has a subtable.
        update_manifest_sha256(&manifest_path, Some("mod-a"), &new_sha).unwrap();
        let updated = std::fs::read_to_string(&manifest_path).unwrap();
        assert!(updated.contains(&format!("sha256 = \"{new_sha}\"\nid = \"mod-a\"")));
        assert!(updated.contains(&format!("id = 'mod-b'\nsha256 = \"{old_sha}\"")));

        // Short explicit `--forbid` needles (e.g. 3 bytes) are scanned, and empty markers fail.
        assert!(scan_forbidden_bytes(b"hello src/main.rs world", &["src"]).is_err());
        assert!(scan_forbidden_bytes(b"hello", &[""]).is_err());

        // Arbitrary custom sections (e.g. sourceMappingURL) are rejected by verify_component_bytes.
        let with_custom = build_test_component(
            &["spatial:viewer/host@1.0.0"],
            &["init", "on-event"],
            None,
            &[("sourceMappingURL", b"http://example.invalid/map")],
        );
        assert!(verify_component_bytes(&with_custom).is_err());

        // Rustc wrapper rewrites `-C metadata=<hash>` on wasm32 only, preserving extra-filename.
        let wasm_args: Vec<std::ffi::OsString> = [
            "--crate-name",
            "spatial_viewer_sdk",
            "--target",
            "wasm32-unknown-unknown",
            "-C",
            "metadata=deadbeef",
            "-C",
            "extra-filename=-12345678",
        ]
        .into_iter()
        .map(Into::into)
        .collect();
        let rewritten = pack::rewrite_wasm_rustc_args(&wasm_args, "0.1.0");
        assert!(rewritten
            .iter()
            .any(|a| a == "metadata=spatial_viewer_sdk-0.1.0"));
        assert!(rewritten.iter().any(|a| a == "extra-filename=-12345678"));

        let host_args: Vec<std::ffi::OsString> =
            ["--crate-name", "proc_macro_dep", "-C", "metadata=deadbeef"]
                .into_iter()
                .map(Into::into)
                .collect();
        assert_eq!(
            pack::rewrite_wasm_rustc_args(&host_args, "0.1.0"),
            host_args
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
