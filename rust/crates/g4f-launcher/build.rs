//! Embed the Polli sandbox assets that `g4f-go` embeds with `go:embed`.
//!
//! The files are generated from `bin/` by `g4f-go/sync-assets.sh`, but they
//! are tracked sources in `bin/`, so every checkout can embed them. The
//! runtime still prefers `G4F_POLLI_ASSETS` or a checkout for development.

use std::path::{Path, PathBuf};

const ASSETS: &[&str] = &[
    "sandbox-cli",
    "polli-sandbox-bootstrap.sh",
    "install-desktop.sh",
    "patch-xfce-menu.py",
    "sandbox-discover",
    "sandbox-docs",
    "start-browser",
];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    for name in ASSETS {
        println!("cargo:rerun-if-changed=../../../bin/{name}");
        println!("cargo:rerun-if-changed=../../../g4f-go/polli/assets/{name}");
    }

    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let repo = manifest
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    let candidates = [
        repo.join("g4f-go").join("polli").join("assets"),
        repo.join("bin"),
    ];
    let source = candidates.into_iter().find(|dir| {
        ASSETS.iter().all(|name| dir.join(name).is_file())
    });

    let mut generated = String::from("pub const ASSETS: &[(&str, &[u8])] = &[\n");
    if let Some(source) = source {
        for name in ASSETS {
            let path = source.join(name);
            generated.push_str(&format!(
                "    ({name:?}, include_bytes!({path:?})),\n",
                path = path.display().to_string()
            ));
        }
    }
    generated.push_str("];\n");

    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap_or_default());
    let _ = std::fs::write(out.join("polli_assets.rs"), generated);
}
