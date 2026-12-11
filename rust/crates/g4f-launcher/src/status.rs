//! `g4f status`.

use crate::browser;
use crate::paths;
use crate::pin;
use crate::python;
use crate::VERSION;

pub fn run(_args: &[String]) -> anyhow::Result<i32> {
    let exe = std::env::current_exe().unwrap_or_default();
    println!("g4f:        {VERSION} ({})", exe.display());
    println!("config dir: {}", paths::config_dir().display());
    println!("runtime:    {}", paths::install_dir().display());
    println!("cache:      {}", paths::cache_dir().display());

    match python::interpreter() {
        Ok(interp) => {
            println!("python:     {}", interp.display());
            if interp.managed {
                println!("            (launcher-managed runtime)");
            }
            match python::g4f_version(&interp) {
                Some(version) => println!("g4f:        installed {version}"),
                None if python::g4f_installed(&interp) => println!("g4f:        installed"),
                None => println!("g4f:        not installed (run: g4f upgrade)"),
            }
        }
        Err(err) => {
            println!("python:     not found ({err})");
            println!("g4f:        unavailable");
        }
    }

    match pin::read_pinned() {
        Some(version) => println!("g4f pin:    {version} ({})", pin::pin_file().display()),
        None => println!("g4f pin:    none (tracking the latest release)"),
    }
    if pin::builtin() {
        println!("g4f mode:   builtin/local checkout");
    }

    match browser::installed_binary() {
        Ok(path) => println!("browser:    {}", path.display()),
        Err(_) => println!("browser:    not installed (run: g4f browser install)"),
    }

    if let Some(version) = crate::turn::running_version() {
        println!("turn:       running ({version})");
    } else {
        println!("turn:       not running");

        if crate::turn::secret_present() {
            println!("turn secret: present ({})", crate::turn::secret_path().display());
        }
    }

    Ok(0)
}
