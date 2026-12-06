//! ASCII banner (`g4f logo`).

use std::io::{IsTerminal, Write};

const LINES: &[&str] = &[
    r"  ██████╗  ██╗  ██╗ ███████╗            ██████╗   ██████╗ ",
    r" ██╔════╝  ██║  ██║ ██╔════╝           ██╔════╝  ██╔═══██╗",
    r" ██║  ███╗ ███████║ █████╗    ██████╗  ██║  ███╗ ██║   ██║",
    r" ██║   ██║ ╚════██║ ██╔══╝    ╚═════╝  ██║   ██║ ██║   ██║",
    r" ╚██████╔╝      ██║ ██║                ╚██████╔╝ ╚██████╔╝",
    r"  ╚═════╝       ╚═╝ ╚═╝                 ╚═════╝   ╚═════╝ ",
];

const SUBTITLE: &str = "      ⚡ Autonomous AI Reverse Engine • Native Rust Runtime ⚡";

type Rgb = (u8, u8, u8);

const LOGO_GRADIENT: &[Rgb] = &[
    (0, 245, 255),
    (110, 115, 255),
    (200, 75, 250),
    (255, 75, 160),
    (0, 240, 195),
];

const SUB_GRADIENT: &[Rgb] = &[
    (90, 220, 255),
    (175, 130, 255),
    (255, 110, 195),
    (80, 235, 185),
];

fn lerp(a: Rgb, b: Rgb, t: f64) -> Rgb {
    let mix = |x: u8, y: u8| (f64::from(x) + (f64::from(y) - f64::from(x)) * t).round() as u8;
    (mix(a.0, b.0), mix(a.1, b.1), mix(a.2, b.2))
}

fn sample(stops: &[Rgb], t: f64) -> Rgb {
    if stops.is_empty() {
        return (255, 255, 255);
    }
    if stops.len() == 1 || t <= 0.0 {
        return stops[0];
    }
    if t >= 1.0 {
        return stops[stops.len() - 1];
    }
    let pos = t * (stops.len() - 1) as f64;
    let idx = (pos.floor() as usize).min(stops.len() - 2);
    lerp(stops[idx], stops[idx + 1], pos - idx as f64)
}

fn colors_enabled() -> bool {
    for key in ["FORCE_COLOR", "G4F_COLOR"] {
        if let Ok(value) = std::env::var(key) {
            if !value.is_empty() && value != "0" {
                return true;
            }
        }
    }
    if std::env::var_os("NO_COLOR").is_some() {
        return false;
    }
    if std::env::var("TERM").is_ok_and(|term| term == "dumb") {
        return false;
    }
    std::io::stdout().is_terminal()
}

pub fn render(colored: bool) -> String {
    let mut out = String::from("\n");
    let width = LINES.iter().map(|line| line.chars().count()).max().unwrap_or(1);
    for line in LINES {
        if !colored {
            out.push_str(line);
            out.push('\n');
            continue;
        }
        for (x, ch) in line.chars().enumerate() {
            if ch == ' ' {
                out.push(' ');
                continue;
            }
            let (r, g, b) = sample(LOGO_GRADIENT, x as f64 / width as f64);
            out.push_str(&format!("\x1b[38;2;{r};{g};{b}m{ch}\x1b[0m"));
        }
        out.push('\n');
    }
    out.push('\n');
    if colored {
        let width = SUBTITLE.chars().count().max(1);
        for (x, ch) in SUBTITLE.chars().enumerate() {
            if ch == ' ' {
                out.push(' ');
                continue;
            }
            let (r, g, b) = sample(SUB_GRADIENT, x as f64 / width as f64);
            out.push_str(&format!("\x1b[38;2;{r};{g};{b}m{ch}\x1b[0m"));
        }
    } else {
        out.push_str(SUBTITLE);
    }
    out.push_str("\n\n");
    out
}

pub fn print() {
    print!("{}", render(colors_enabled()));
    let _ = std::io::stdout().flush();
}
