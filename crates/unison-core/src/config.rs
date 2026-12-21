//! Settings file (TOML).

use crate::plan::{Role, Settings};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Game {
    pub name: String,
    pub exe: PathBuf,
    /// Command-line arguments for calibration runs.
    #[serde(default)]
    pub args: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub settings: Settings,
    /// GpuInfo::key -> role. GPUs not listed get the default role.
    #[serde(default)]
    pub roles: BTreeMap<String, Role>,
    #[serde(default)]
    pub games: Vec<Game>,
}

impl Config {
    /// `UNISON_CONFIG`, or unison.toml in the working folder.
    pub fn default_path() -> PathBuf {
        std::env::var_os("UNISON_CONFIG")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("unison.toml"))
    }

    /// A missing file gives the defaults.
    pub fn load(path: &Path) -> anyhow::Result<Config> {
        match std::fs::read_to_string(path) {
            Ok(text) => Ok(toml::from_str(&text)?),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Config::default()),
            Err(e) => Err(e.into()),
        }
    }

    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        std::fs::write(path, toml::to_string_pretty(self)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::SplitMode;

    #[test]
    fn round_trip() {
        let mut c = Config::default();
        c.settings.mode = SplitMode::PassSplit;
        c.settings.frame_warp = false;
        c.roles
            .insert("10de:2c02:NVIDIA GeForce RTX 5080".into(), Role::Display);
        c.games.push(Game {
            name: "Crysis".into(),
            exe: PathBuf::from(r"C:\Games\Crysis\Bin64\Crysis.exe"),
            args: "-dx10".into(),
        });
        let text = toml::to_string_pretty(&c).unwrap();
        assert_eq!(toml::from_str::<Config>(&text).unwrap(), c);
    }

    #[test]
    fn empty_file_gives_defaults() {
        assert_eq!(toml::from_str::<Config>("").unwrap(), Config::default());
    }
}
