//! The configuration file (`config.toml`) shared by the command line tool and the server.

use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::error::{Error, Result};

/// Name of the file looked for in the working directory.
pub const FILE_NAME: &str = "config.toml";
/// Environment variable naming the file to read instead.
pub const ENV_VAR: &str = "MAGMA_CONFIG";

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub speculative: Speculative,
}

/// Speculative decoding; see [`crate::draft`].
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Speculative {
    pub enabled: bool,
    /// The most tokens guessed ahead at once.
    pub max_draft: usize,
}

impl Default for Speculative {
    fn default() -> Self {
        Self {
            enabled: false,
            max_draft: 7,
        }
    }
}

impl Config {
    /// Read `explicit` if given, else the file named by `$MAGMA_CONFIG`, else `config.toml`
    /// in the working directory. Only the last may be missing: the defaults apply then.
    pub fn load(explicit: Option<&Path>) -> Result<Self> {
        let named = explicit
            .map(Path::to_path_buf)
            .or_else(|| std::env::var_os(ENV_VAR).filter(|v| !v.is_empty()).map(PathBuf::from));
        let (path, required) = match named {
            Some(path) => (path, true),
            None => (PathBuf::from(FILE_NAME), false),
        };
        match std::fs::read_to_string(&path) {
            Ok(text) => Self::parse(&text).map_err(|e| Error::InvalidInput(format!("{}: {e}", path.display()))),
            Err(e) if !required && e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(Error::InvalidInput(format!("reading {}: {e}", path.display()))),
        }
    }

    pub fn parse(text: &str) -> std::result::Result<Self, toml::de::Error> {
        toml::from_str(text)
    }

    /// Value for [`crate::session::GenerateParams::draft`]: 0 when speculative decoding is
    /// off.
    pub fn draft(&self) -> usize {
        if self.speculative.enabled { self.speculative.max_draft } else { 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_settings_take_their_defaults() {
        let c = Config::parse("").unwrap();
        assert_eq!(c, Config::default());
        assert_eq!(c.draft(), 0);
        assert_eq!(Config::parse("[speculative]\nenabled = true").unwrap().draft(), 7);
        assert_eq!(Config::parse("[speculative]\nenabled = true\nmax_draft = 3").unwrap().draft(), 3);
        assert_eq!(Config::parse("[speculative]\nmax_draft = 3").unwrap().draft(), 0);
    }

    #[test]
    fn mistakes_are_reported() {
        assert!(Config::parse("[speculative]\nenabld = true").is_err());
        assert!(Config::parse("[speculative]\nenabled = \"yes\"").is_err());
        assert!(Config::parse("[speculation]").is_err());
    }

    #[test]
    fn the_shipped_file_is_valid_and_states_the_defaults() {
        let shipped = include_str!("../../../config.toml");
        assert_eq!(Config::parse(shipped).unwrap(), Config::default());
    }

    #[test]
    fn a_named_file_must_exist() {
        assert!(Config::load(Some(Path::new("/nonexistent/magma.toml"))).is_err());
    }
}
