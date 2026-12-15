//! The configuration file (`config.toml`) shared by the command line tool and the server.

use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::error::{Error, Result};
use crate::plan::ParallelParams;

/// Name of the file looked for in the working directory.
pub const FILE_NAME: &str = "config.toml";
/// Environment variable naming the file to read instead.
pub const ENV_VAR: &str = "MAGMA_CONFIG";

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub generation: Generation,
    pub speculative: Speculative,
    pub parallel: Parallel,
}

/// Defaults for what a request or the command line leaves open.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Generation {
    /// The most tokens of one reply.
    pub max_tokens: Option<usize>,
    /// How much the model reasons before it answers: `"none"` (or `"off"`) for not at all,
    /// otherwise a level the model's chat template knows.
    pub reasoning_effort: Option<String>,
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

/// Planned parallel decoding; see [`crate::plan`].
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Parallel {
    pub enabled: bool,
    /// The most parts of an answer written side by side.
    pub max_chunks: usize,
    /// The most tokens of one part.
    pub chunk_tokens: usize,
    /// The most tokens of the outline.
    pub plan_tokens: usize,
    /// Check the places where parts meet and write again what does not fit.
    pub repair: bool,
    /// Fit the plan to the length that the model expects its answer to have.
    pub adaptive: bool,
}

impl Default for Parallel {
    fn default() -> Self {
        let p = ParallelParams::default();
        Self {
            enabled: false,
            max_chunks: p.max_chunks,
            chunk_tokens: p.chunk_tokens,
            plan_tokens: p.plan_tokens,
            repair: p.repair,
            adaptive: p.adaptive,
        }
    }
}

impl Parallel {
    /// The settings, whether enabled or not.
    pub fn params(&self) -> ParallelParams {
        ParallelParams {
            max_chunks: self.max_chunks,
            chunk_tokens: self.chunk_tokens,
            plan_tokens: self.plan_tokens,
            repair: self.repair,
            adaptive: self.adaptive,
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
            Ok(text) => Self::parse(&text)
                .map_err(|e| e.to_string())
                .and_then(|config| config.validate().map(|()| config))
                .map_err(|e| Error::InvalidInput(format!("{}: {e}", path.display()))),
            Err(e) if !required && e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(Error::InvalidInput(format!("reading {}: {e}", path.display()))),
        }
    }

    pub fn parse(text: &str) -> std::result::Result<Self, toml::de::Error> {
        toml::from_str(text)
    }

    /// What parsing cannot tell: values of the right type that make no sense.
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.generation.max_tokens == Some(0) {
            return Err("`generation.max_tokens` must be at least 1".into());
        }
        if self.generation.reasoning_effort.as_deref().is_some_and(|e| e.trim().is_empty()) {
            return Err("`generation.reasoning_effort` must not be empty".into());
        }
        Ok(())
    }

    /// Value for [`crate::session::GenerateParams::draft`]: 0 when speculative decoding is
    /// off.
    pub fn draft(&self) -> usize {
        if self.speculative.enabled { self.speculative.max_draft } else { 0 }
    }

    /// Value for [`crate::session::GenerateParams::parallel`]: `None` when planned parallel
    /// decoding is off.
    pub fn parallel(&self) -> Option<ParallelParams> {
        self.parallel.enabled.then(|| self.parallel.params())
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

        assert_eq!(c.parallel(), None);
        assert_eq!(Config::parse("[parallel]\nmax_chunks = 4").unwrap().parallel(), None);
        let on = Config::parse("[parallel]\nenabled = true\nmax_chunks = 4\nrepair = false\nadaptive = true").unwrap();
        let expected = ParallelParams {
            max_chunks: 4,
            repair: false,
            adaptive: true,
            ..ParallelParams::default()
        };
        assert_eq!(on.parallel(), Some(expected));
    }

    #[test]
    fn generation_defaults() {
        let c = Config::parse("").unwrap();
        assert_eq!((c.generation.max_tokens, c.generation.reasoning_effort.as_deref()), (None, None));
        let c = Config::parse("[generation]\nmax_tokens = 300\nreasoning_effort = \"low\"").unwrap();
        assert_eq!((c.generation.max_tokens, c.generation.reasoning_effort.as_deref()), (Some(300), Some("low")));
        assert!(c.validate().is_ok());
        assert!(Config::parse("[generation]\nmax_tokens = 0").unwrap().validate().is_err());
        assert!(Config::parse("[generation]\nreasoning_effort = \" \"").unwrap().validate().is_err());
        assert!(Config::parse("[generation]\nmax_tokens = -1").is_err());
        assert!(Config::parse("[generation]\nreasoning = \"low\"").is_err());
    }

    #[test]
    fn mistakes_are_reported() {
        assert!(Config::parse("[speculative]\nenabld = true").is_err());
        assert!(Config::parse("[speculative]\nenabled = \"yes\"").is_err());
        assert!(Config::parse("[speculation]").is_err());
        assert!(Config::parse("[parallel]\nchunks = 4").is_err());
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
