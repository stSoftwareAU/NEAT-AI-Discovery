//! Settings for the discovery experiments (Issue #2630).
//!
//! Unlike most tuning knobs, a value that cannot be parsed is an **error**, not
//! "unset": an experiment that silently ignored a mistyped override would
//! attribute its result to the wrong arm. The variables are documented in
//! `docs/CONFIGURATION.md`.

use crate::ffi_types::DiscoveryError;

const MODULE_RANKING_ENV: &str = "NEAT_AI_DISCOVERY_MODULE_RANKING";
const MODULE_RANKING_MIXING_ENV: &str = "NEAT_AI_DISCOVERY_MODULE_RANKING_MIXING";

/// How module history ranks the capped candidate shortlist (Issue #2630).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModuleRankingMode {
    /// The current ranking: posterior-mean weighting only (the control).
    Mean,
    /// Blend in one Thompson sample per module (the treatment).
    Thompson,
}

impl ModuleRankingMode {
    /// The name used by the environment variable and the run record.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Thompson => "thompson",
        }
    }
}

/// Explicit overrides for the module-ranking experiment. `None` = draw it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ModuleRankingOverrides {
    pub mode: Option<ModuleRankingMode>,
    pub mixing: Option<f64>,
}

/// Parse a raw `NEAT_AI_DISCOVERY_MODULE_RANKING` value.
///
/// Unset or blank returns `None`, so the run draws the mode.
pub fn parse_module_ranking(raw: Option<&str>) -> Result<Option<ModuleRankingMode>, String> {
    let value = raw.unwrap_or_default().trim();
    match value.to_ascii_lowercase().as_str() {
        "" => Ok(None),
        "mean" | "off" => Ok(Some(ModuleRankingMode::Mean)),
        "thompson" => Ok(Some(ModuleRankingMode::Thompson)),
        _ => Err(format!(
            "{MODULE_RANKING_ENV} must be `mean`, `off` or `thompson`, got `{value}`"
        )),
    }
}

/// Parse a raw `NEAT_AI_DISCOVERY_MODULE_RANKING_MIXING` value.
///
/// Unset or blank returns `None`, so the run draws the strength. `0` is a valid
/// override: it gives exactly the current ranking.
pub fn parse_module_ranking_mixing(raw: Option<&str>) -> Result<Option<f64>, String> {
    let value = raw.unwrap_or_default().trim();
    if value.is_empty() {
        return Ok(None);
    }
    match value.parse::<f64>() {
        Ok(mixing) if (0.0..=1.0).contains(&mixing) => Ok(Some(mixing)),
        _ => Err(format!(
            "{MODULE_RANKING_MIXING_ENV} must be a number from 0 to 1, got `{value}`"
        )),
    }
}

/// Read both module-ranking overrides from the environment.
///
/// Read on every analysis, not cached, so each run resolves its own settings.
pub fn module_ranking_overrides() -> Result<ModuleRankingOverrides, DiscoveryError> {
    let read = |name: &str| std::env::var(name).ok();
    let invalid = |detail| DiscoveryError::InvalidInput { detail };
    Ok(ModuleRankingOverrides {
        mode: parse_module_ranking(read(MODULE_RANKING_ENV).as_deref()).map_err(invalid)?,
        mixing: parse_module_ranking_mixing(read(MODULE_RANKING_MIXING_ENV).as_deref())
            .map_err(invalid)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_and_blank_values_are_drawn() {
        for raw in [None, Some(""), Some("  ")] {
            assert_eq!(parse_module_ranking(raw), Ok(None));
            assert_eq!(parse_module_ranking_mixing(raw), Ok(None));
        }
    }

    #[test]
    fn explicit_values_win_including_off_and_zero() {
        assert_eq!(
            parse_module_ranking(Some("off")),
            Ok(Some(ModuleRankingMode::Mean))
        );
        assert_eq!(
            parse_module_ranking(Some(" Thompson ")),
            Ok(Some(ModuleRankingMode::Thompson))
        );
        assert_eq!(parse_module_ranking_mixing(Some("0")), Ok(Some(0.0)));
        assert_eq!(parse_module_ranking_mixing(Some("1")), Ok(Some(1.0)));
    }

    #[test]
    fn invalid_values_are_rejected_by_name() {
        for raw in ["bayes", "1", "true"] {
            let error = parse_module_ranking(Some(raw)).unwrap_err();
            assert!(error.contains(MODULE_RANKING_ENV) && error.contains(raw));
        }
        for raw in ["-0.1", "1.01", "NaN", "inf", "half"] {
            let error = parse_module_ranking_mixing(Some(raw)).unwrap_err();
            assert!(error.contains(MODULE_RANKING_MIXING_ENV) && error.contains(raw));
        }
    }
}
