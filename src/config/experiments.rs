//! Settings for the discovery experiments (Issues #2630, #2631).
//!
//! Unlike most tuning knobs, a value that cannot be parsed is an **error**, not
//! "unset": an experiment that silently ignored a mistyped override would
//! attribute its result to the wrong arm. The variables are documented in
//! `docs/CONFIGURATION.md`.

use crate::ffi_types::DiscoveryError;

const MODULE_RANKING_ENV: &str = "NEAT_AI_DISCOVERY_MODULE_RANKING";
const MODULE_RANKING_MIXING_ENV: &str = "NEAT_AI_DISCOVERY_MODULE_RANKING_MIXING";
const FAN_IN_MODE_ENV: &str = "NEAT_AI_DISCOVERY_FAN_IN_MODE";
const FAN_IN_EVIDENCE_SCALE_ENV: &str = "NEAT_AI_DISCOVERY_FAN_IN_EVIDENCE_SCALE";
const FAN_IN_REDUNDANCY_ENV: &str = "NEAT_AI_DISCOVERY_FAN_IN_REDUNDANCY";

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
    parse_number(MODULE_RANKING_MIXING_ENV, raw, 0.0, 1.0)
}

/// Parse a number from `low` to `high`. Unset or blank returns `None`.
fn parse_number(name: &str, raw: Option<&str>, low: f64, high: f64) -> Result<Option<f64>, String> {
    let value = raw.unwrap_or_default().trim();
    if value.is_empty() {
        return Ok(None);
    }
    match value.parse::<f64>() {
        Ok(number) if (low..=high).contains(&number) => Ok(Some(number)),
        _ => Err(format!(
            "{name} must be a number from {low} to {high}, got `{value}`"
        )),
    }
}

/// Read both module-ranking overrides from the environment.
///
/// Read on every analysis, not cached, so each run resolves its own settings.
pub fn module_ranking_overrides() -> Result<ModuleRankingOverrides, DiscoveryError> {
    Ok(ModuleRankingOverrides {
        mode: parse_module_ranking(read(MODULE_RANKING_ENV).as_deref()).map_err(invalid)?,
        mixing: parse_module_ranking_mixing(read(MODULE_RANKING_MIXING_ENV).as_deref())
            .map_err(invalid)?,
    })
}

fn read(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn invalid(detail: String) -> DiscoveryError {
    DiscoveryError::InvalidInput { detail }
}

/// What a detected fan-in pair becomes (Issue #2631).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FanInMode {
    /// One TANH neuron over both inputs (the control).
    FanIn,
    /// Evidence fusion where it beats that neuron on held-out rows (the
    /// treatment).
    EvidenceFusion,
}

impl FanInMode {
    /// The name used by the environment variable and the run record.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FanIn => "fan-in",
            Self::EvidenceFusion => "evidence-fusion",
        }
    }
}

/// Explicit overrides for the evidence-fusion experiment. `None` = draw it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EvidenceFusionOverrides {
    pub mode: Option<FanInMode>,
    pub scale: Option<f64>,
    pub redundancy: Option<f64>,
}

/// Parse a raw `NEAT_AI_DISCOVERY_FAN_IN_MODE` value.
///
/// Unset or blank returns `None`, so the run draws the mode.
pub fn parse_fan_in_mode(raw: Option<&str>) -> Result<Option<FanInMode>, String> {
    let value = raw.unwrap_or_default().trim();
    match value.to_ascii_lowercase().as_str() {
        "" => Ok(None),
        "fan-in" | "off" => Ok(Some(FanInMode::FanIn)),
        "evidence-fusion" => Ok(Some(FanInMode::EvidenceFusion)),
        _ => Err(format!(
            "{FAN_IN_MODE_ENV} must be `fan-in`, `off` or `evidence-fusion`, got `{value}`"
        )),
    }
}

/// Parse a raw `NEAT_AI_DISCOVERY_FAN_IN_EVIDENCE_SCALE` value.
///
/// The largest recorded input maps to this value before `atanh`. `0` would
/// erase the input and `1` would make it infinite evidence, so neither is valid.
pub fn parse_fan_in_evidence_scale(raw: Option<&str>) -> Result<Option<f64>, String> {
    parse_number(FAN_IN_EVIDENCE_SCALE_ENV, raw, 0.1, 0.95)
}

/// Parse a raw `NEAT_AI_DISCOVERY_FAN_IN_REDUNDANCY` value.
///
/// `0` is a valid override: only exactly uncorrelated evidence may be fused.
pub fn parse_fan_in_redundancy(raw: Option<&str>) -> Result<Option<f64>, String> {
    parse_number(FAN_IN_REDUNDANCY_ENV, raw, 0.0, 1.0)
}

/// Read the evidence-fusion overrides from the environment, on every analysis.
pub fn evidence_fusion_overrides() -> Result<EvidenceFusionOverrides, DiscoveryError> {
    Ok(EvidenceFusionOverrides {
        mode: parse_fan_in_mode(read(FAN_IN_MODE_ENV).as_deref()).map_err(invalid)?,
        scale: parse_fan_in_evidence_scale(read(FAN_IN_EVIDENCE_SCALE_ENV).as_deref())
            .map_err(invalid)?,
        redundancy: parse_fan_in_redundancy(read(FAN_IN_REDUNDANCY_ENV).as_deref())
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
            assert_eq!(parse_fan_in_mode(raw), Ok(None));
            assert_eq!(parse_fan_in_evidence_scale(raw), Ok(None));
            assert_eq!(parse_fan_in_redundancy(raw), Ok(None));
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
        assert_eq!(parse_fan_in_mode(Some("off")), Ok(Some(FanInMode::FanIn)));
        assert_eq!(
            parse_fan_in_mode(Some("Evidence-Fusion")),
            Ok(Some(FanInMode::EvidenceFusion))
        );
        assert_eq!(parse_fan_in_evidence_scale(Some("0.95")), Ok(Some(0.95)));
        assert_eq!(parse_fan_in_redundancy(Some("0")), Ok(Some(0.0)));
    }

    #[test]
    fn invalid_values_are_rejected_by_name() {
        for raw in ["bayes", "1", "true"] {
            let error = parse_module_ranking(Some(raw)).unwrap_err();
            assert!(error.contains(MODULE_RANKING_ENV) && error.contains(raw));
            let error = parse_fan_in_mode(Some(raw)).unwrap_err();
            assert!(error.contains(FAN_IN_MODE_ENV) && error.contains(raw));
        }
        for raw in ["-0.1", "1.01", "NaN", "inf", "half"] {
            let error = parse_module_ranking_mixing(Some(raw)).unwrap_err();
            assert!(error.contains(MODULE_RANKING_MIXING_ENV) && error.contains(raw));
            let error = parse_fan_in_redundancy(Some(raw)).unwrap_err();
            assert!(error.contains(FAN_IN_REDUNDANCY_ENV) && error.contains(raw));
        }
        for raw in ["0", "1", "-0.5", "NaN", "large"] {
            let error = parse_fan_in_evidence_scale(Some(raw)).unwrap_err();
            assert!(error.contains(FAN_IN_EVIDENCE_SCALE_ENV) && error.contains(raw));
        }
    }
}
