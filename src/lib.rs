/*!
llm-model-selector: select the best LLM model for a task.

Given a registry of [`ModelSpec`] entries and a set of [`TaskRequirements`]
(cost cap, capability flags, context-window size, and a quality-vs-cost
preference), [`ModelSelector`] filters out models that cannot satisfy the
requirements and returns the best remaining candidate.

```rust
use llm_model_selector::{ModelSelector, TaskRequirements};

let selector = ModelSelector::default();

// Cheapest model that fits a budget and a 4k context window.
let req = TaskRequirements {
    max_cost_per_1k: Some(0.01),
    min_context_tokens: 4096,
    ..Default::default()
};
let model = selector.select(&req).unwrap();
assert!(!model.id.is_empty());
assert!(model.input_cost_per_1k <= 0.01);

// Prefer the highest-quality model regardless of cost.
let req = TaskRequirements { prefer_quality: true, ..Default::default() };
let best = selector.select(&req).unwrap();
assert!(best.quality_score >= model.quality_score);
```
*/

use std::fmt;

/// A model specification with capabilities and pricing.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelSpec {
    pub id: String,
    pub provider: String,
    pub context_tokens: usize,
    pub supports_vision: bool,
    pub supports_tools: bool,
    /// USD per 1k input tokens
    pub input_cost_per_1k: f64,
    /// USD per 1k output tokens
    pub output_cost_per_1k: f64,
    /// Relative quality score (higher = better)
    pub quality_score: f64,
}

impl ModelSpec {
    /// Construct a [`ModelSpec`].
    ///
    /// `input` and `output` are USD per 1k tokens; `quality` is a relative
    /// score where higher is better.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: &str,
        provider: &str,
        context_tokens: usize,
        vision: bool,
        tools: bool,
        input: f64,
        output: f64,
        quality: f64,
    ) -> Self {
        Self {
            id: id.to_string(),
            provider: provider.to_string(),
            context_tokens,
            supports_vision: vision,
            supports_tools: tools,
            input_cost_per_1k: input,
            output_cost_per_1k: output,
            quality_score: quality,
        }
    }
}

/// Requirements for a task.
#[derive(Debug, Clone, Default)]
pub struct TaskRequirements {
    /// Max cost per 1k tokens (input). None = no constraint.
    pub max_cost_per_1k: Option<f64>,
    pub needs_vision: bool,
    pub needs_tools: bool,
    /// Minimum context window needed.
    pub min_context_tokens: usize,
    /// Prefer higher quality over lower cost when true.
    pub prefer_quality: bool,
}

/// Error when no model matches the requirements.
#[derive(Debug)]
pub struct NoModelFound {
    pub reason: String,
}

impl fmt::Display for NoModelFound {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "no model found: {}", self.reason)
    }
}

impl std::error::Error for NoModelFound {}

/// Selects models from a registry based on task requirements.
pub struct ModelSelector {
    models: Vec<ModelSpec>,
}

impl Default for ModelSelector {
    /// Built-in selector seeded with a representative registry of Anthropic,
    /// OpenAI, and Google models.
    ///
    /// The bundled entries are illustrative defaults; supply your own registry
    /// via [`ModelSelector::new`] for production routing.
    fn default() -> Self {
        Self::new(vec![
            ModelSpec::new(
                "claude-haiku-4-5-20251001",
                "anthropic",
                200_000,
                true,
                true,
                0.0008,
                0.004,
                0.7,
            ),
            ModelSpec::new(
                "claude-sonnet-4-6",
                "anthropic",
                200_000,
                true,
                true,
                0.003,
                0.015,
                0.85,
            ),
            ModelSpec::new(
                "claude-opus-4-7",
                "anthropic",
                1_000_000,
                true,
                true,
                0.015,
                0.075,
                0.98,
            ),
            ModelSpec::new("gpt-5.4", "openai", 128_000, true, true, 0.010, 0.030, 0.92),
            ModelSpec::new(
                "gpt-4o-mini",
                "openai",
                128_000,
                true,
                true,
                0.00015,
                0.0006,
                0.65,
            ),
            ModelSpec::new(
                "gemini-2.5-pro",
                "google",
                1_000_000,
                true,
                true,
                0.00125,
                0.010,
                0.88,
            ),
            ModelSpec::new(
                "gemini-2.5-flash",
                "google",
                1_000_000,
                true,
                true,
                0.0003,
                0.0025,
                0.72,
            ),
        ])
    }
}

impl ModelSelector {
    /// Create a selector backed by the given model registry.
    pub fn new(models: Vec<ModelSpec>) -> Self {
        Self { models }
    }

    /// Returns `true` if `model` satisfies every constraint in `req`.
    ///
    /// Shared by [`select`](Self::select) and
    /// [`all_matching`](Self::all_matching) so the filtering rules stay in one
    /// place.
    fn matches(model: &ModelSpec, req: &TaskRequirements) -> bool {
        if req.needs_vision && !model.supports_vision {
            return false;
        }
        if req.needs_tools && !model.supports_tools {
            return false;
        }
        if model.context_tokens < req.min_context_tokens {
            return false;
        }
        if let Some(max_cost) = req.max_cost_per_1k {
            if model.input_cost_per_1k > max_cost {
                return false;
            }
        }
        true
    }

    /// Select the best model for the given requirements.
    ///
    /// When `req.prefer_quality` is set, the highest-quality candidate is
    /// returned; otherwise the cheapest candidate (by input cost) is returned,
    /// with ties broken in favour of higher quality. Returns
    /// [`NoModelFound`] if no model in the registry satisfies the requirements.
    ///
    /// Comparisons use [`f64::total_cmp`], so the method never panics even if a
    /// registry entry contains `NaN` cost or quality values.
    pub fn select(&self, req: &TaskRequirements) -> Result<&ModelSpec, NoModelFound> {
        let candidates = self.all_matching(req);

        if candidates.is_empty() {
            return Err(NoModelFound {
                reason: "no model meets requirements".to_string(),
            });
        }

        let best = if req.prefer_quality {
            candidates
                .iter()
                .copied()
                .max_by(|a, b| a.quality_score.total_cmp(&b.quality_score))
        } else {
            // Minimize cost, break ties by quality.
            candidates.iter().copied().min_by(|a, b| {
                a.input_cost_per_1k
                    .total_cmp(&b.input_cost_per_1k)
                    .then(b.quality_score.total_cmp(&a.quality_score))
            })
        };

        best.ok_or_else(|| NoModelFound {
            reason: "empty after filter".to_string(),
        })
    }

    /// All models matching requirements, sorted by quality descending.
    pub fn all_matching(&self, req: &TaskRequirements) -> Vec<&ModelSpec> {
        let mut v: Vec<&ModelSpec> = self
            .models
            .iter()
            .filter(|m| Self::matches(m, req))
            .collect();
        v.sort_by(|a, b| b.quality_score.total_cmp(&a.quality_score));
        v
    }

    /// Register a custom model.
    pub fn register(&mut self, spec: ModelSpec) {
        self.models.push(spec);
    }

    /// Find a model by exact id.
    pub fn find(&self, id: &str) -> Option<&ModelSpec> {
        self.models.iter().find(|m| m.id == id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn selector() -> ModelSelector {
        ModelSelector::default()
    }

    #[test]
    fn default_has_models() {
        assert!(!selector().models.is_empty());
    }

    #[test]
    fn no_constraints_returns_cheapest() {
        let s = selector();
        let m = s.select(&TaskRequirements::default()).unwrap();
        assert!(!m.id.is_empty());
    }

    #[test]
    fn prefer_quality_returns_highest_score() {
        let s = selector();
        let req = TaskRequirements {
            prefer_quality: true,
            ..Default::default()
        };
        let m = s.select(&req).unwrap();
        // opus-4-7 has quality 0.98
        assert_eq!(m.id, "claude-opus-4-7");
    }

    #[test]
    fn cost_cap_filters_expensive() {
        let s = selector();
        let req = TaskRequirements {
            max_cost_per_1k: Some(0.0005),
            ..Default::default()
        };
        let m = s.select(&req).unwrap();
        assert!(m.input_cost_per_1k <= 0.0005);
    }

    #[test]
    fn min_context_filters_small() {
        let s = selector();
        let req = TaskRequirements {
            min_context_tokens: 500_000,
            ..Default::default()
        };
        let matches = s.all_matching(&req);
        for m in &matches {
            assert!(m.context_tokens >= 500_000);
        }
    }

    #[test]
    fn needs_vision_filters() {
        let s = ModelSelector::new(vec![
            ModelSpec::new("text-only", "test", 4096, false, false, 0.001, 0.001, 0.5),
            ModelSpec::new("vision-ok", "test", 4096, true, false, 0.002, 0.002, 0.6),
        ]);
        let req = TaskRequirements {
            needs_vision: true,
            ..Default::default()
        };
        let m = s.select(&req).unwrap();
        assert_eq!(m.id, "vision-ok");
    }

    #[test]
    fn impossible_req_returns_err() {
        let s = selector();
        let req = TaskRequirements {
            max_cost_per_1k: Some(0.000001),
            ..Default::default()
        };
        assert!(s.select(&req).is_err());
    }

    #[test]
    fn find_by_id() {
        let s = selector();
        assert!(s.find("claude-opus-4-7").is_some());
        assert!(s.find("does-not-exist").is_none());
    }

    #[test]
    fn register_custom_model() {
        let mut s = selector();
        let before = s.models.len();
        s.register(ModelSpec::new(
            "custom-model",
            "custom",
            8192,
            false,
            false,
            0.005,
            0.005,
            0.55,
        ));
        assert_eq!(s.models.len(), before + 1);
        assert!(s.find("custom-model").is_some());
    }

    #[test]
    fn all_matching_sorted_by_quality() {
        let s = selector();
        let req = TaskRequirements::default();
        let v = s.all_matching(&req);
        for i in 1..v.len() {
            assert!(v[i - 1].quality_score >= v[i].quality_score);
        }
    }

    #[test]
    fn all_matching_empty_on_impossible() {
        let s = selector();
        let req = TaskRequirements {
            max_cost_per_1k: Some(0.0),
            ..Default::default()
        };
        assert!(s.all_matching(&req).is_empty());
    }

    #[test]
    fn error_display() {
        let e = NoModelFound {
            reason: "too cheap".to_string(),
        };
        assert!(e.to_string().contains("too cheap"));
    }

    #[test]
    fn needs_tools_filters() {
        let s = ModelSelector::new(vec![
            ModelSpec::new("no-tools", "test", 4096, false, false, 0.001, 0.001, 0.5),
            ModelSpec::new("has-tools", "test", 4096, false, true, 0.001, 0.001, 0.5),
        ]);
        let req = TaskRequirements {
            needs_tools: true,
            ..Default::default()
        };
        let m = s.select(&req).unwrap();
        assert_eq!(m.id, "has-tools");
    }

    #[test]
    fn model_spec_fields() {
        let m = ModelSpec::new("test", "prov", 1024, true, false, 0.01, 0.02, 0.9);
        assert_eq!(m.context_tokens, 1024);
        assert!(m.supports_vision);
        assert!(!m.supports_tools);
    }

    #[test]
    fn no_constraints_picks_globally_cheapest() {
        let s = selector();
        let m = s.select(&TaskRequirements::default()).unwrap();
        // gpt-4o-mini has the lowest input cost in the default registry.
        assert_eq!(m.id, "gpt-4o-mini");
    }

    #[test]
    fn cost_tie_breaks_by_quality() {
        // Two models with identical cost: the higher-quality one wins.
        let s = ModelSelector::new(vec![
            ModelSpec::new("cheap-low-q", "test", 4096, false, false, 0.001, 0.001, 0.4),
            ModelSpec::new(
                "cheap-high-q",
                "test",
                4096,
                false,
                false,
                0.001,
                0.001,
                0.9,
            ),
        ]);
        let m = s.select(&TaskRequirements::default()).unwrap();
        assert_eq!(m.id, "cheap-high-q");
    }

    #[test]
    fn select_on_empty_registry_errors() {
        let s = ModelSelector::new(vec![]);
        let err = s.select(&TaskRequirements::default()).unwrap_err();
        assert!(err.to_string().contains("no model"));
    }

    #[test]
    fn combined_constraints_filter_together() {
        let s = selector();
        let req = TaskRequirements {
            needs_vision: true,
            needs_tools: true,
            min_context_tokens: 1_000_000,
            max_cost_per_1k: Some(0.002),
            ..Default::default()
        };
        // gemini-2.5-flash is the only entry with a 1M context under $0.002/1k.
        let m = s.select(&req).unwrap();
        assert_eq!(m.id, "gemini-2.5-flash");
    }

    #[test]
    fn nan_values_do_not_panic() {
        // total_cmp keeps select/all_matching panic-free even with NaN entries.
        let s = ModelSelector::new(vec![
            ModelSpec::new("normal", "test", 4096, false, false, 0.001, 0.001, 0.5),
            ModelSpec::new("nan-cost", "test", 4096, false, false, f64::NAN, 0.001, 0.5),
            ModelSpec::new(
                "nan-quality",
                "test",
                4096,
                false,
                false,
                0.002,
                0.001,
                f64::NAN,
            ),
        ]);
        // Should not panic in either ordering mode.
        let _ = s.select(&TaskRequirements::default()).unwrap();
        let _ = s.select(&TaskRequirements {
            prefer_quality: true,
            ..Default::default()
        });
        assert_eq!(s.all_matching(&TaskRequirements::default()).len(), 3);
    }

    #[test]
    fn default_trait_matches_associated_fn() {
        // ModelSelector::default() now resolves through the Default trait.
        let a: ModelSelector = Default::default();
        let b = ModelSelector::default();
        assert_eq!(a.models.len(), b.models.len());
    }
}
