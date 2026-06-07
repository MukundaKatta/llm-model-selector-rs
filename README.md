# llm-model-selector

[![CI](https://github.com/MukundaKatta/llm-model-selector-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/MukundaKatta/llm-model-selector-rs/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](#license)

A tiny, dependency-free Rust library for choosing the best LLM model for a task
based on cost, capabilities, context-window size, and a quality-vs-cost
preference.

You give it a registry of models (or use the bundled defaults) and a set of task
requirements; it filters out anything that cannot satisfy the requirements and
returns the best remaining candidate. This is the kind of routing logic an agent
framework needs when deciding which model to send a given request to.

## Features

- Filter models by **cost cap**, **vision support**, **tool support**, and
  **minimum context window**.
- Two selection strategies: **cheapest that fits** (ties broken by quality) or
  **highest quality regardless of cost**.
- Bring your own registry, or start from a built-in set of representative
  Anthropic, OpenAI, and Google models.
- Zero dependencies, `no` external crates, panic-free comparisons (uses
  [`f64::total_cmp`], so `NaN` values in a registry never cause a panic).

## Installation

Add the crate to your `Cargo.toml`:

```toml
[dependencies]
llm-model-selector = { git = "https://github.com/MukundaKatta/llm-model-selector-rs" }
```

(Or run `cargo add llm-model-selector` once it is published to crates.io.)

## Usage

```rust
use llm_model_selector::{ModelSelector, TaskRequirements};

fn main() {
    let selector = ModelSelector::default();

    // 1. Cheapest model that supports vision and fits a budget.
    let req = TaskRequirements {
        max_cost_per_1k: Some(0.005),
        needs_vision: true,
        min_context_tokens: 100_000,
        ..Default::default()
    };
    let model = selector.select(&req).expect("a model should match");
    println!("cheapest match: {} ({})", model.id, model.provider);

    // 2. Highest-quality model, ignoring cost.
    let req = TaskRequirements { prefer_quality: true, ..Default::default() };
    let best = selector.select(&req).unwrap();
    println!("best quality: {} (score {})", best.id, best.quality_score);

    // 3. List every matching model, sorted by quality (highest first).
    for m in selector.all_matching(&TaskRequirements::default()) {
        println!("- {:<28} ${:.5}/1k in", m.id, m.input_cost_per_1k);
    }
}
```

### Custom registry

```rust
use llm_model_selector::{ModelSelector, ModelSpec, TaskRequirements};

let mut selector = ModelSelector::new(vec![
    // id, provider, context_tokens, vision, tools, input$/1k, output$/1k, quality
    ModelSpec::new("my-fast-model", "internal", 32_000, false, true, 0.0002, 0.0008, 0.6),
]);

// Register additional models at runtime.
selector.register(ModelSpec::new(
    "my-smart-model", "internal", 200_000, true, true, 0.004, 0.012, 0.95,
));

let pick = selector.select(&TaskRequirements::default()).unwrap();
assert_eq!(pick.id, "my-fast-model"); // cheapest
```

## API overview

| Item | Description |
| --- | --- |
| `ModelSpec` | A single model: id, provider, context window, vision/tool support, input/output cost per 1k tokens, and a relative quality score. |
| `ModelSpec::new(..)` | Convenience constructor for a `ModelSpec`. |
| `TaskRequirements` | The constraints for a task: `max_cost_per_1k`, `needs_vision`, `needs_tools`, `min_context_tokens`, and `prefer_quality`. Implements `Default`. |
| `ModelSelector::new(models)` | Build a selector from a custom registry. |
| `ModelSelector::default()` | Build a selector seeded with the built-in model registry. |
| `ModelSelector::select(&req)` | Return the single best matching model, or a `NoModelFound` error. |
| `ModelSelector::all_matching(&req)` | Return every matching model, sorted by quality descending. |
| `ModelSelector::register(spec)` | Add a model to the registry. |
| `ModelSelector::find(id)` | Look up a model by exact id. |
| `NoModelFound` | Error returned by `select` when nothing satisfies the requirements. |

### Selection semantics

- `select` filters the registry with the same rules as `all_matching`, then:
  - if `prefer_quality` is `true`, returns the highest `quality_score`;
  - otherwise returns the lowest `input_cost_per_1k`, breaking ties by higher
    `quality_score`.
- A model passes the filter only if it supports vision (when required), supports
  tools (when required), has a context window at least `min_context_tokens`, and
  has `input_cost_per_1k <= max_cost_per_1k` (when a cap is set).

> **Note:** the model entries returned by `ModelSelector::default()` (ids,
> pricing, and quality scores) are illustrative placeholders for demos and
> tests. Supply your own registry via `ModelSelector::new` for production
> routing.

## Development

```sh
cargo build
cargo test          # unit tests + doctests
cargo fmt --check
cargo clippy --all-targets -- -D warnings
```

## License

Licensed under the [MIT License](https://opensource.org/licenses/MIT).

[`f64::total_cmp`]: https://doc.rust-lang.org/std/primitive.f64.html#method.total_cmp
