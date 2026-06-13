# llm-model-selector

A small, dependency-free Rust library for selecting the best LLM model for a
given task based on capability requirements and budget. Point it at a registry
of models (or use the built-in registry) and let it pick the cheapest model
that satisfies your constraints — or the highest-quality one when you ask for it.

## What it does

Given a set of `TaskRequirements` (max cost, minimum context window, whether you
need vision or tool use, and whether to prefer quality over cost), the selector
filters a list of `ModelSpec` entries and returns the best match:

- **Cost mode (default):** returns the cheapest model that meets the
  requirements, breaking ties by quality.
- **Quality mode (`prefer_quality: true`):** returns the highest-quality model
  that meets the requirements.

If no model satisfies the constraints, it returns a `NoModelFound` error.

## Installation

Add it to your `Cargo.toml`:

```toml
[dependencies]
llm-model-selector = { git = "https://github.com/MukundaKatta/llm-model-selector-rs" }
```

## Usage

```rust
use llm_model_selector::{ModelSelector, TaskRequirements};

let selector = ModelSelector::default();

let req = TaskRequirements {
    max_cost_per_1k: Some(0.01),
    needs_vision: false,
    min_context_tokens: 4096,
    ..Default::default()
};

let model = selector.select(&req).unwrap();
println!("selected: {} ({})", model.id, model.provider);
```

### Prefer quality over cost

```rust
use llm_model_selector::{ModelSelector, TaskRequirements};

let selector = ModelSelector::default();
let req = TaskRequirements { prefer_quality: true, ..Default::default() };
let best = selector.select(&req).unwrap();
```

### List every matching model

```rust
let matches = selector.all_matching(&req); // sorted by quality, descending
```

### Register your own models

```rust
use llm_model_selector::{ModelSelector, ModelSpec};

let mut selector = ModelSelector::default();
selector.register(ModelSpec::new(
    "my-model", "my-provider", 8_192,
    /* vision */ false, /* tools */ true,
    /* input $/1k */ 0.005, /* output $/1k */ 0.005,
    /* quality */ 0.55,
));
```

## API overview

| Type | Purpose |
| --- | --- |
| `ModelSpec` | Describes a model: id, provider, context window, vision/tool support, input/output cost per 1k tokens, and a relative quality score. |
| `TaskRequirements` | The constraints to select against. |
| `ModelSelector` | Holds a registry of models and performs selection. |
| `NoModelFound` | Error returned when nothing matches. |

Key `ModelSelector` methods: `default()`, `new(models)`, `select(&req)`,
`all_matching(&req)`, `register(spec)`, and `find(id)`.

The built-in `ModelSelector::default()` ships with a sample registry spanning
Anthropic, OpenAI, and Google models.

## Tech stack

- **Language:** Rust (edition 2021)
- **Dependencies:** none (standard library only)
- **License:** MIT

## Development

```sh
cargo build
cargo test
```
