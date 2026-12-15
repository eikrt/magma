# magma

A GGUF runtime on Vulkan: it loads a model from a `.gguf` file and runs it with compute
shaders on any GPU that has a Vulkan driver. It comes as a library (`magma`), a command
line tool (`magma`) and an OpenAI-compatible server (`magma-server`).

## Features

- Vulkan compute backend, and a slow CPU backend that serves as the reference.
- Weights are used in their quantized form: F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q3_K, Q4_K,
  Q5_K, Q6_K, IQ4_NL and IQ4_XS.
- Chat templates (Jinja) from the model file, reasoning levels, tool calls, and output
  constrained by a grammar or a JSON schema.
- Speculative decoding: guesses the next tokens from earlier text and checks them in one
  step. Faster when the output repeats the context; the output stays the same.
- Planned parallel decoding: the model outlines its answer and then writes the parts side
  by side. Far fewer steps for long answers, but it changes the output.

## Supported models

Architectures (`general.architecture`): `llama`, `qwen2`, `qwen3`, `qwen35` and
`qwen4exp`, with a BPE tokenizer (`tokenizer.ggml.model = gpt2`). Split files are read
from their first shard.

## Building

You need Rust (edition 2024), `glslc` from shaderc to compile the shaders at build time,
and a Vulkan loader and driver at run time.

```sh
cargo build --release
```

`GLSLC` names another shader compiler binary. With Nix, `nix develop` provides all of it.

## Command line

```sh
magma run -m model.gguf -p "Once upon a time" -n 200
```

| Command    | What it does                                                        |
|------------|---------------------------------------------------------------------|
| `run`      | Generate a continuation of a prompt.                                |
| `inspect`  | Print a model's metadata and tensor table.                          |
| `tokenize` | Show how a text is split into tokens.                               |
| `top`      | Print the most likely next tokens after a prompt.                   |
| `bench`    | Measure prompt and generation speed (`--profile` for time per kernel). |
| `verify`   | Compare the Vulkan backend's logits with the CPU reference.         |

Options of `run`, besides the sampling ones (`--temp`, `--top-k`, `--top-p`, `--min-p`,
`--repeat-penalty`, `--seed`):

| Option             | Meaning                                                           |
|--------------------|-------------------------------------------------------------------|
| `-n`, `--max-tokens` | The most tokens to generate (default from the configuration, else 128). |
| `-c`, `--ctx`      | Context size in tokens (default 4096).                            |
| `--backend`        | `vulkan` (default) or `cpu`.                                      |
| `--draft N`        | Speculative decoding, guessing up to N tokens ahead (at most 7; 0 is off). |
| `--parallel N`     | Planned parallel decoding with up to N parts (at most 16; 0 is off). |
| `--stop STRING`    | Stop when this string is generated (repeatable).                  |
| `--no-special`     | Treat special tokens written in the prompt as plain text.         |
| `--config FILE`    | Configuration file.                                               |

`magma <command> --help` lists the rest.

## Server

```sh
magma-server -m model.gguf --port 8080
```

It listens on `127.0.0.1` unless `--host` says otherwise. There is no authentication, so
think before exposing it.

| Endpoint                    | Purpose                                  |
|-----------------------------|------------------------------------------|
| `POST /v1/chat/completions` | Chat, with streaming, tools and reasoning. |
| `POST /v1/completions`      | Plain text completion.                   |
| `GET /v1/models`            | The loaded model.                        |
| `GET /health`               | Liveness check.                          |

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Hello!"}],
  "stream": true
}'
```

Besides the usual OpenAI fields (`max_tokens`, `temperature`, `top_p`, `seed`, `stop`,
`stream`, `tools`, `tool_choice`, `response_format`, `reasoning_effort`), requests accept:

| Field                  | Meaning                                                        |
|------------------------|----------------------------------------------------------------|
| `top_k`, `min_p`, `repeat_penalty` | Further sampling settings.                         |
| `draft`                | Speculative decoding: the most tokens to guess ahead (0 is off). |
| `parallel`             | Planned parallel decoding on or off. Not used with tools, a response format or reasoning. |
| `enable_thinking`      | Turn reasoning on or off without naming a level.               |
| `chat_template_kwargs` | Further variables for the chat template.                       |

Reasoning is returned as `reasoning_content`. The prompt of the previous request stays in
the KV cache, and `usage.prompt_tokens_details.cached_tokens` reports how much was reused.

Other options: `--ctx`, `--backend`, `--model-id` (the name the API reports), `--config`
and `--log-prompts` (print every rendered chat prompt to stderr).

## Configuration

`magma run` and `magma-server` read a TOML file: the one given with `--config`, else the
path in `$MAGMA_CONFIG`, else `config.toml` in the working directory. Every setting is
optional. [`config.toml`](config.toml) describes each of them.

```toml
[generation]
max_tokens = 4096           # for requests that set no limit
# reasoning_effort = "medium"

[speculative]
enabled = false
max_draft = 7

[parallel]
enabled = false
max_chunks = 8              # parts written side by side
chunk_tokens = 192          # the most tokens of one part
plan_tokens = 160           # the most tokens of the outline
adaptive = false            # size the plan by the length the model expects its answer to have
repair = true               # rewrite openings that do not follow the previous part
```

Command line flags and request fields override the file.

### Planned parallel decoding

The parts are written without seeing each other's text, only the outline, so the answer
reads like a document in sections. It is meant for prompts that call for a long answer. It
applies to models without recurrent layers and to requests without a grammar or tools;
everything else, and answers that the model outlines in a single line, are generated as
usual.

## Layout

| Path                   | Contents                                                      |
|------------------------|---------------------------------------------------------------|
| `crates/magma`         | The library: GGUF reader, tokenizer, model, backends, sampler, grammar, templates, tools. |
| `crates/magma/shaders` | The GLSL compute kernels.                                     |
| `crates/magma-cli`     | The `magma` binary.                                           |
| `crates/magma-server`  | The `magma-server` binary.                                    |

## Testing

```sh
cargo test
magma verify -m model.gguf     # Vulkan against the CPU reference
```

## License

GNU General Public License, version 3 or (at your option) any later version. See [`LICENSE`](LICENSE).

## Citation

```bibtex
@software{korte_magma_2026,
  author  = {Korte, Eino},
  title   = {magma: a {GGUF} runtime on {Vulkan}},
  year    = {2026},
  version = {0.1.0},
  license = {GPL-3.0-or-later}
}
```
