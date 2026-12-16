# magma

A GGUF runtime on Vulkan and Metal: it loads a model from a `.gguf` file and runs it with
compute shaders on any GPU that has a Vulkan driver, or on Apple silicon. It comes as a
library (`magma`), a command line tool (`magma`) and an OpenAI-compatible server
(`magma-server`).

## Features

- Vulkan and Metal compute backends, and a slow CPU backend that serves as the reference.
- Weights are used in their quantized form: F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q3_K, Q4_K,
  Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_NL and IQ4_XS.
- Mixture-of-experts models on the GPU.
- Chat templates (Jinja) from the model file, reasoning levels, tool calls, and output
  constrained by a grammar or a JSON schema.
- Speculative decoding: guesses the next tokens from earlier text and checks them in one
  step. Faster when the output repeats the context; the output stays the same.
- Planned parallel decoding: the model outlines its answer and then writes the parts side
  by side. Far fewer steps for long answers, but it changes the output.
- Slots: the server generates several requests at once, evaluating a token of each in one
  step, for nearly the speed of one request each.
- Remote workers: the layers of a model that is too big for one GPU are divided between the
  GPUs of several machines.

## Supported models

Architectures (`general.architecture`): `llama`, `qwen2`, `qwen3`, `qwen3moe`, `qwen35`,
`qwen35moe` and `qwen4exp`, with a BPE tokenizer (`tokenizer.ggml.model = gpt2`). Split files
are read from their first shard.

Mixture-of-experts models need much memory for their speed: all experts have to be in
video memory, although a token uses only a few. A Mac lets the GPU use about three quarters of
its memory, 12 of 16 GB, which is enough for a 35B-A3B model in 2-bit quantization; magma says
so when a model is too large. The table of n-gram embeddings of `qwen4exp` (11.5 GB) stays on
disk, and is read where the text needs it.

## Building

You need Rust (edition 2024), and for the Vulkan backend `glslc` from shaderc to compile the
shaders at build time, and a Vulkan loader and driver at run time.

On a Mac (M1 or later), Rust and Xcode's command line tools are enough: the Metal kernels are
compiled when the program starts. Without `glslc` the build there leaves out the Vulkan
shaders; with it, and a Vulkan loader and MoltenVK, `--backend vulkan` works too.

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
| `verify`   | Compare a GPU backend's logits with the CPU reference.              |
| `rpc-server` | Lend this machine's GPU to magma on another machine (see [Remote workers](#remote-workers)). |

Options of `run`, besides the sampling ones (`--temp`, `--top-k`, `--top-p`, `--min-p`,
`--repeat-penalty`, `--seed`):

| Option             | Meaning                                                           |
|--------------------|-------------------------------------------------------------------|
| `-n`, `--max-tokens` | The most tokens to generate (default from the configuration, else 128). |
| `-c`, `--ctx`      | Context size in tokens (default 4096).                            |
| `--backend`        | `metal` (macOS only, the default there), `vulkan` (the default elsewhere) or `cpu`. |
| `--draft N`        | Speculative decoding, guessing up to N tokens ahead (at most 7; 0 is off). |
| `--parallel N`     | Planned parallel decoding with up to N parts (at most 16; 0 is off). |
| `--stop STRING`    | Stop when this string is generated (repeatable).                  |
| `--no-special`     | Treat special tokens written in the prompt as plain text.         |
| `--rpc HOST[:PORT],...` | Workers that take the first layers (see [Remote workers](#remote-workers)). |
| `--rpc-split N,...` | Layers per worker (default by video memory).                     |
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
| `GET /props`                | As llama.cpp's: `total_slots` and `default_generation_settings.n_ctx` (per slot). |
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
| `parallel`             | Planned parallel decoding on or off. Not used with tools or a response format; a model that reasons does so first, and the answer after its reasoning is planned. |
| `id_slot`              | The slot to serve the request in (llama.cpp's), so that it finds its cache there. `cache_prompt` is accepted and ignored. |
| `enable_thinking`      | Turn reasoning on or off without naming a level.               |
| `chat_template_kwargs` | Further variables for the chat template.                       |

When streaming, tool calls in Qwen 3.5/4's `<function=…><parameter=…>` notation are sent
as they are written, as OpenAI streams them (`delta.tool_calls` pieces whose `arguments`
join up to the call's JSON); calls in other notations are sent whole at the end. A call cut
off by `max_tokens` ends with `finish_reason: "length"` and its unfinished arguments. A
client that disconnects stops its generation within a few seconds, also mid-call.

Reasoning is returned as `reasoning_content`. The prompt of the previous request stays in
the KV cache of its slot, and `usage.prompt_tokens_details.cached_tokens` reports how much
was reused. A prompt that differs from the cached one is read again from where they
part. Qwen 3.5's recurrent layers can only go back to positions where their state was
saved, so there the reading resumes from the last saved position before that point: one
is saved every 256 tokens of a prompt and at its end, and eight are kept per slot, spread
over the cache. Responses carry llama.cpp's `timings`, with `id_slot` when there are several
slots, and for a planned answer `parallel_parts`, `parallel_n`, `parallel_ms` and
`parallel_per_second`: the speed of writing the parts alone, without the outline.

`--slots N` (not with the CPU backend) serves N requests at the same time, each in a slot with a KV cache of
`--ctx` positions of its own. The slots that are generating share every step: the weights
are read once per step, so on a GPU where a step of four tokens costs about twice as much
as one of a single token, four busy slots give about twice the throughput. A request goes
to the slot it names, else to the free slot whose cache shares the longest beginning with
its prompt. A slot that reads a long prompt shares steps with the others too, in parts
that fill the room they leave. `$MAGMA_BATCH_WAIT_MS` (default 3) is how long a step waits
for the other busy slots' tokens.

Other options: `--ctx` (per slot), `--backend`, `--rpc` and `--rpc-split` (see below), `--model-id` (the name the API reports),
`--config` and `--log-prompts` (print every rendered chat prompt to stderr).

## Remote workers

A model that does not fit this machine's video memory can use the GPUs of other machines. On
each of them, start a worker:

```sh
magma rpc-server --host 192.168.1.20      # port 50052 unless --port says otherwise
```

and name them where the model file is:

```sh
magma-server -m model.gguf --rpc 192.168.1.20,192.168.1.21
```

`run`, `bench` and `verify` take the same option. The workers get the first layers, in the
order they are named, and this machine keeps the last ones and the output. Layers are divided
by video memory; `--rpc-split 20,12` sets the number for each worker instead, which is needed
when other programs use much of that memory. All machines need the same build of magma.

**There is no authentication or encryption.** Use this only in a network whose machines you
trust, and do not expose the port to others.

- **Weights** are sent by the machine with the model. A worker keeps them in
  `~/.cache/magma/rpc` (`--cache` names another place), and the next start only compares
  hashes. Nothing is ever removed from there; delete the directory to free the space.
- **Speed.** The machines work in turn on each token, so this makes bigger models possible and
  not a fitting one faster. Each step takes one exchange per worker: token ids one way and
  4 bytes per embedding dimension and token back. Use a wired network. While a prompt is read,
  the machines work at the same time, on consecutive parts of it (with one slot).
  `magma bench --rpc ...` shows how much of a step goes to the workers, this machine and the
  network.
- **Results** are those of a single GPU; nothing is rounded on the way.
- A worker serves one client at a time and keeps the layers loaded between connections. If
  one is lost, the request under way fails, and the next one connects again and reads its
  prompt from the start.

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
applies to requests without a grammar or tools; everything else, and answers that the
model outlines in a single line, are generated as usual. A model that reasons first does
so as usual, and the answer after its reasoning is planned.

A step costs about the same for any number of tokens up to the next multiple of four on the
Vulkan backend, and of eight on the Metal one, so as many parts are written at a time as fill
whole groups of that size, the first ones first; the others wait. In mixture-of-experts models
every token costs about the same, and all parts are written at once. The answer is passed on in order as it is written: a
part follows as soon as the part before it has ended and the place where they meet has been
checked (see `repair`). The outline is written with guesses at its next tokens, checked
along with each one, which changes only its speed. `MAGMA_PLAN_TRACE=1` prints the time of
every phase, the steps by width, and why an answer was written without a plan.

It works with every supported architecture, sparse attention and n-gram embeddings included, and
with remote workers. If a backend cannot write parts side by side, the server says so when it
starts and writes all answers as usual. A reply that was planned has `parallel_parts` in its
`timings`.

## Layout

| Path                   | Contents                                                      |
|------------------------|---------------------------------------------------------------|
| `crates/magma`         | The library: GGUF reader, tokenizer, model, backends, sampler, grammar, templates, tools. |
| `crates/magma/shaders` | The compute kernels: GLSL, and in `metal/` the same ones for Metal. |
| `crates/magma-cli`     | The `magma` binary.                                           |
| `crates/magma-server`  | The `magma-server` binary.                                    |

## Testing

```sh
cargo test
MAGMA_TEST_MODEL=model.gguf cargo test --test stages   # a divided model against a whole one
magma verify -m model.gguf     # the GPU against the CPU reference
```

With mixture-of-experts models `verify` may call comparisons undecided: when two experts score
the same but for rounding errors, the GPU and the CPU can choose different ones, and their
logits differ from there on.

`MAGMA_VALIDATION=1` turns on the Vulkan validation layers. For Metal, Apple's own variables
do it: `MTL_DEBUG_LAYER=1` for the API and `MTL_SHADER_VALIDATION=1` for the kernels.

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
