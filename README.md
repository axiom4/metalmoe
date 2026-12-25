# MetalMoE

A from-scratch inference engine for **Qwen4-35B-A3B** (GGUF architecture `qwen4exp`) in C and Metal, for Apple Silicon.
It has two forward passes. A plain C one, token by token, is the reference. A Metal one does blocked prefill, decode
and speculative decoding (greedy or sampled) with the model's multi-token-prediction (MTP) layer and n-gram drafts
from the context. Weights in q2_K, q3_K, q4_K, q5_K, q6_K, q8_0, iq4_nl, bf16 or f32; K/V cache in half or q8_0. llama.cpp is not
used by the engine: the tests use it only as an oracle.

Measured on an M5 Max (32-core GPU, 36 GB), Q4_K_M weights:

| path | speed |
|---|---|
| decode, Metal | ~64 tok/s (GPU ~13 ms per token) |
| decode, Metal + MTP speculative | ~90 tok/s (1.9 tokens per step greedy, 1.8-1.9 sampled at temperature 0.7-1) |
| decode, + n-gram drafts, text copied from the context | 107 vs 93 tok/s with 3 drafts at most (5.3 vs 2.9 tokens per step, greedy, a 1.4k-token file rewritten) |
| decode, CPU reference | ~0.3-0.4 s per token |

## Build and run

Needs macOS with Metal 4 (the kernels use `MTLLanguageVersion4_0` tensor ops) and the Xcode command line tools.
The tests that compare against llama.cpp also need `brew install llama.cpp`.

```sh
make                      # everything into build/
make build/gpu_bench      # one target only (no llama.cpp needed)
make check                # the tests that need no model, a few seconds (one of them compares with the ggml of llama.cpp)
```

Models go in `models/` (ignored by git):

```
models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf   # pass the first shard: the others are opened by name
models/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf
models/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf
models/mtp-Qwen4-35B-A3B-Q8_0.gguf                 # optional: the MTP (nextn) layer
models/mmproj-Qwen4-35B-A3B-BF16.gguf              # optional: the image encoder, for the server and the agent
```

```sh
./build/gpu_bench models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf 64
./build/spec_test models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf models/mtp-Qwen4-35B-A3B-Q8_0.gguf 256
```

## API

All in [include/metalmoe.h](include/metalmoe.h).

```c
metalmoe *m = metalmoe_load("models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", 4096);   // n_ctx: max positions
metalmoe_load_mtp(m, "models/mtp-Qwen4-35B-A3B-Q8_0.gguf");   // optional, before metalmoe_gpu_init
metalmoe_gpu_init(m);

int32_t toks[512];
int n = tok_encode(metalmoe_tok(m), prompt, strlen(prompt), toks, 512, 1);
float *logits = metalmoe_eval_gpu(m, toks, n);          // prefill
int32_t t = argmax(logits, metalmoe_n_vocab(m));

// plain greedy decode
for (;;) t = argmax(metalmoe_step_gpu(m, t), metalmoe_n_vocab(m));

// or speculative: 1-METALMOE_SPEC_MAX (8) tokens per call, identical to greedy
int32_t out[METALMOE_SPEC_MAX];
for (;;) { int k = metalmoe_spec_next(m, t, out); /* emit out[0..k) */ t = out[k - 1]; }

// sampling: temperature 0.6, min-p 0.05, top-k 20, top-p 0.95, seed 1. Plain decode samples with metalmoe_sample at
// position metalmoe_n_past(m); metalmoe_spec_next then returns the same tokens (top-p sums exp on CPU and GPU: a token whose
// cumulative probability falls within rounding of top_p could differ)
metalmoe_set_sampling(m, 0.6f, 0.05f, 20, 0.95f, 1);
t = metalmoe_sample(metalmoe_step_gpu(m, t), metalmoe_n_vocab(m), 0.6f, 0.05f, 20, 0.95f, 1, metalmoe_n_past(m));

// snapshots: back to an earlier position (kv 0: same history only; kv 1: also after a reset or another history)
metalmoe_snap *s = metalmoe_gpu_snap(m, 1);
metalmoe_gpu_restore(m, s);
metalmoe_snap_write(s, f);   // and metalmoe_snap_read(m, f): to a file and back
metalmoe_snap_free(s);
```

`metalmoe_step` is the CPU reference with the same contract as `metalmoe_step_gpu`. CPU and GPU keep separate state.

Diagnostics: `metalmoe_router_margin` / `metalmoe_gpu_router_margin` give, per position, the smallest router margin and a
signature of the experts chosen (see Known limits). `metalmoe_gpu_fail_next` makes the next command buffer count as
failed, to test recovery.

## Claude Code

`build/metalmoe_server` serves the Anthropic Messages API (`POST /v1/messages`, streaming or not, and
`/v1/messages/count_tokens`) on 127.0.0.1, so Claude Code can run on the local model:

```sh
export METALMOE_KEY=$(openssl rand -hex 16)   # the API key: the server reads it, Claude Code sends it
METALMOE_EXPERT_CACHE_GB=auto ./build/metalmoe_server models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    models/mtp-Qwen4-35B-A3B-Q8_0.gguf -v models/mmproj-Qwen4-35B-A3B-BF16.gguf -c 131072 -s ~/.cache/metalmoe

ANTHROPIC_BASE_URL=http://127.0.0.1:8090 ANTHROPIC_AUTH_TOKEN="$METALMOE_KEY" ANTHROPIC_MODEL=qwen4 \
ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4 CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072 CLAUDE_CODE_MAX_OUTPUT_TOKENS=16000 \
API_TIMEOUT_MS=1800000 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 claude
```

[tools/cc.sh](tools/cc.sh) `qwen|inkling[-ablated]|glimmer|mistral [claude args]` does both (`-ablated`: with the uncensored edit, `METALMOE_ABLATE`): it starts the server in the background (port 8090
for both, log in `~/.cache/metalmoe-<mode>.log`) unless it already listens, refuses while another server runs (other model
or mode, or one it did not start), and starts Claude Code with the settings below in the current directory (link it into the `PATH`, e.g.
`ln -s "$PWD/tools/cc.sh" ~/.local/bin/cc.sh`, to run it from a project). The server gets the model's image encoder when
`models/` has its file (`mmproj-*.gguf`; where to find them: [Inkling 2](#inkling-2), [Muse Glimmer](#muse-glimmer-15),
[Mistral 5](#mistral-5); Qwen4's is in the model's repository), and so the drafter of Inkling 2 and Mistral 5
(speculative decoding, same sections). The key is `$METALMOE_KEY`, else one kept in
`~/.config/metalmoe/key`. `tools/cc.sh stop` stops the server.

Recommended settings, on a 36 GB machine:

- `METALMOE_EXPERT_CACHE_GB=auto` (what `tools/cc.sh` sets when the variable is not there): the experts live in a pool
  sized at load to the free memory, 12 GB at most (see [Expert cache](#expert-cache)), instead of the whole mapped file.
  A pool of 8 GB took the swap in use from 15.1 GB to 2.5 GB; with a full swap a turn takes minutes and Claude Code
  reports `API Error: The operation timed out`. With memory to spare `auto` decodes faster than 8 GB (36, 45 and 34
  tok/s on three prompts against 31, 36 and 29) and takes 18 GB in all against 14: give a number when the other apps
  need the room.
- `-c 131072` with `CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072`: Claude Code compacts at about the window minus its
  output reserve minus 13k, and its system prompt and tools take about 21k. At 65536 it compacts near 33k, so
  after a few files. The K/V for 131072 positions is about 3.5 GB.
- `CLAUDE_CODE_MAX_OUTPUT_TOKENS=16000`: a smaller output reserve, so compaction starts later. A large `Write`
  still fits; a tool call cut short by `max_tokens` or the context is dropped, not sent without its parameters.
- `API_TIMEOUT_MS=1800000`: a first prompt or a long prefill can take minutes when the machine pages.

| option | default | |
|---|---|---|
| `-p port` | 8090 | |
| `-c n_ctx\|auto` | 65536 | context; `auto` picks 131K-256K from the free memory at start (`METALMOE_CTX=auto` for `tools/cc.sh`); give Claude Code the same value in `CLAUDE_CODE_MAX_CONTEXT_TOKENS` so it compacts in time (K/V and indexer: about 27 KB per position) |
| `-t temp` | 0.6 | sampling temperature when the request gives none (0: greedy); with top-k 20 and top-p 0.95 (Qwen's settings for thinking, the request's `top_k` / `top_p` replace them) and min-p 0.05. Mistral 5: 1, with min-p 0.005 and no top-k or top-p cut, as its model card recommends |
| `-e effort` | high | `off`, `low`, `high` or `xhigh`: the model reasons first, streamed as thinking blocks, when the request asks for thinking, or says nothing and offers tools with a model name other than a haiku (Claude Code's agent turns, not its titles and summaries); `off` never |
| `-w url` | none | SearXNG instance for the web search server tool (Claude Code's WebSearch); without it the tool is not offered |
| `-s dir` | none | keeps the system-prompt prefixes on disk (0.12-0.54 GB each, the 6 most recently used), so a new session after a restart starts after them, and one in another project after the part that both have |
| `-k key` | `$METALMOE_KEY` | requests must carry it in `x-api-key` or `Authorization: Bearer` (else 401), on the workers' ports too. Without a key or with one, requests from web pages (an `Origin` header, or a `Host` other than `127.0.0.1` / `localhost` / `[::1]`) get 403. Prefer the environment variable: `ps` shows a key given with `-k` to every user of the machine |
| `-v mmproj` | none | the model's image encoder, a GGUF file: `image` blocks with a base64 source, in user messages and tool results (Claude Code's Read of a picture), go to the model; without it they become a placeholder |
| `-n workers` | 1 | up to 8 engine processes on ports `port + 1 ..`, so subagents and side requests run beside the main conversation; each conversation (system prompt and first message) goes back to the worker holding its prompt cache. Weights are shared (one mmap); each worker adds its own K/V, scratch and cache (lower `-c`). A worker that has exited is started again by the next request sent to it |

- **Prompt**: the GGUF's chat template, written in C (`metalmoe_server --selftest` checks it byte for byte against
  a Jinja rendering, and the tool-call parser). Tools become the template's function list; `tool_use` blocks its
  `<tool_call><function=…><parameter=…>` XML, `tool_result` blocks tool turns. Message text is tokenized without
  control tokens, so a file that contains `<|im_end|>` stays text. Images (with `-v`) become
  `<|vision_start|>`, one `<|image_pad|>` per 32x32-pixel cell, `<|vision_end|>`, as the template writes them; without it
  a placeholder.
- **PDF documents**: a `document` block with a base64 PDF (Claude Code's Read of one) becomes the text of its pages,
  taken with PDFKit. With `-v` each page of a document of up to 5 pages is also shown as a picture (1400 pixels on the
  long side), and in a longer one only the pages without text, such as scans. A file that needs a password becomes a
  placeholder.
- **Images** (Qwen4; the other models': [Inkling 2](#inkling-2), [Muse Glimmer](#muse-glimmer-15), [Mistral
  5](#mistral-5)): decoded with ImageIO (any format it reads, over white when transparent, a photo turned upright as its
  EXIF orientation says), resized as Qwen-VL does (sides multiples of 32, aspect kept, 8 to 1024 cells:
  `METALMOE_IMG_MIN_TOKENS`, `METALMOE_IMG_MAX_TOKENS`) and encoded on the GPU ([src/vit.m](src/vit.m): 0.1-0.2 s for 256
  cells, about 1 s for a full screen of 975) only when the prompt cache does not already hold them. Their rows replace the
  token embeddings of the cells, which take M-RoPE positions (t, t + row, t + column); the text after the image continues
  at t + max(columns, rows). The prompt cache keys each cell by the image's content, so a different picture at the same
  place is evaluated again.
- **Compaction**: a request carrying Claude Code's summary instructions gets no thinking (its `<analysis>` block is
  the reasoning) and a note at the end of the prompt asking for a short summary without code, so it ends well inside
  `max_tokens` (a summary cut there is discarded by Claude Code). The cached conversation still matches.
- **Repetition**: a reply whose text ends in the same 64+ byte block 4 times in a row is ended (`end_turn`), with
  `repetition loop: stopped` in the log.
- **Output**: text streams as it is generated; tool calls are parsed at the end of the reply into `tool_use`
  blocks (up to 64), each parameter typed by the tool's schema; a call that does not parse is sent as text. A value may
  hold the tags of the format itself (a file about tool calls).
  `stop_sequences` end the text before them (`stop_reason: stop_sequence`).
- **Prompt cache**: a request that extends the last conversation evaluates only the new tokens. The prompt is compared
  with the history as text, not as tokens: the model writes `=Bash` as `=B`, `ash` where the template's text gives `=`,
  `B`, `ash`, and the reply would be evaluated again at every tool call. Control tokens are equal only to themselves. A
  tool call that comes back with its members in another order, or with a `false` more (Claude Code does both to an Edit),
  is put in the prompt as the model wrote it; one with other values is taken from the client. Checkpoints without
  K/V (60 MB each, up to 6) at message boundaries 2048+ tokens apart and at the end of each prompt rewind a retry or a
  history changed later on (an edited or trimmed tool result). Three snapshots with K/V rows (about 0.54 GB each at 16k
  tokens) keep the system prompt with the tools (a new session starts after its 16k tokens) and conversations left for
  another one (side requests), the last state of each; with `-s` the system-prompt ones also go to disk and load in about
  a second instead of a 20-45 s prefill.
- **Other projects**: with `-s` the state just before the first line of the system prompt that names a folder of the user
  is saved too. Claude Code's prompt is the same in every project up to there: 8,768 of 9,593 tokens on Qwen4, 10,075 of
  10,936 on Inkling 2 (Claude Code 2.1.354). With `metalmoe_agent`, whose prompt is shorter, a first question in a second
  project starts after 1,882 of 2,301 tokens on Qwen4 and 2,320 of 2,746 on Inkling 2. Muse Glimmer's and Mistral 5's
  templates put the tools after that text, so only some 800 tokens are common and nothing is shared.
- **Start**: once it listens, the server evaluates one token, so that the weights are in memory when the first request
  comes. Not with workers (`-n`).
- **Web search**: Claude Code's WebSearch sends a side request with the `web_search_20250305` server tool. The model
  sees it as a `web_search(query)` function; each call runs on SearXNG (`/search?format=json`, top 8 results after
  `allowed_domains` / `blocked_domains`), the results go back to the model as a tool turn and to the client as
  `server_tool_use` and `web_search_tool_result` blocks, and the reply goes on, up to `max_uses` searches. A local
  SearXNG with the JSON format on ([tools/searxng/settings.yml](tools/searxng/settings.yml)):

  ```sh
  docker run -d --name searxng -p 127.0.0.1:8888:8080 -e SEARXNG_SECRET=$(openssl rand -hex 32) \
    -v "$PWD/tools/searxng/settings.yml:/etc/searxng/settings.yml:ro" searxng/searxng
  ./build/metalmoe_server … -w http://127.0.0.1:8888
  ```
- **Clients that leave**: when the client closes the connection (Esc in Claude Code) its request stops at the next prefill
  block or within 32 tokens, also in the middle of a tool call, and one still waiting for its turn is skipped. A client that
  does not read its reply for 60 s is dropped.
- One request at a time per worker (`-n`); the others wait. Other server tools (web fetch, code execution) are not offered.

Measured with Claude Code 2.1 (16-20k-token system prompt and tools): first prompt 22-45 s (or the rest after the
16k prefix loaded from disk), each later turn 0.2-0.3 s of prefill when the machine is not paging, decode 65-80 tok/s.
The log line of each request splits its prefill into cache work (restores, disk), snapshots and evaluation.

### Inkling 2 on Claude Code

The same server runs [Inkling 2 Mini](#inkling-2) when given its GGUF (it reads the architecture from the file):

```sh
./build/metalmoe_server models/Inkling-2-Mini-UD-Q4_K_M.gguf -c 131072 -s ~/.cache/metalmoe-inkling

ANTHROPIC_BASE_URL=http://127.0.0.1:8090 ANTHROPIC_AUTH_TOKEN="$METALMOE_KEY" ANTHROPIC_MODEL=inkling \
ANTHROPIC_DEFAULT_HAIKU_MODEL=inkling CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072 CLAUDE_CODE_MAX_OUTPUT_TOKENS=16000 \
API_TIMEOUT_MS=1800000 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 claude
```

What differs from Qwen4:

- Speculative decoding takes the DSpark drafter (`mtp.safetensors`, see [Inkling 2](#inkling-2)) where Qwen4 takes its
  MTP GGUF, and `-v` its own encoder (`mmproj-Inkling-2-Mini-BF16.gguf`). `METALMOE_EXPERT_CACHE_GB` does not apply: the
  16.6 GB file is mapped whole, so keep other models' servers stopped on a 36 GB machine.
- Memory: the K/V cache is int8 (a half scale per 32 values), about 17 KB per position on the 8 full-attention layer
  visits (2.3 GB at 131072), plus 0.13 GB of sliding-window rings. A checkpoint is about 0.09 GB, a stashed system
  prompt about 0.4 GB at 16k tokens (also the size of each `-s` file; files from the earlier half cache are refused).
- `ANTHROPIC_MODEL` is only echoed back; any name works. A name with `haiku` still turns thinking off for side
  requests, as with Qwen4.
- Thinking effort: `-e` and the request map to the template's effort line (off 0, low 0.2, high 0.9, xhigh 0.99).
  The model may still write a short thinking part at 0; it is streamed as a thinking block.
- Sampling: the Qwen defaults apply (`-t 0.6`, top-k 20, top-p 0.95, min-p 0.05), not tuned for Inkling; `-t` and
  the request's `top_k` / `top_p` change them.
- Speed: decode about 27 tok/s and prefill about 1200 tok/s at 2k tokens. Prefill slows with the context: the full-
  attention layers walk every earlier key, three times on the loop core.
- Checked with requests in Claude Code's format (a `Bash` tool call, then the tool result: the second turn hits the
  cache up to its last token), not yet over a long session; Web search runs as for Qwen4 (`-w`), untested here.

## Terminal agent

`build/metalmoe_agent` is a coding agent in the terminal, written in C ([tools/agent/](tools/agent/)), with the model in
the same process: it links metalmoe_server's request path (template, tool-call parsing, prompt cache, disk snapshots)
built with `METALMOE_EMBED`, without the listening socket, and runs each request on a thread that writes its events to
a socketpair. No server, no port: the model loads when the agent starts (the screen is up meanwhile) and goes away
with it. Its system prompt and tools take about 2.2k tokens instead of Claude Code's 16-20k: the first prompt of a
session prefills in about 5 s.

```sh
cd ~/my-project && ~/Developer/Inference/build/metalmoe_agent             # Qwen4, interactive, full screen
metalmoe_agent -m inkling                     # or qwen-ablated, inkling-ablated, glimmer, mistral, a .gguf path
metalmoe_agent -p "what does main.c do?"      # one answer on stdout
metalmoe_agent -c                             # continue the last session here;  -r [id]: resume one
```

- **Model**: `-m`, else `$METALMOE_AGENT_MODEL`, else qwen (with the MTP file, the image encoder's and
  `METALMOE_EXPERT_CACHE_GB=auto`); the context is `CLAUDE_CODE_MAX_CONTEXT_TOKENS` (131072), the output limit
  `CLAUDE_CODE_MAX_OUTPUT_TOKENS` (32000; compaction starts at window − limit − 13k, about 86k, or at half of a small
  window), snapshots in `~/.cache/metalmoe` (`-inkling`, `-glimmer`, `-mistral` for those models), web search with
  `METALMOE_SEARXNG=url`. It refuses to start while a `metalmoe_server` runs (two models do not fit in 36 GB). The
  engine's log lines go to `~/.metalmoe/logs/engine.log`. `--url http://127.0.0.1:8090` uses a running server instead.
- **Screen**: the alternate screen with a scrollable transcript (PgUp/PgDn, mouse wheel), streamed markdown (headings,
  nested and task lists, quotes, links, tables drawn with borders, fenced code highlighted for C-like languages, Python,
  shell, JSON and diffs), Edit and Write shown as diffs with line numbers on green and red, long tool results folded
  (Ctrl+O expands), the reasoning in a sidebar on the right (100+ columns; the wheel over it scrolls, Ctrl+T hides it;
  narrower, its last 4 lines in the log), a spinner with the streamed tokens, the todo list, a multi-line input
  (Alt+Enter, Ctrl+J or `\` at the end for a new line, bracketed paste, Ctrl+V for a picture) and a status line: mode,
  model, git branch, context use, tok/s and the last turn's time.
- **Keys**: Esc interrupts the reply or the tool. A message typed meanwhile is queued and shown above the input (Up on
  an empty input takes the last one back); the queue goes as one message when the turn ends. Up/Down and Ctrl+R search
  the prompt history (`~/.metalmoe/history.jsonl`, per directory). Ctrl+F finds text in the transcript (Enter/Up
  older, Down newer). Dragging with the mouse selects and copies with `pbcopy`. Tab or Enter picks a completion: `/`
  commands, `@path` files (rg's list: `.gitignore` applies); an `@file` in a prompt sends the file as Read would, so it
  can be edited at once. Esc Esc on an empty input rewinds: the conversation goes back to before a chosen prompt,
  which returns to the input (files stay as they are).
- **Autonomous loop**: `/loop <goal>` works on the goal without the user: after each turn that does not end with
  `GOAL COMPLETE` (or `GOAL BLOCKED: reason`) the agent is sent back to work, with any message typed meanwhile. It
  stops on Esc, an error, 50 turns, or two turns in a row without a tool call.
- **Output limit**: a reply cut at `max_tokens` drops its unfinished tool call and the model is told to go on, up to
  three times in a turn.
- **Tools**: Read, Write, Edit (a Read first, and refused when the file changed since), Bash (the directory persists;
  `run_in_background` with BashOutput and KillShell), Glob and Grep (ripgrep), WebFetch (the page as text, then a
  short question to the model), the server's web search, TodoWrite, Task (subagents, `general-purpose` or
  custom), AskUserQuestion, ExitPlanMode, and MCP tools. A Read gives up to 100 KB and then the line to go on from; files
  over 50 MB and those that are not regular are refused. Edit refuses files with zero bytes. Write and Edit replace the file
  in one step, so a full disk leaves the old one.
- **Pictures** (every model, with its `mmproj` file in `models/`): Read shows an image file to the model (PNG, JPEG,
  GIF, WebP, HEIC, whatever ImageIO decodes; the first frame of an animation), as WebFetch does with an image's URL and
  MCP tools with the images they return. In a prompt, also after `/loop` or a custom command, `@picture.png` attaches
  it, and so does a picture dropped on the terminal, which writes its absolute path (names with blanks escaped or
  quoted). Ctrl+V attaches the picture in the clipboard, e.g. a screenshot taken with Ctrl+Shift+Cmd+4 (saved in
  `~/.metalmoe/paste/`, where files older than a week are removed at the next paste), or the files copied in Finder. A
  picture or a PDF named by the user can be anywhere, and the model may read it again; otherwise its Read stays inside
  the working directory. Sessions keep the pictures, so a resumed one still sees them. Without the encoder's file, Read
  and the prompt say that the model cannot see the picture; with `--url` it is the server that needs `-v`.
- **PDF files**: Read gives the text of the pages (`pages`: "3" or "1-5"; the first 10 when not given, at most 10 at a
  time). When at most 5 pages are read, or a page has no text, as in a scan, the model also gets a picture of them.
  `@file.pdf` or a PDF dropped on the terminal attaches it. Without an encoder the text still arrives. A file that needs
  a password is refused.
- **Autonomous**: tool calls run without asking (mode bypassPermissions, "auto"); `permissions.deny` rules stop them,
  e.g. `"deny": ["Bash(npm publish:*)", "WebFetch"]`. Shift+Tab cycles auto, plan (read-only until the plan is
  approved), ask before each change, accept edits; `defaultMode` in the settings changes the start. Rules:
  `Bash(npm test:*)`, `Edit(src/**)`, `WebFetch(domain:x.com)`, `mcp__server`. A question on the screen takes no key until
  half a second has passed without one, so that words typed meanwhile do not answer it.
- **What the Bash rules see**: `deny` rules and the refusals below look at every command in the line: after `;`, `&&` and
  `|`, in `$(…)`, brackets and here-documents, in the script of `sh -c` and `eval`, behind `VAR=x`, `env`, `nohup`,
  `xargs`, `find -exec` and the like. They do not see what a variable or `{a,b}` expands to, script files, or what other
  programs run (ssh, docker, npx, make): the sandbox is the barrier for those. An `allow` rule for the first words of a
  command does not cover one with a substitution or a redirection to a file: only the exact command, `Bash` or `Bash(*)`
  does. WebFetch checks the rules again when a page redirects to another host.
- **Confinement**, in every mode: Read, Write, Edit, Glob and Grep refuse paths outside the working directory
  (symlinks resolved). Bash runs under `sandbox-exec`: it writes only in the working directory and `$TMPDIR` (not
  `/tmp`, not `~`: tools that keep a cache in `~` need it moved, e.g. `"env": {"npm_config_cache": ".npm-cache"}`),
  cannot read keys and credentials (`~/.ssh`, `~/.aws`, `~/.gnupg`, keychains, `~/.config/gh`…), and the directory a
  command `cd`s to outside is reset. The sandbox failing to start stops the command. A `.metalmoe` folder can be written
  only by the user (Write and Edit: only its `.md` files), because the hooks and MCP servers set there run outside the
  sandbox at the next start: a git checkout that changes one must be run by hand. Nor can the project's `.git/hooks`,
  which run when you use git: what installs one (`pre-commit install`, lefthook) must be run by hand too. Not
  protected: `.git/config` (git itself writes it, and it can name programs to run), the hooks of other repositories
  inside the project, and the scripts in the project that your own hooks (git's too: husky keeps them in `.husky/`) and
  MCP servers run.
- **Harmful commands** are refused before any rule: sudo, su, doas; rm of `/`, `~`, `.`, `..` or `*`; piping into a
  shell (`curl … | sh`, `bash <(…)`); git push --force/--delete, reset --hard, clean -f; kill -1, killall, pkill;
  launchctl, crontab, osascript, security, defaults, diskutil, mkfs, dd to a device, shutdown and the like; a fork
  bomb. The model gets the reason and looks for another way.
- **One model at a time**: a second agent with the engine (or one beside a `metalmoe_server`) refuses to start; one with
  `--url` does not count.
- **Settings**: its own, not Claude Code's: `~/.metalmoe/settings.json` (user), `.metalmoe/settings.json` and
  `.metalmoe/settings.local.json` (project): `permissions`, `hooks`, `env`, `mcpServers`. Nothing under `.claude/`,
  nor `.mcp.json`, is read. Project settings can run hooks and MCP servers: open only projects you trust.
- **Hooks**: PreToolUse, PostToolUse, UserPromptSubmit, Stop, SubagentStop, PreCompact, SessionStart, SessionEnd;
  commands get the event as JSON on stdin; exit 2 blocks (stderr goes to the model), and JSON output with
  `decision`, `continue`, `hookSpecificOutput.permissionDecision` or `additionalContext` is honored. A hook's `allow`
  answers the question in the user's place; a `deny` rule stands. With `-p` hooks and MCP servers run too.
- **MCP**: stdio and streamable HTTP servers (no OAuth), from `mcpServers` in the settings; `/mcp` lists them.
- **Memory and commands**: `AGENTS.md`, `CLAUDE.md` and `.metalmoe/AGENTS.md` from the root down to the working
  directory, and `~/.metalmoe/AGENTS.md`; custom slash commands from `.metalmoe/commands/*.md` and
  `~/.metalmoe/commands/*.md` (`$ARGUMENTS`), subagents from `.metalmoe/agents/*.md` and `~/.metalmoe/agents/*.md`.
  Built in: `/help /clear /compact /resume /model /mode /permissions /mcp /hooks /agents /memory /context /todos
  /init /loop /status /exit`.
- **Sessions**: saved after each round of tool calls, so closing the window loses at most the last one, in
  `~/.metalmoe/sessions/<directory>/<id>.json` (`~/.metalmoe` is readable only by its user). Near the window's end
  (window − output limit − 13k) the conversation is summarized with the request the server recognizes as a compaction;
  when it is already too long for that, the largest tool results are shortened first.
- **Other programs**: with `--json` another program is the screen: events on stdout, operations on stdin, one JSON object
  per line. The protocol is described at the top of [jsonui.c](tools/agent/jsonui.c).
- Not done: notebooks, restoring files on rewind, OAuth for MCP servers.

## Mac app

`make app` builds `build/MetalMoE.app` (SwiftUI, macOS 26 or later, no dependencies; [app/](app/)): one window, and a menu bar
item, for what the command line does. It runs the programs of `build/` in this repository, so it can be moved to
Applications; the repository's folder can be changed in Tools.

- **Sessions**: a message sent while the model works reaches it after the tool it is running; **Files** shows the project's folder and opens its files.
- **Engine**: choose a model, start and stop it, with every option of the server (context, thinking, temperature, drafter,
  image encoder, prompt cache, expert cache, workers, edit, environment variables), kept for each model. The page shows
  the equivalent command line and warns when memory is short. It refuses to start beside another program with a model in
  memory. A server started by `tools/cc.sh` appears as it is and can be used; `tools/cc.sh` uses the app's in the same way
  (port 8090). Quitting the app stops its engine, unless told to keep it.
- **Models**: the files of the four families and of the picture model, with downloads from Hugging Face that can be paused and go on after a restart,
  checked against the published SHA-256; other GGUF files by address, or linked from a file or folder on this Mac, such as what `hf download --local-dir` fetched; what `hf download` puts in its own folder (`~/.cache/huggingface/hub`, or `HF_HOME`) is linked by itself; removal to the Trash.
- **Sessions**: the coding agent of the section above in a window, several side by side (they share the engine, one reply
  at a time): replies, tool calls, diffs, questions, to-do list, queue, rewind, permission modes, attachments, `/` and `@`
  completion, prompts saved to be used again. **Changes** shows what differs from the project's last commit (read only).
  A notification and a number on the Dock's icon say that a reply has ended or a question waits while another app is in
  front. Earlier sessions, the terminal's too, can be searched, renamed (in the app only) and resumed.
- **Find Anything** (⌘K): pages, sessions, pictures, documents, models, start and stop.
- **Pictures**: created from a description by FLUX.2 [klein] (see Pictures below): style, shape, size, up to four at a
  time, a seed to make the same one again, other pictures to take from, the version of the model when there are several. In the editor a picture is changed by
  description, whole or only where a brush has painted; the result is a new picture. When memory cannot hold both
  models the app asks to stop the engine first, and the picture model leaves after 3 minutes without work or when the
  engine starts.
- **Photo editor**: light and color, styles, automatic enhancement, crop, straighten, turn, flip,
  resize, background removed or blurred, undo, comparison with the original. The original is never changed: the result is
  saved as a copy or exported (PNG, JPEG, HEIC, TIFF), without the place where the photo was taken; a picture made by the
  model keeps the mark that says so. A picture can be given to the language model to talk about.
- **Documents**: a Markdown editor with the page beside it, saved as you write. A document, a reply or a whole session is
  exported as PDF, Word, RTF, HTML, Markdown or text. Pictures and documents are kept in `~/Documents/MetalMoE`; the folder
  can be changed in Tools.
- **Agent settings**: permission rules, MCP servers, hooks, variables, `AGENTS.md`, commands and subagents, for every project
  or for one. Keys that the app does not know are kept, but the file is rewritten with its keys in alphabetical order.
- **Claude Code** in Terminal on the running engine, **prompt cache** files, **web search** (SearXNG address, test, Docker
  container), **activity** (requests with speed and reuse, the log), **tools** (build, checks, `gguf_dump`, `gpu_bench`, `ppl`,
  `expert_stats`).

The sessions run `metalmoe_agent --json --url …`.

`make check-app` runs the app's tests, with no window and no model. `build/MetalMoE.app/Contents/MacOS/MetalMoE --render DIR`
draws the pages to pictures; `--e2e qwen DIR` loads the model, has a
session write a file in DIR and, with the picture model there, draws in the engine's place; `--paint` draws two pictures
and changes one under a mask.

Not done: signing for other Macs (the app is signed ad hoc, for the Mac that builds it) and updates.

## Pictures: FLUX.2 [klein]

`build/metalmoe_image` creates and changes pictures with FLUX.2 [klein] 4B (Black Forest Labs, Apache-2.0), on the GPU
through MPSGraph. Three files in `models/`, 8.7 GB (the Mac app downloads them):

```sh
cd models; H=https://huggingface.co
curl -LO $H/unsloth/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q8_0.gguf   # the transformer
curl -LO $H/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q8_0.gguf                 # reads the description
curl -L $H/black-forest-labs/FLUX.2-klein-4B/resolve/main/vae/diffusion_pytorch_model.safetensors -o flux2-vae.safetensors
```

```sh
./build/metalmoe_image -p "A lighthouse at sunset, photograph" --size 1024x1024 --seed 7 -o light.png
./build/metalmoe_image -p "Make it night, with a starry sky" -i light.png -o night.png
./build/metalmoe_image -p "The penguin of picture 1 on the rocks of picture 2" -i penguin.heic -i light.png -o both.png
./build/metalmoe_image -p "A rainbow in the sky" -i light.png --mask sky.png -o rainbow.png   # only where the mask is white
```

Measured on the M5 Max: 1024x1024 in 6 s (8 s the first time, with the weights read from disk), 512x512 in 2 s, 1536x1024
in 12 s, a change of a 1024x1024 picture in 15-18 s. The process takes 10 GB and maps the files besides, so it does not
fit next to a language model in 36 GB.

- Four steps, no guidance, as the model was distilled. The first 512 tokens of the description count. Up to 4 pictures
  and 2 megapixels; a changed picture is drawn at 1 megapixel at most.
- With a mask, what it keeps are the picture's own pixels at its full size. What is drawn does not know where the mask
  ends: an object that does not fit is cut at its edge. Paint more room than the object needs.
- The PNG holds the description and the seed, and is marked as made by a model (IPTC digital source type). The same
  request and seed give the same file here; the noise is not PyTorch's, so another program's seeds give other pictures.
- Against the published PyTorch code with the same weights (512 tokens of text, 192 of picture): text encoder relative
  error 1.5e-4 on the words, transformer 1.3e-3 (weights in half precision here), autoencoder 2e-6 both ways.
- `--model file.gguf` takes another version of the transformer. All are computed in half precision, so they differ in disk
  space and quality, not in memory or speed.
- `--json` keeps the weights loaded and takes requests on stdin (the protocol is at the top of the source).

## Pictures: FLUX 3 Image Klein

`metalmoe_image` also runs FLUX 3 Image Klein (5.6B, 16 steps, [FLUX Kommunity License](https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md):
personal use is free, commercial use of the pictures has conditions, and they must be filtered or looked over before
they are passed on). The weights are gated: accept the licence on Hugging Face, then

```sh
hf download black-forest-labs/flux-3-image-klein --local-dir models/flux3 \
  --exclude "transformer/*" --exclude "vae/*" --exclude "variants/*" --exclude "assets/*"
./build/metalmoe_image --model models/flux3/model.safetensors -p "A red fox in fresh snow, photograph" -o fox.png
```

It needs the Qwen3 file (for the tokenizer) and the autoencoder of FLUX.2 above. On the M5 Max: 768x768 in 22 s,
1024x1024 in 36 s and a change of a picture in 40 s, loading included; 19 GB at the peak. The prompt upsampler that Black
Forest Labs advises is not run, so a short description gives a weaker picture than a detailed one. To change a picture, say what to do ("Add a red balloon at the top right"): a description of the new thing alone may be ignored. The blocks and the
text encoder follow [the reference code](https://github.com/black-forest-labs/flux-3-image-klein); the numbers have not
been compared with it.

## Source map

```mermaid
flowchart LR
    subgraph host["Host (C / Objective-C)"]
        gguf["gguf.c<br/>mmap + parse"]
        tok["tokenizer.c<br/>byte-level BPE"]
        quant["quant.c<br/>dequant, CPU dot"]
        cpu["metalmoe.c<br/>load + CPU forward"]
        setup["metal_setup.m<br/>pipelines, buffers"]
        enc["metalmoe_metal.m<br/>encode blocks, spec step"]
    end
    subgraph gpu["GPU kernels (src/kernels/*.metal)"]
        mm["matmul<br/>matvec, simd, tensor"]
        hc["norm_hc<br/>hyper-connections, ablation"]
        dn["deltanet<br/>conv, delta rule"]
        att["attention<br/>split-K, flash"]
        idx["indexer<br/>QSA pools"]
        moe["moe<br/>router, lists"]
        ple["ple"]
        mtp["mtp<br/>embed, argmax / sample"]
    end
    gguf --> cpu
    tok --> cpu
    quant --> cpu
    cpu --> setup --> enc
    enc --> gpu
```

| file | role |
|---|---|
| [src/gguf.c](src/gguf.c) | maps a GGUF file, reads keys and tensor descriptors, bounds-checks all of it |
| [src/tokenizer.c](src/tokenizer.c) | Qwen pre-tokenizer regex and BPE merges, special tokens |
| [src/quant.c](src/quant.c) | row dequantization and CPU dot products (f32, f16, bf16, q8_0, q2_K, q3_K, q4_K, q5_K, q6_K, iq4_nl, nvfp4, mxfp4) |
| [src/metalmoe.c](src/metalmoe.c) | model loading and validation, MTP loading, `METALMOE_ABLATE` edit, CPU reference forward (with the QSA indexer), sampler |
| [src/metal_setup.m](src/metal_setup.m) | compiles the kernels at runtime, wraps weights, allocates scratch and state |
| [src/metalmoe_metal.m](src/metalmoe_metal.m) | encodes a block of tokens as one command buffer; prefill, decode, MTP, speculative step |
| [include/gpu_params.h](include/gpu_params.h) | parameter structs shared by host and kernels; route hash and Gumbel noise, same on both |
| [src/vision.c](src/vision.c) | pictures: decode, bicubic and Lanczos resize as Pillow |
| [src/vit.m](src/vit.m), [src/kernels/vit.metal](src/kernels/vit.metal) | the image encoders of the four models on the GPU, and the queue of image rows that Mistral 5, Inkling 2 and Muse Glimmer take from them |
| [src/expert_cache.m](src/expert_cache.m) | optional expert cache: slot pool, per-layer handshake, loader thread, shadow experts |
| [tools/gguf_dump.c](tools/gguf_dump.c) | prints a GGUF's keys and tensors |
| [tools/expert_stats.c](tools/expert_stats.c) | expert usage over a text: concentration per layer, resident expert bytes |
| [src/inkling2.c](src/inkling2.c) | Inkling 2 (`inkling2_loop`): loading and CPU reference forward (see Inkling 2) |
| [src/inkling2_metal.m](src/inkling2_metal.m), [src/kernels/inkling2.metal](src/kernels/inkling2.metal) | Inkling 2 Metal path: host (blocks of 512 tokens, shared matmuls and expert lists) and kernels (depth mix, loop control, short conv, relative-bias attention and its flash-attention prefill, sigmoid router, SITU) |
| [src/ink2_dspark.c](src/ink2_dspark.c), [src/kernels/dspark.metal](src/kernels/dspark.metal) | Inkling 2 DSpark drafter: safetensors loading, CPU reference, `ink2_spec_next`; its kernels (context from the taps, block attention, Markov head) |
| [src/glimmer.m](src/glimmer.m) | Muse Glimmer: loading, Metal blocks (shared matmul and attention kernels), K/V snapshots |
| [src/mistral5.m](src/mistral5.m), [src/kernels/mistral5.metal](src/kernels/mistral5.metal) | Mistral 5: loading, Metal blocks, speculative step with the MTP head, snapshots; kernels (residual streams, Gated DeltaProduct, attention indexer, router) |
| [include/metal_pass.h](include/metal_pass.h) | helpers to encode a pass (bindings, barriers, shared matmuls), for `mistral5.m` and `vit.m` |
| [tools/ppl.c](tools/ppl.c) | perplexity of a text (prefill, then teacher-forced decode), speeds, expert cache counters |
| [tools/metalmoe_server.c](tools/metalmoe_server.c) | Anthropic Messages API for Claude Code: chat template, tool calls, SSE, prompt cache |
| [tools/agent/](tools/agent/) | metalmoe_agent: terminal UI, agent loop, tools, permissions, hooks, MCP, sessions |
| [app/](app/) | the Mac app: engine, models, agent sessions, pictures, documents, settings |
| [src/flux2.m](src/flux2.m), [tools/metalmoe_image.c](tools/metalmoe_image.c) | FLUX.2 [klein]: text encoder, transformer, autoencoder as MPSGraph graphs; the program around them (pictures, masks, `--json`) |
| [tools/mac.m](tools/mac.m) | PDF pages as text and pictures (PDFKit), for the server and the agent; the clipboard's pictures and files |

The kernels are concatenated into `build/kernels_src.h` at build time and compiled by Metal when the program starts.

## Model

40 layers, embedding 2048, vocabulary 248320. Each layer carries **4 residual streams** (hyper-connections) instead of
one: a mix reads the streams into the block's input, and the block's output is added back to each stream with its own
weight.

```mermaid
flowchart TB
    emb["token embedding<br/>copied into 4 streams"] --> L
    subgraph L["layer i (x40)"]
        direction TB
        P["PLE (layer 1 only)<br/>n-gram embedding, gate, dilated conv"]
        M1["hc mix: RMS norm per stream,<br/>low-rank down/up, gated mean"]
        TM{"layer type"}
        DN["Gated DeltaNet<br/>30 layers"]
        FA["full attention + QSA indexer<br/>layers 3, 7, ..., 39"]
        C1["add back to the 4 streams"]
        M2["hc mix"]
        MOE["MoE: router top-8 of 256 experts<br/>+ shared expert"]
        C2["add back to the 4 streams"]
        P --> M1 --> TM
        TM --> DN --> C1
        TM --> FA --> C1
        C1 --> M2 --> MOE --> C2
    end
    L --> out["output hc mix"] --> head["output head<br/>248320 logits"]
```

- **Gated DeltaNet** (linear attention): 16 key heads, 32 value heads of 128. A causal conv of width 4, then a
  recurrent state per value head (128x128) updated by the delta rule. Constant memory per token.
- **Full attention**: 16 query heads, 2 KV heads of 256, rope on 64 dims, output gate. K/V cache in half, or with
  `METALMOE_KV=q8` in q8_0 (544 instead of 1024 bytes per position and layer: about 20 -> 11 KB per position over the 10
  layers; perplexity 2.489 -> 2.507 on 1000 tokens of C, prefill and decode speed unchanged at 24k tokens).
- **QSA indexer**: keys are pooled in groups of 4 positions. Once a token sees more than 512 pools (2048 positions),
  it attends only its top 512 pools by indexer score, plus its own incomplete pool.
- **PLE** (per-layer embedding): rows of an 11.5 GB table addressed by hashes of the last 1-3 tokens. The table stays
  in the CPU mmap; the CPU gathers rows for each block.
- **MoE**: 256 experts of width 512 (q4_K here; q3_K, q5_K, q6_K and q8_0 also run, mixed per tensor as in Q5_K_M),
  8 per token, plus a shared expert with a sigmoid gate.

## Metal path

One block of T tokens = one command buffer. The CPU gathers what only needs token ids (embedding rows, PLE rows) into a
staging buffer. Prefill double-buffers it, so the CPU gathers block i+1 while the GPU runs block i.

```mermaid
sequenceDiagram
    participant CPU
    participant STG as staging (2 slots)
    participant GPU
    CPU->>STG: gather block 0 (embeddings, PLE rows)
    CPU->>GPU: commit block 0
    CPU->>STG: gather block 1 (other slot)
    CPU->>GPU: commit block 1
    GPU-->>CPU: block 0 done
    CPU->>STG: gather block 2 (slot of block 0)
    CPU->>GPU: commit block 2
    GPU-->>CPU: block 1 done
    Note over CPU,GPU: the last block returns the logits of its last token
```

Two regimes, picked by block size (`MV_MAX_T` = 8):

| | T <= 8 (decode, speculative verify) | T > 8 (prefill) |
|---|---|---|
| dense matmul | matvec: each weight chunk dequantized once into registers, dotted with every token (`mv_*` up to 4 tokens, `mv8_*` up to 8: 8 accumulators cost T 1-4 about 10%) | tensor-unit matmul on half activations (`METALMOE_MM=simd`: simdgroup matmul) |
| MoE | matvec over the T*8 selected experts | per-expert entry lists, matmul per expert |
| DeltaNet | token by token in registers | chunked over 64 tokens on the tensor units |
| attention | split-K: keys split over threadgroups, partial softmaxes merged | flash attention on the tensor units; sparse gather past ~8k tokens |

The encoder is concurrent: each dispatch waits for the earlier ones (a barrier) unless the host marks it independent.
Decode runs about 1090 dispatches per token, 780 of them after a barrier. A decode or speculative step gathers its
embedding and PLE rows on other threads while the main thread encodes the block (0.6 ms each; decode 15.8 -> 15.3 ms
per token). Router and indexer always use f32 activations:
their top-k picks flip on near ties. The router kernel also records each position's smallest margin and route signature.

A failed command buffer is recovered: the state is rebuilt by replaying the token history as one prefill, then the
call is retried once.

Weights are not copied. Metal buffers wrap the GGUF mmap (no-copy), in chunks of at most 16 GB; neighbouring chunks
share a page, and a tensor belongs to the chunk that holds all of it. Small weights (norms, conv kernels) are
dequantized into one f32 buffer.

## Expert cache

By default the 10240 routed experts of the main layers (18.1 GB) sit in no-copy buffers over the mmap, and
Metal keeps all of them resident. Routing is concentrated but depends on the text: over 8000 tokens, 99% of the
routings go to 6060 experts on prose and 7350 on code, and 5-12% are never used.

`METALMOE_EXPERT_CACHE_GB=n` keeps them out of the GPU buffers and in a pool of n GB of slots (at least one layer's 256
experts), least recently used out. After each layer's router the command buffer signals a shared event and waits.
A loader thread reads the picks, `pread`s the missing experts into free slots, writes the slot table and releases
the GPU. The expert matmuls read their weights through the table, so the output is bit-identical (`ecache_test`).

`METALMOE_EXPERT_CACHE_GB=auto` sizes the pool at load: the smaller of the GPU's working set left and the pages macOS can
hand out without swapping, less 6 GB, and for Qwen4 12 GB at most. The memory other apps were just pushed out of counts
as free: with 17 GB in the swap an unlimited `auto` took 15-16 GB and a request with a picture took 46-49 s, against
8-10 s with 12 GB and 4-5 s with 8.

Prefetch (pre-gating): alongside each layer's router the GPU also runs the next layer's router on the same input.
After releasing the GPU, the loader starts reading those guesses in the background; the next handshake waits only
for the guesses it actually picked, and slots still being filled are never evicted.

```mermaid
sequenceDiagram
    participant GPU
    participant T as loader thread
    participant F as GGUF file
    GPU->>GPU: layer l: attention, router
    GPU->>T: event 2r+1 (picks in I)
    T->>T: table lookup, LRU victims
    T->>F: pread missing experts into slots
    T->>GPU: event 2r+2 (table written)
    T->>F: background pread of layer l+1 guesses
    GPU->>GPU: layer l experts via the table
```

Measured on a busy machine, so the baselines drift between runs (plain decode 27-32 ms per token without the
cache). Tokens without a miss cost about the same as without the cache: the 40 handshakes are cheap. Misses wait
for the disk:

| cache | resident experts | decode | synchronous misses |
|---|---|---|---|
| off | 18.1 GB | 27.2 ms/tok | - |
| 12 GB | 12 GB | 36.3 ms/tok | 0.8% (2.6 experts per token) |
| 5 GB | 5 GB | 38.3 ms/tok | 6.3% (20 per token) |

Prefetch, measured A/B in one session: prefill with 5 GB goes from 509 to 594 tok/s (658 without the cache) and
decode with a 0.6 GB cache from 94 to 82 ms per token. At 8 GB decode does not change measurably (about 40 ms
either way): of 10 guesses per token 6.7 are picked, but one layer of lead (~0.5 ms) is shorter than a read, and
guessing 2 or 3 layers ahead was less precise and no faster. Reads go through the page cache, which macOS reclaims under pressure, unlike
the wired buffers. `tools/expert_stats` measures usage on your own text.

Mistral 5, whose experts are larger than the memory, changes two things: a prefill block that goes through more experts
than fit evicts the ones used last, not first (in layer order LRU would drop each layer just before its next use), and
the reads skip the page cache. For that `F_NOCACHE` needs whole pages of the file read into whole pages of memory, so
each matrix starts in its slot as far into a page as in the file. With unaligned reads 11 GB of experts stayed in the
page cache a second time, and macOS swapped other memory out to keep them: 29 of the 40 layers with a 12 GB pool went
from 29-73 to 23-25 ms per token with aligned reads. Metal aborts a command buffer that waits about 5 s on one event
(measured: one 6 s wait fails, 28 waits of 1.6 s pass). A wait covers the misses of one layer, at most 1.7 GB for Nano,
so only a disk slower than 350 MB/s gets there; the request then fails and the next one starts from the last snapshot.

### Shadow experts

`METALMOE_SHADOW=file.gguf` (with the cache on) also maps a low-bit copy of all the routed experts (q2_K: 10.6 GB,
any of q2_K / q3_K / q4_K with the same shapes). Prefill is unchanged: every pick gets a slot, so the prompt is
exact. In decode (handshakes of up to 64 picks) the GPU does not wait for the disk: each expert matmul runs once for
the picks with a usable slot (from the pool, Q4) and once for the others (from the shadow), while their loads go on
in the background. Output is deterministic: a background load becomes usable exactly 2 tokens later (waited for if
late, which did not happen in the runs below), victims are chosen by use alone and decode does not prefetch.

Make the file with llama.cpp (the imatrix on some text of yours; only the expert tensors are read):

```sh
llama-imatrix -m models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -f calib.txt -o imatrix.gguf --chunks 120 -c 512
llama-quantize --allow-requantize --imatrix imatrix.gguf --include-weights _exps \
  --tensor-type ffn_gate_exps=q2_K --tensor-type ffn_up_exps=q2_K --tensor-type ffn_down_exps=q2_K \
  models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf models/shadow-Qwen4-35B-A3B-Q2_K.gguf Q2_K
```

`tools/ppl` measures it: 512 tokens of prose prefilled, the next 512 scored in teacher-forced decode (Q4 without
cache: 1.8385; cache alone gives the same).

| cache | shadowed routings | perplexity | decode, cache alone / with shadow |
|---|---|---|---|
| 4 GB | 10.8% | 1.8816 (+2.3%) | 33-35 / 35-41 ms/tok |
| 2 GB | 21.2% | 1.8773 (+2.1%) | - |
| 1 GB | 31.1% | 1.9149 (+4.2%) | 38-40 / 41-42 ms/tok |

Repeated runs give the same perplexity to the last digit. On this machine (36 GB, swap nearly full) the shadow did
not make decode faster: the extra 10.6 GB compete for RAM and decode loses the prefetch. It is worth trying only
with free memory. `METALMOE_SHADOW=self` uses the model's own experts as the shadow; `ecache_test` then requires
identical logits. The first decode reads the touched parts of the shadow file from disk.

## Uncensored edit

[OpenUncensored/Qwen4-35B-A3B-Uncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) removes
refusals by directional ablation: on layers 8 to 33, each residual writer (DeltaNet `ssm_out` or attention
`attn_output`, routed and shared expert `down`) becomes `W' = W - s B Bᵀ W`, with one rank-2 basis `B` and `s = 1.5`
per layer. Its `edit.safetensors` (1.3 MB) holds `B` and `s`. `METALMOE_ABLATE=edit.safetensors` applies the edit to
the block outputs, `y -= s B (Bᵀ y)` after the attention and the MoE of those layers. That equals the edited weights,
because a layer's writers share `B` and `s` and their outputs are summed linearly. The Q4_K_M model, the shadow
experts and the MTP file stay as they are; no 70 GB conversion.

```sh
curl -L -o models/uncensored-edit.safetensors \
  https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/resolve/main/edit.safetensors
METALMOE_ABLATE=models/uncensored-edit.safetensors METALMOE_EXPERT_CACHE_GB=auto ./build/metalmoe_server …
```

The loader refuses a file that edits other tensors, only some writers of a layer, or a layer's writers differently.
Measured: `gpu_test` with the edit matches the CPU path (corr 1.000000); `ppl` 1.8447 against 1.8385 without it.
Disk snapshots (`-s`) are keyed by the edit too. The GGUF builds of the same model mix q6_K and q4_K experts (no
expert cache) and use q5_0, which this engine does not read.

## Inkling 2

Second model: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(GGUF architecture `inkling2_loop`, 128 experts, 8 used), API in [include/inkling2.h](include/inkling2.h): the
loader, the GPT-4o pre-tokenizer (`tokenizer.ggml.pre` `inkling2`, whole pre-tokens first), NVFP4 weights (the
experts, with a scale per expert), the CPU reference forward, the Metal path, speculative decoding with the DSpark
drafter, images, and the server.

The server picks the model by the GGUF's architecture; the same options apply; the second file is the DSpark drafter
and `-v` the image encoder (both optional):

```sh
./build/metalmoe_server models/Inkling-2-Mini-UD-Q4_K_M.gguf models/Inkling-2-Mini-mtp.safetensors \
    -v models/mmproj-Inkling-2-Mini-BF16.gguf -c 65536 -s snapshots
```

It renders Inkling's own template (tool specs as sorted compact JSON, one `<|message_ROLE|>…<|end_message|>` per
content part, a thinking-effort line: off 0, low 0.2, high 0.9, xhigh 0.99) and reads its output as parts: thinking
and text are streamed, `<|content_invoke_tool_json|>` parts become `tool_use` blocks. The prompt cache works as for
Qwen4; an Inkling snapshot holds the conv histories and the K/V rows of the last 1024 positions of the sliding-window
slots (their ring is overwritten), plus the full-attention rows when stashed.

What differs from Qwen4: no RoPE (a learned bias per relative distance, rank 16, and a sink logit per query); short
causal convolutions (kernel 4) after K, V, the attention output and the MoE output, with input-dependent taps on the
full-attention layers; a new residual stream every 6 layers, each block input mixed from the earlier stream starts by
attention over depth; layers 6-17 run three times (48 layer visits), each later pass restarting from the prelude with
gated messages from the previous pass; sigmoid router with a selection bias and SITU activation; final logits
soft-capped at 30.

```sh
curl -L -o models/Inkling-2-Mini-UD-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-Q4_K_M.gguf
./build/ink2_logits_test models/Inkling-2-Mini-UD-Q4_K_M.gguf
```

Measured: 50 tokens (chat markup, code, digits, accented capitals), tokens identical to llama.cpp, logits corr 1.00000
at every position, 0.49 s per token on the CPU. Metal vs CPU (`ink2_gpu_test`): relative logit error 2-10%, the same
top token; the CPU path keeps K/V in f32, and the int8 rounding moves near-tied router choices (2-4e-4 with a half
cache). Perplexity is unchanged (256 tokens of this repo's sources scored in teacher-forced decode: 1.451 half vs 1.446
int8 after 512 tokens, 1.161 vs 1.165 after 16000). Metal at 2610 tokens (`INK2_GPU=1 ink2_logits_test`): the same top token as llama.cpp at the 9 positions
compared, corr 0.994-0.998. Compared at every position on that repetitive prompt (numbered lines), llama.cpp is not a
stable reference: its logits leave ours (corr down to 0.71) from position 1 on its CPU backend, from 47 or 87 on
Metal depending on its context size, while our CPU and Metal paths agree (router near ties, see Known limits, are a
likely cause). Speed (M5 Max, `ink2_gpu_test bench`): prefill 1200
tok/s at 2048 tokens, decode 21 ms per token (48 layer visits); at 32768 tokens (`INK2_BENCH_N=32768`) prefill 920
tok/s, decode 25 ms per token (decode attention split over the keys, one load per key for the 3 heads of a KV head). In the server: tool calls and the prompt cache work
with Claude Code's request format (a reply re-rendered as the next prompt hits the cache to its last token).

### Images

```sh
curl -L -o models/mmproj-Inkling-2-Mini-BF16.gguf \
  https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/mmproj-BF16.gguf   # 0.6 GB
```

`tools/cc.sh inkling` and `metalmoe_agent -m inkling` load the encoder when they find this file. A picture is taken at its own
size, as cells of 40 x 40 pixels, one token each, the last column and row padded. Above 2048 cells (3.3 megapixels) it is
scaled down; `METALMOE_IMG_MAX_TOKENS` moves that limit. The encoder is a ViT of 23 blocks that runs on the GPU
([src/vit.m](src/vit.m)): 0.1-0.3 s for 400 cells, 1.1-1.7 s for 2000.

The limit was chosen by asking for 12 rows out of the 236 on a full MacBook screen (3456 x 2234, 13 pt text) and 12 out of
the 365 on a 4K one (20-pixel text). At 1024 cells the model copies 0 and 5 of them right, at 2048 12 and 11, at 4096 12 and
11 again, with 6-10 s of encoder per picture.

Against llama.cpp's mtmd on the same pixels (`vit_test`) the embeddings have a mean correlation per cell of 0.99997 or
better (worst cell 0.9991). After a prompt with a picture the top token is the same and the logits correlate at 0.990; with
mtmd's embeddings in place of ours they reach 0.998, so most of that distance is the model's own sensitivity to small
differences.

### DSpark speculative decoding

[include/ink2_dspark.h](include/ink2_dspark.h), [src/ink2_dspark.c](src/ink2_dspark.c) (CPU reference, sampling),
[src/kernels/dspark.metal](src/kernels/dspark.metal) (host in `inkling2_metal.m`). The drafter is Inkling-2-Mini's
`mtp.safetensors` (bf16, 0.64 GB, read in place): 3 dense layers over the block [anchor, mask × 7] that attend to a
context built from the target's residual stream at layer visits 5, 23, 41 and its final normed output, then a gated
RNN (rank 256) that turns each row into a token through the target's output head. Every target block also writes
the drafter's context (no measurable prefill cost); `ink2_spec_next` drafts, verifies the anchor and the drafts in one
block, keeps the target's own picks and rolls the short-conv histories back to the last accepted token (each conv
logs its inputs during the verify). The verify is bit-identical to plain decoding: the same matvecs (up to 8 tokens)
and, per token, the split-K decode attention with the splits decode would use, so greedy output matches plain decoding
token for token, and sampling gives the same samples (`metalmoe_sample` per position).

```sh
curl -L -o models/Inkling-2-Mini-mtp.safetensors \
  https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/mtp.safetensors
./build/ink2_dspark_test models/Inkling-2-Mini-UD-Q4_K_M.gguf models/Inkling-2-Mini-mtp.safetensors gpu 128
```

`tools/cc.sh inkling` and `metalmoe_agent -m inkling` load it when `models/` has this file.

Each verify token reads its own 8 experts, so a step with n drafts costs about 1.1 + 0.5 n single-token steps, and drafts
pay only when they are accepted. A step therefore verifies as many (0 to 3) as give the most tokens for that time at the
acceptance of the last 16 checked, and when none pays it decodes 128 tokens plainly before trying again. Measured (M5
Max, Q4_K_M, greedy, `ink2_dspark_test`): 1.17-1.45x on code, 0.97-1.00x on Italian and English prose, where 3 drafts at
every step took twice the time (0.47x). In a Claude Code session (`tools/cc.sh inkling`, a function to fix, one to add
and their test: 2,581 tokens at temperature 0.6 after 14,000 of context) decoding was 1.19x as fast as its own plain
steps: 1.18-1.45x in the requests that read files and wrote code, 1.03x in the last two (a command, the summary). The
gain shrinks while another app uses the GPU (one code prompt: from 1.13x to 1.00x with a browser at 20%).
`INK2_DRAFT=n` (1-7) verifies n at every step. Shortcut: snapshots do not hold the drafter's context, so it does not see
the text a restart restores from the disk (output unchanged). With only the system prompt restored an edit made 3.05
tokens per step instead of 3.24; with the code to edit restored too, 1.01.

Uncensored: [OpenUncensored/Inkling-2-Mini-Uncensored](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored)
edits only the attention output projections of layers 4-23, `W' = W - s Q Qᵀ W` with one rank-2 `Q` (s = 4.0, and
2.5 on the loop core, which runs three times). [tools/ink2_edit.py](tools/ink2_edit.py) turns its `edit.pt` into a
safetensors file (a restricted unpickler: it builds tensors and nothing else); `METALMOE_ABLATE` then applies it to
the projection outputs, before the post-attention convolution (per channel, so it does not commute with the edit):

```sh
curl -L -o models/inkling-uncensored-edit.pt \
  https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored/resolve/main/edit.pt
python3 tools/ink2_edit.py models/inkling-uncensored-edit.pt models/inkling-uncensored-edit.safetensors
METALMOE_ABLATE=models/inkling-uncensored-edit.safetensors ./build/ink2_logits_test models/Inkling-2-Mini-UD-Q4_K_M.gguf
```

With the edit the logits move away from the stock model's (corr 0.94-0.99 over the 50 test tokens, the top token
mostly the same); there is no GGUF of the edited model to compare against exactly. A Qwen4 edit file is refused by
the Inkling loader and the other way round.

## Muse Glimmer 1.5

`Muse-Glimmer-1.5-30B` (GGUF architecture `muse-glimmer`, one file, Metal only): a dense transformer of 52 layers,
three with a 2048-token sliding window then one global, with a gated attention output. The server, `metalmoe_agent -m
glimmer` and `tools/cc.sh glimmer` run it; llama.cpp is the reference (`glim_logits_test`: same tokens, logits corr
0.999 or better past the window, prefill and decode).

```sh
tools/cc.sh glimmer     # expects models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
```

Memory: 15.7 GB of weights and 52 KB of K/V per position (7 GB at 131072). A prompt-cache snapshot keeps only the
last 2048 rows of the sliding-window layers. No drafter model, no ablation edit, one worker.

**Images.** They need the encoder's file, which `tools/cc.sh glimmer` and the agent load when they find it:

```sh
curl -L -o models/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf   # 2.1 GB
```

A picture is stretched to a grid of cells of 28 x 28 pixels, one token each, 2048 at most here (1.6 megapixels). The
encoder, a ViT of 50 blocks, runs on the GPU ([src/vit.m](src/vit.m)): 0.8 s for 800 cells, 2.3-4.5 s for 2000. The model
accepts up to 4096 cells, with `METALMOE_IMG_MAX_TOKENS=4096`: it then reads small text better, but a full screen takes
20-33 s before the first word instead of about 10. Rows copied right, of 12 asked, from three screens full of text:

| cells at most | 3456 x 2234, 13 pt | 3840 x 2160, 20-pixel text | 1179 x 2556 (a phone) |
|---|---|---|---|
| 1024 | 7 | 2 | 12 |
| 2048 | 11 | 7 | 12 |
| 4096 | 12 | 12 | 12 |

Against llama.cpp's mtmd on the same pixels the embeddings have a mean correlation per cell of 0.997 to 1.0000. A few
cells of small norm differ more, as they do between llama.cpp's own CPU and Metal encoders. After a prompt with a picture
the top token is the same and the logits correlate at 0.9993.

Speed on the M5 Max, runs alternated with `llama-bench` while other apps also used the GPU (`glim_logits_test model bench`):

| | MetalMoE | llama.cpp |
|---|---|---|
| prefill, 2048 tokens | 450-580 tok/s | 410-440 tok/s |
| prefill, 8192 tokens | ~330 tok/s | ~310 tok/s |
| decode, empty context | ~23 tok/s | ~24.5 tok/s |
| decode, 2048 tokens in context | ~21.5 tok/s | not measured |

Decode is bound by memory: each token reads 14.9 GB of weights, about 39 of its 45 ms, at some 380 GB/s where a
read-only kernel reached 404. Prefill attention runs on the tensor units (`fa_d128`); one-token steps use `mv1_q4_K` and `attn1`.

**N-gram drafts** (always on, `METALMOE_NO_NGRAM=1` turns them off): when the last 4 or more tokens occurred before,
the up to 31 tokens that followed them are verified in one block. The block costs about 85 ms for 4 tokens and 110 for
32, against 44 for one step, because `mq32_q4_K` spends its time dequantizing the weights, not on the columns. Server, same machine
load: rewriting a file 10 -> 59 tok/s, a list of edits to a file 13 -> 24, prose unchanged. Verify blocks use half activations and
one-token steps f32, so a near tie can pick another token than plain decoding.

## Mistral 5

`Mistral 5 Nano` (NemoChonk Nano 95B-A7B Preview; GGUF architecture `nemochonk`, MXFP4 weights, one 53 GB file, Metal
only) is larger than the machine's memory: its 14336 experts (47.9 GB) stay in the file and always go through the
[expert cache](#expert-cache). The server, `metalmoe_agent -m mistral` and `tools/cc.sh mistral` run it.

```sh
# the model; optional: the MTP head for speculative decoding (3.5 GB), the image encoder (1.8 GB)
for f in NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
         mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf; do
  curl -L -o models/$f https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/main/$f
done
tools/cc.sh mistral   # uses the ones it finds; by hand: metalmoe_server model.gguf mtp.gguf -v mmproj.gguf
```

What differs from the other models ([src/mistral5.m](src/mistral5.m)): three residual streams, which every block reads,
mixes and writes with learned weights; 32 of the 40 layers are recurrent (Gated DeltaProduct: a matrix per head instead
of K/V rows), 8 are attention with one K/V head and no positions, where a small indexer picks the 2048 cells each token
attends to; 28 layers have 512 experts, 10 per token, working in a latent space of 768. The router reads the streams
before the layer's recurrent or attention block, so the file reads run while the GPU does that block.

Memory: 4.6 GB of weights, 1.7 GB of scratch, 12 KB per position (1.6 GB at 131072), and the expert pool, which `auto`
(the default here) sizes to what is left: 9 to 15 GB with other apps open, 18-31% of the experts. A prompt-cache
snapshot takes 32 MB without its K/V rows. The MTP head adds 0.4 GB and 512 experts. A prefill block goes through about
75% of all the experts whatever its length, so blocks are 4096 tokens long, and the experts are read past the page
cache, which would only hold a second copy of the pool (see Expert cache).

Checked against llama.cpp (`mi5_logits_test`; Homebrew's did not know `nemochonk` yet, so build its main branch and pass
`REF="-I… -L… -lllama -Wl,-rpath,…"` to `make build/mi5_logits_test`). Its CPU path rounds activations to 8 bits, which
costs more than our half-precision prefill, so the truth here is llama.cpp with its dot products patched to f32. On the
42-token prompt our f32 kernels (`METALMOE_MM=simd`) match it exactly (corr 1.00000 at all 9 positions), the default
ones at 0.9977 or better, stock llama.cpp at 0.9899 or better. On 3274 tokens (numbered lines, continued in the reply)
the top token is the same at all 9 positions, at 0.9978 or better (stock llama.cpp: 0.9946). At 49321 tokens too (Nano's
own weights, six codes hidden in source code and manual pages, the positions inside the answer that lists them): at
0.9948 or better, speculative and plain decoding give the same 169 tokens at temperatures 0, 1 and 30, and a restored
snapshot the same bits. At 127581 tokens, not compared with llama.cpp, the answer still has all six codes. On 71045
tokens small random models with the shapes of Nano and Flash match at 0.9999 with the f32 kernels; with the default ones
Flash's drops to 0.956 at one position, since random weights amplify the half-precision error.

Router near ties (see [Known limits](#known-limits)) matter more here, because a different expert changes the recurrent
state for good: over 2159 tokens and 11 MoE layers 0.6% of the routings differed, and the first differences were between
experts about 1e-6 apart. Inside the user's turn, where an instruct model is not trained to predict, the top token can
then be another one; in the reply, where it writes, it was not. So the test compares positions in the reply.

Speed on the M5 Max, source code and manual pages as the text:

| tokens in the prompt | pool | prefill | decode |
|---|---|---|---|
| up to 21000, no MTP head | 14-15 GB | 720-760 tok/s for the first 4096, then 780-1060 | 24-31 tok/s |
| 49301, with it | 9.2 GB | 619 tok/s | 27 tok/s |
| 127581, with it | 8.1 GB | 551 tok/s (668 for the first 8192, 459 at 120000) | 23 tok/s |

A decoded token uses 280 experts, of which 25-75 come from the file (3.3 MB each). A smaller pool reads more: with 8 GB
decode takes 36-45 ms per token instead of 32-41, at short contexts. Other apps on the GPU take prefill down to 400-680
tok/s. A new process starts with an empty pool: its first 40 tokens after a snapshot of 49301 came at 12-14 tok/s.

The server renders the GGUF's own template (checked against Jinja in `--selftest`; effort off and low become `low`,
xhigh `max`, the rest `high`), streams `[THINK]` as thinking and turns `[TOOL_CALLS]` into `tool_use` blocks. It samples
as the model card recommends when a request does not say: temperature 1, min-p 0.005, no top-k, no top-p.

**Drafts.** With the MTP head's file the server and the agent decode speculatively (`mi5_spec_next`): up to 3 drafts
from the head, then one block of the model over the last token and the drafts. Draft and pick at a position use the same
Gumbel noise, so a seed gives the tokens of plain decoding whatever is drafted, up to rounding in near ties. Nano's head
matches llama.cpp's (160 entries, corr 0.9999 or better, the same picks). The gain is small, because a verified row
brings its own experts, about 60 of them from the file: it costs half a plain step (a quarter with every expert in
memory). So a draft is verified only when the head gives it 70% or more, and when drafts stop paying 128 plain steps
follow. Against plain decoding, runs alternated: editing code 1.18 times as fast, new code 1.06, a code review 1.03,
Italian prose 1.00.

**Images.** With the encoder's file (`-v`) the server takes `image` blocks with a base64 source, in user messages and
tool results; the [terminal agent](#terminal-agent) loads the file by itself. A picture is a grid of cells of 28 x 28
pixels, one `[IMG]` token each and `[IMG_BREAK]` between rows, its longest side scaled down to 1540 pixels at most (3025
cells). The encoder (a ViT of 30 blocks, [src/vit.m](src/vit.m)) runs on the GPU. It wires its weights one layer at a
time and keeps nothing after an image, so the memory stays with the experts: 805 cells take 0.8 s, 1925 cells 4.1 s,
3025 cells 6 s, up to twice that while another app uses the GPU. Against llama.cpp's mtmd on the same pixels the
embeddings have a mean correlation per cell of 0.9986 to 1.0000. A few cells of small norm differ (21 of 1925 below
0.99), and they differ more between llama.cpp's own Metal and CPU encoders. After a prompt with a picture the logits
match at 0.9993, with the same top token.

Not done: the ablation edit, more than one worker, n-gram drafts. Mistral 5 Flash (422B-A24B, 233 GB in three files)
uses the same code: its split files, shapes and kernels are checked on a small random model against llama.cpp, its MTP
step against plain decoding; its real weights never ran.

## Speculative decoding with MTP

The MTP layer is one extra transformer layer (attention + MoE) with its own caches. From the target's residual streams
at position i and the token at i+1, it predicts the token at i+2: a draft. Each step verifies the token and its draft
together as a block of 2.

```mermaid
flowchart TB
    start(["tok: next token, not evaluated yet<br/>draft: MTP guess for the token after it"]) --> cb
    subgraph cb["one command buffer"]
        V["verify block [tok, draft], T = 2<br/>recurrent state checkpointed after tok"]
        A["argmax of both rows on the GPU<br/>y0 = pick after tok, y1 = pick after draft"]
        D["MTP on (row 0, draft), (row 1, y1)<br/>argmax: next draft"]
        V --> A --> D
    end
    cb --> chk{"y0 == draft?"}
    chk -- yes --> acc["emit draft, y1<br/>next tok = y1"]
    chk -- no --> rej["emit y0, rewind 1 position"]
    rej --> cb2
    subgraph cb2["second command buffer"]
        R["copy back DeltaNet and PLE state<br/>from the checkpoint"]
        D2["MTP on (row 0, y0)<br/>argmax: next draft"]
        R --> D2
    end
    cb2 --> next(["next tok = y0"])
```

With sampling, every "argmax" above is a Gumbel-max sample: argmax of logits / temp plus noise keyed by (seed,
position, token), the same on CPU and GPU. The emitted token is always the target's sample, and the draft uses the
same noise as the target. So a draft d is kept with probability p(d), a rejection yields p without d (exact
speculative sampling), and the tokens equal plain sampled decoding with the same seed.

**N-gram drafts.** When the last 3 tokens (the next one included) occurred earlier in the context, the tokens that
followed them there are drafted instead, up to 7 (a block of 8 still runs on the matvec path), stopping after an end
token. One command buffer verifies [tok, d1, .., dk] with a pick on every row and runs the MTP entries of the rows.
The drafts are kept up to the first pick that differs, then that pick is emitted. The verify block checkpoints the
recurrent states (DeltaNet conv and state, PLE history) after each row but the last (7 slots, about 0.4 GB with MTP);
a partial acceptance copies back the one after the last kept row, with no replay; the MTP entry of that row waits for
the next step. Copied text (code being edited, files quoted back, earlier turns) is where this pays: 5.3 tokens per
step there (2.9 with 3 drafts at most; 3, 4, 5, 6, 7 drafts: 1.43, 1.48, 1.49, 1.63, 1.67x over plain decoding).
Elsewhere the MTP step runs as before. `METALMOE_NO_NGRAM=1` turns it off.

More MTP drafts per step do not pay: the MTP layer run on its own output (DeepSeek-style chaining) is right after a
right first draft 58% of the time (0.92, 0.54, 0.16 at depths 1-3, greedy, code), while each verify token costs about
3.7 ms (a block of 2 is 19 ms, of 3 is 23 ms): a second draft would need 77%.

The output is bit-identical to plain greedy decoding. The verify block computes each row exactly as a block of 1
would: the split-K partition of the attention depends only on the number of keys, and the matvec sums each token in the
same order. K/V, indexer and token arrays are written by position, so a rejection needs no rollback for them.

## Tests

Most tests take the first model shard; the ones marked llama.cpp need it installed. `make check` runs those that need no
model.

| test | checks |
|---|---|
| `gpu_test model [prompt]` | Metal vs CPU reference, logits at every position |
| `block_test model` | blocks of T = 2..4 vs one block |
| `prefill_test model [file]` | blocked prefill vs token-by-token decode, timings |
| `decode_long model file` | decode at long context vs one blocked prefill |
| `sparse_cmp model file [n_ctx]` | sparse flash attention vs the masked dense walk |
| `attn_kernel_test` | attention kernels (half and q8_0 K/V) vs a double-precision CPU reference, synthetic data, no model |
| `quant_test` | rows of every quantized type and of bf16 made by ggml: dequantization bit-identical to ggml's, Metal matvec / matmuls vs a double reference, no model |
| `mtp_test model mtp [n] [prompt]` | MTP draft acceptance against greedy |
| `spec_test model mtp [n] [prompt]` | speculative vs plain decoding: identical tokens, speed (exit 2 if they differ) |
| `qsa_test model` | CPU QSA indexer vs GPU, with top_k lowered so pool selection runs from position 11 |
| `recover_test model [mtp]` | injected GPU failures mid-decode (plain, speculative, first prefill): identical tokens |
| `ctx_test model file` | the same logits at n_ctx 8192 and 140000 |
| `ecache_test model file [mtp]` | expert cache (`METALMOE_EXPERT_CACHE_GB`, 0.6 GB when not set: constant eviction) vs every expert wired: bit-identical logits and speculative tokens |
| `gguf_test` | GGUF parser on a synthetic file: truncations and corruptions are rejected, no model |
| `sample_test` | `metalmoe_sample`: frequencies follow softmax(logits / t) (chi-square), determinism, min-p, top-k and top-p cuts, the same token as a full sort gives, no model |
| `snap_test model [mtp]` | snapshot restore without and with K/V rows and through a file: bit-identical logits; a truncated file is refused |
| `metalmoe_server --selftest` | chat template rendering vs Jinja, images and PDF documents in the prompt, tool-call, thinking and stop-sequence stream parsing, domain filter, a client that leaves, no model |
| `metalmoe_agent --selftest` | SSE parsing, permission rules and the commands they must find, sandbox, processes that hang, sessions, file tools, Bash directory, Glob, Grep, pictures (Read, attached to a prompt, from an MCP server, from a private clipboard), PDF pages, a blocking hook, no server |
| `metalmoe_image --selftest` | step times vs the reference formula, sizes, soft edges of a mask, a PNG with its mark and seed, no model |
| `make check-app` | the Mac app: engine log, sessions' events, the picture program's protocol, the brush, git changes, the palette, downloads, settings files, photo edits and formats, documents in every format; no window, no model |
| `gpu_bench model [n]` | decode speed and GPU time per token |
| `split_bench model file` | decode attention split-K settings at long context |
| `tok_test model [files]` | tokenizer vs llama.cpp (llama.cpp) |
| `ink2_logits_test model [prompt]` | Inkling 2: tokens vs `llama_tokenize`, CPU path vs llama.cpp per position; `INK2_GPU=1`: Metal path on a 2610-token prompt, one block call then 8 decode steps (llama.cpp) |
| `ink2_gpu_test model [n]` | Inkling 2: Metal vs CPU path, prompt block then n decode steps; `bench`: GPU only, 2048-token prefill and 64 decode steps; `attn`: one 3001-token prefill vs 3000 + a decode step (prefill and decode attention kernels, rel err under 1e-3); `snap`: snapshot restores (after the SWA ring wrapped, after another sequence, through a file) give bit-identical logits |
| `glim_logits_test model [prompt]` | Muse Glimmer: tokens vs `llama_tokenize`, Metal logits vs llama.cpp on a prompt longer than the sliding window (one block call, then 8 decode steps), and a snapshot restore gives bit-identical logits; `GLIM_CHUNK=k`: in calls of k tokens; `bench`: ours alone, `GLIM_BENCH_N` (2048) tokens then 32 decode steps; `spec`: greedy n-gram drafts vs plain decoding, same tokens and speed (llama.cpp) |
| `mi5_logits_test model [prompt]` | Mistral 5: tokens vs `llama_tokenize`, Metal logits vs llama.cpp (one block call, then 8 decode steps), and a snapshot restore gives bit-identical logits. `MI5_REF=file` keeps llama.cpp's logits for the next run, `MI5_CHUNK=k`: in calls of k tokens, `MI5_LINES=n`: prompt length; `MI5_MTP=file`: with this MTP head, also speculative vs plain decoding (the same tokens at temperatures 0, 1 and 30); `bench`: ours alone. Needs a llama.cpp that knows `nemochonk` (see Mistral 5). [tests/gen_mi5_tiny.py](tests/gen_mi5_tiny.py) writes small random models with the shapes of Nano and Flash, and MTP heads for them; compare those with `MI5_REF_GPU=1` |
| `vit_test model mmproj image...` | Mistral 5, Inkling 2, Muse Glimmer: each image's size and embeddings vs mtmd on the same pixels, then the logits after a prompt with the first one, evaluated whole and in two parts cut inside the image; `EMBD=1`: the embeddings only (llama.cpp, one that knows the model and its projector) |
| `ink2_dspark_test model mtp [gpu] [n] [prompt]` | Inkling 2 DSpark drafter: CPU, drafts against greedy decoding (accepted per depth); `gpu`: speculative vs plain decoding, the same tokens, tokens per step, speed |
| `logits_test model [prompt]` | CPU path vs llama.cpp per position; `METALMOE_GPU=1`: Metal path (llama.cpp) |
| `ref_prefill_test model file` | blocked prefill vs llama.cpp batched, last-token logits (llama.cpp) |
| `vision_test model mmproj image [prompt]` | image embeddings vs mtmd on the same pixels, then the logits after a prompt with the image (llama.cpp); a prompt without `<__media__>` gives the text-only baseline. Embeddings corr 0.99999 (worst cell 0.9989). The logits after a picture are chaotic: noise of 1e-4 of its rows moves their correlation between 0.80 and 0.98 |

Environment variables:

| variable | effect |
|---|---|
| `METALMOE_PROF=1` | splits each block at stage boundaries and prints GPU time per stage (slower; for relative numbers) |
| `METALMOE_MM=simd` | prefill matmuls on simdgroup tiles instead of the tensor units |
| `METALMOE_FA_DENSE=1` | prefill attention always walks every key with the QSA mask |
| `METALMOE_GPU=1` | `logits_test` checks the Metal path |
| `INK2_GPU=1` | `ink2_logits_test` checks the Inkling Metal path; `INK2_CHUNK=k`: in calls of k tokens, compared after each |
| `INK2_BENCH_N=n` | `ink2_gpu_test bench` prefills n tokens (2048) before its 64 decode steps |
| `INK2_DRAFT=n` | DSpark drafts at every speculative step (1-7) instead of the number that pays (0-3) |
| `REF_CPU=1` | `logits_test` runs llama.cpp on the CPU; `vision_test` and `vit_test` its image encoder (rounded activations there: further from ours than its Metal one) |
| `REF_EMB=1` | `vision_test` feeds llama.cpp's image rows to our language model, to separate the encoder from the M-RoPE path |
| `METALMOE_IMG_MAX_TOKENS=n` | cells per image at most. Qwen4: 1024 (llama.cpp allows 4096; at 1024 the model copied 12 rows out of 12 from a full screen). Inkling 2 and Muse Glimmer: 2048 (Glimmer was trained up to 4096). Mistral 5: fixed by its picture size |
| `SPEC_DIFF=1` | `spec_test` prints the per-row logit difference between verify rows and plain decode |
| `SPEC_TEMP=t` | `spec_test` samples at temperature t (seed 1, min-p 0.05) on both paths; `SPEC_TOPK` (20) and `SPEC_TOPP` (0.95) set top-k and top-p |
| `METALMOE_EXPERT_CACHE_GB=n` | keep the routed experts in an n GB cache instead of wiring all 18.1 GB (see Expert cache); `auto`: sized at load to the memory left (GPU working set and reclaimable pages, less 6 GB; Qwen4: 12 GB at most); needs gate, up and down of the same size (not Q5_K_M's q6_K down). Mistral 5 always uses the cache, `auto` when not set |
| `METALMOE_SHADOW=file` | with the cache: run cache misses on a low-bit copy of the experts instead of waiting for the disk (see Shadow experts); `self` for the test |
| `METALMOE_ABLATE=file` | apply a directional-ablation edit to the block outputs: Qwen4 `edit.safetensors` (see Uncensored edit), Inkling 2 via `tools/ink2_edit.py` (see Inkling 2) |
| `METALMOE_LOOP=a:b:n` | Qwen4 as a looped transformer: blocks a..b run n times in all (shared weights, own caches and states, no PLE on repeats; 63 visits at most). Experimental, the model was not trained so: perplexity over 1024 tokens rose 0.3-3% for 4..7, 8..11, 4..11 and 2..13 twice, and decoding slowed 10-40% |
| `METALMOE_KV=q8` | K/V cache in q8_0 instead of half (disk snapshots of the other format are refused) |
| `METALMOE_DRAFTS_ALL=1` | Mistral 5: every MTP draft is verified, however unsure, with no pauses (for the tests) |
| `METALMOE_NO_NGRAM=1` | no n-gram drafts: Qwen4 speculative steps use only the MTP draft, Muse Glimmer decodes one token per step |

## Known limits

- **Router near ties**: two experts can have router probabilities within ~1e-6. Different but valid f32 summation
  orders (CPU, GPU, llama.cpp) then pick different experts, and the logits drift for the rest of the sequence. Both
  paths record, per position, the smallest router margin and a signature of the experts chosen
  (`metalmoe_router_margin`, `metalmoe_gpu_router_margin`). `gpu_test`, `qsa_test` and `prefill_test` find the first
  position where the routes differ: later differences are reported, not failed, and a split where the margin is not
  below `METALMOE_ROUTER_TIE` fails as a bug. `logits_test` cannot see llama.cpp's routes, so any near tie on our side
  excuses the positions after it, and near ties are common (about one position in ten).
- **MTP**: with the MTP layer loaded, every plain decode step also runs the pending MTP entry (about 2 ms), so drafts
  stay good after mixing plain and speculative steps. One MTP draft per step: a second draft measured slower, since the
  verify block grows while acceptance drops.
- **GPU errors**: after a failed command buffer, `metalmoe_eval_gpu` and `metalmoe_spec_next` rebuild the state by
  replaying the token history (one prefill of everything so far) and retry once. A second failure returns NULL (or
  -1) with the state reset to empty.
- **Memory**: the weights (20 GB, mapped from the file) and the server's own 4-5 GB (K/V for 65k positions, scratch,
  snapshots; about 2 GB more at 131k) do not fit next to an editor, a browser and Docker in 36 GB: macOS then evicts weight pages and reads
  them back, and one token can take seconds (measured: 33 s of prefill for 1 token, 0.6-4 tok/s decode, at 15 GB of
  swap). Lower `-c`, `METALMOE_EXPERT_CACHE_GB` or fewer open apps help; the code cannot.
- **Claude Code**: its quality as a coding agent is that of Qwen4-35B-A3B at Q4_K_M, below Claude. The server already
  uses what costs no memory: thinking on by default and Qwen's sampling settings. Q5_K_M or Q6_K files run (q5_K and
  q6_K kernels) but take 5-9 GB more RAM, which this 36 GB machine does not have to spare; Q3_K files take about 4 GB
  less, at lower quality. Requests run side by side only across worker processes (`-n`), not batched in one
  forward pass: each worker costs its own K/V and scratch, and at this machine's swap (36 of 38 GB used) two workers
  paged so hard that the GPU reset command buffers (`kIOGPUCommandBufferCallbackErrorInnocentVictim`) and a request
  failed. Top-p looks at the 1024 most likely tokens at most.
- **PDF files**: the text comes in the order PDFKit gives it, with the values of a form's fields and the notes at the
  end of the page; the layout of tables and drawings is only in the pictures, so in documents of up to 5 pages or when
  few pages are read. There is no OCR: the model reads a scan from its picture. Claude Code itself reads chosen pages of
  a PDF (`pages`) with `pdftoppm`, which it needs installed (`brew install poppler`).
- **Images**: `url` sources are not fetched. Every request decodes all the conversation's pictures again, also those in
  the prompt cache (10 ms for a screenshot of a user interface, 0.2 s for a 9 MB PNG). Only the GPU path takes images;
  the CPU reference has plain rope. The MTP layer drafts after an image cell from the image_pad
  embedding, not the image row (fewer accepted drafts there, never different tokens). A GPU-failure replay after a
  snapshot restored from another conversation (or from disk) no longer has that conversation's pictures and replays
  their cells as text.
- **Web search**: results are SearXNG's title, URL and snippet (the pages are not read); the settings enable bing,
  brave, duckduckgo, mojeek, startpage and wikipedia, of which bing, brave and duckduckgo answered here (qwant,
  yahoo and Google CSE failed TLS checks from the container). Queries leave the machine through those engines.
- **GGUF input**: the parser checks every size, offset, type and shape against the file and the hyperparameters
  against the kernels' limits. Weights themselves are not checked: NaNs in a tensor give NaN logits.
- **Expert cache**: a miss stalls the GPU for one disk read per layer that has one (in decode with `METALMOE_SHADOW`, it
  runs on the low-bit copy instead). The prefetch guesses the next
  layer's experts with one layer of lead, too short to hide a read in decode. The MTP layer's experts stay wired.
- **Uncensored edit**: `METALMOE_ABLATE` takes only edits of the form OpenUncensored publishes (rank up to 8, one basis
  per layer for all its residual writers). The MTP layer is not edited, as in that model. The safetensors parser has
  no test of its own; a file it rejects stops the load.
- **CPU reference** runs the QSA indexer, but with f32 KV and serial sums: about 0.4 s per token, so long-context
  checks use the GPU paths against each other (`ctx_test`, `decode_long`, `sparse_cmp`).
