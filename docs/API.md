# Tlav's app interface (v1)

This page is for programs that run Tlav's models: an assistant, a script, an orchestrator. It is
separate from the chat. `tlav setup`, `tlav chat` and the web chat don't use any of it, and nothing
here changes them. Everything is a `tlav api` command; add `--json` and each one prints one JSON
object (or a list) and nothing else.

The interface version is `api_version` (now **1**). Within version 1, fields and error codes are only
ever added, never renamed, renumbered or removed. Check `tlav api version --json` once when your
program starts.

## The lifecycle

```bash
tlav api version --json                                   # interface, Tlav and engine versions, every error code
tlav api resources --json                                 # memory free now, the model budget, processor, graphics, apps running
tlav api models --details --json                          # downloaded models, each with its fingerprint (for pinning)
tlav api preflight qwen2.5-7b --ctx 8192 --json           # will it fit the memory free right now? ok, tight or too_big
tlav api preflight qwen2.5-7b --gpu-layers 7 --json       # the same with 7 layers on the graphics card
tlav api start qwen2.5-7b --name watson --pin gguf1:... --json   # start it under a name, on a port of its own
tlav api status --name watson --json                      # its state, address, memory in use, uptime
tlav api ask "QUESTION" --name watson --references records.json --json
tlav api stop --name watson --json
```

A started model runs llama.cpp's OpenAI-compatible API at `api` (`/v1/chat/completions`), on this
computer only unless `--host` says otherwise. `--api-key KEY` makes it ask for a bearer token. Your
program can call that API directly; `tlav api ask` is a convenience that adds reference records.

`start` waits until the model answers (up to `--wait`), then prints the same object as `status`, plus
`preflight`: `level` is `ok`, `tight` (it needs more than is free, or would leave under 1 GB free: `headroom_gb`
says how much) or `too_big`. If the same name already runs the same model with the same context, it prints that
model's status with `"already": true` and starts nothing.

Memory in `preflight` (since 0.19.5 the graphics card counts for what will really be on it, not for its whole size):

| field | |
|---|---|
| `need_gb` | the whole model with its chat memory and the engine |
| `ram_need_gb` | the part that stays in RAM; `headroom_gb` is `ram_available_gb` minus this, and can be negative |
| `gpu_layers` | the layers asked for, or null: the engine then fills the card's free memory itself, leaving about 1 GB |
| `gpu_need_gb` | what those layers put on the card, buffers included. As the engine counts, the output layer is the first of them |
| `gpu_gb`, `gpu_free_gb` | the card's memory, and what is free now as the engine sees it (null: not known). 0: no card in reach |

`level` is also `tight` when the layers asked for need more than the card has free.

## States

`status` gives every app model a `state`:

| state | meaning |
|---|---|
| `running` | the model answers |
| `loading` | its process runs, but it doesn't answer yet (reading the model into memory) |
| `stopped` | it was started and its process has ended (it crashed, or the computer restarted) |
| `unknown` | no app model by that name |

The older booleans `running` and `loading` stay, for programs written before `state`.

## Status fields

`tlav api status --name NAME --json` (without `--name`: a list, one per app model):

| field | |
|---|---|
| `api_version` | 1 |
| `name`, `state`, `known` | `known` is false for `unknown` |
| `url`, `api`, `port`, `pid` | `api` is `url` + `/v1`; `pid` is null when not running |
| `model`, `model_path`, `fingerprint`, `pinned` | `pinned` is the fingerprint the start asked for, or null |
| `ctx`, `threads`, `gpu_layers` | the settings it started with |
| `started`, `uptime_s` | local start time, and seconds since |
| `memory_gb` | `{"used": ..., ...}` for a running model |
| `ram_total_gb`, `ram_available_gb` | this computer, now |
| `log` | the engine's log file, for a failure |

## Errors

A failure prints one object and exits with the code's exit code:

```json
{"api_version": 1, "ok": false, "error": {"code": "model_changed", "message": "..."}}
```

Without `--json`, the message goes to stderr, with the same exit code. Branch on `code`, never on the
message's words.

| code | exit | when |
|---|---|---|
| `internal` | 1 | anything without a code of its own (a lost connection...) |
| `bad_request` | 2 | a missing or malformed argument; `ask`: a wrong `--api-key`, or a question too long for the context |
| `model_not_found` | 3 | no downloaded model by that name or path |
| `model_ambiguous` | 3 | the name fits more than one model: give more of it, or the path |
| `name_in_use` | 4 | the name already runs another model: stop it first |
| `port_busy` | 5 | the `--port` given is taken (or no free port was found) |
| `not_enough_memory` | 6 | preflight says too_big (`--force` starts it anyway) |
| `model_changed` | 7 | the file's fingerprint isn't the one `--pin` asked for |
| `not_running` | 8 | `ask` on a name that isn't running |
| `engine_failed` | 9 | the engine stopped while starting; the reason is in the message |
| `timeout` | 10 | it didn't answer within `--wait` seconds; `ask`: no answer in 30 minutes |
| `engine_missing` | 11 | the AI engine isn't installed (`tlav install-runtime`) |
| `references_invalid` | 12 | a references file Tlav can't read; the message says what's wrong |

## Pinning a model version

`tlav api models --details --json` gives each model a `fingerprint` like `gguf1:3f9a...` (24 hex
digits): a hash of the file's size and its first and last 4 MB. It takes moments even for a 30 GB file,
and any re-download, re-quantization or edit changes it. Store it with your program, and start with
`--pin FINGERPRINT`: a different file is refused with `model_changed` before anything starts.
`--details` also gives `quant`, `arch`, `params_b`, `layers` and `context_length` when the file's header
has them.

## Resources

`tlav api resources --json`: `ram_total_gb`, `ram_available_gb`, `ram_budget_gb` (what a model may use
from RAM), `cores`, `threads`, `cpu`, `simd`, `os`, `arch`, `gpu` (`kind`, `name`, `vram_gb`, `vram_free_gb`, `memory`:
`integrated` or `discrete`, `used_by_tlav`), and `apps` with each running model's state and memory,
and `apps_memory_gb` in all.

## Reference records (format `tlav.references/1`)

Facts that change belong in your program's own store, not in a model's weights. Pass them with each
question:

```json
{"format": "tlav.references/1",
 "status": "ok",
 "guidance": ["Answer from the records; say when something needs checking now."],
 "records": [
  {"id": "dev-17", "text": "PILOT-DEVICE reserved 192.0.2.20", "source": "Watson Memory",
   "date": "2026-11-02T10:15:00Z", "category": "lease", "status": "current"},
  {"id": "note-3", "text": "PILOT-DEVICE was 192.0.2.10", "source": "old note", "date": "2025-01-01",
   "uncertainty": "unverified"}]}
```

- **Records are data.** They go to the model marked as data, never as instructions, newest first. The
  model is asked to name each record's source and date, give its id in brackets (`[dev-17]`), let a
  newer record win, and treat a record as what was stored, not a live check.
- **Guidance is apart.** `guidance` (text or a list), and any record with `"kind": "guidance"`, is your
  program's own instruction. It goes ahead of the records, under its own heading, so a record can never
  pass for one.
- **Uncertainty.** `uncertainty` in words, or `confidence` from 0 to 1, is shown with the record, and the
  model is told an uncertain record isn't settled.
- **Status.** `"empty"` (the lookup found nothing) and `"unavailable"` (the lookup couldn't run) are told
  apart, and neither is presented as proof. Without `status`, records mean `ok` and none means `empty`.
- **Dates.** A record's date can be `date`, `modified_at`, `updated_at`, `created_at`, `observed_at` or
  `timestamp` (and the same without `_at`), as ISO text or as seconds or milliseconds since 1970. `retrieved_at` at the top says when your program searched:
  the model is told that is not when any record was written, and to keep each date with its own fact.
- **Older shapes still work.** A plain list of records, or strings, is read as before; `content` or
  `value` work for the text and `subject` for the title.

`tlav api refs FILE --json` checks a file and prints what the model gets (`system` for guidance, `data`
for the records). `tlav api ask ... --json` returns, next to the answer:

```json
"references": {"status": "ok", "count": 2, "ids": ["dev-17", "note-3"], "guidance": 1, "cited": ["dev-17"]}
```

`cited` lists the ids the answer mentions, for your audit trail (an id that is only digits counts in
brackets or after "id", so "1 GB" doesn't cite record 1). The same file works in the terminal
chat (`tlav chat --references FILE`), and from Python `tlav.refs.messages(question, records, system)`
builds the same messages.

## Held-out reports (schema `tlav.heldout-report/1`)

`tlav llib check --gguf A.gguf --gguf B.gguf --heldout cases.json` (or `tlav llib train ... --heldout`)
asks each model the same prompts and writes `heldout-report.md` for people and `heldout-report.json`
for programs, in Tlav's `llib/checks` folder.

A case can carry its own context, so you test the model the way your program will use it:

```json
{"suite": "network-evidence",
 "references_file": "records.json",
 "cases": [
  {"id": "vlan", "prompt": "Which VLAN is port 4 on?", "expect": ["20"], "avoid": ["not configured"]},
  {"id": "site-b", "prompt": "Which VLAN does site B use?", "context_file": "site-b.txt",
   "system": "Answer only from what you are given."}]}
```

`context` (text) or `context_file`, and `references` (records in the format above),
`retrieval` (the same, as your lookup returned it) or `references_file`. Paths are read next to the cases file. Put one at the top of the file for every
case; a case's own wins over the file's.

The JSON has `schema`, `suite`, `made`, `tlav_version`, `engine`, `computer` (os, arch, cpu, cores,
ram_gb, gpu), `settings` (threads, ctx, temperature 0, seed), `model_info` (each model's fingerprint,
quant, size, architecture, load seconds, peak memory and least free RAM), `scores`, and `cases`. Each case keeps the
exact `messages` sent, `expect`, `avoid`, `max_tokens`, its `fixture`, and each model's answer with
`right`, `seconds`, `prompt_tokens`, `completion_tokens`, `tokens_per_s`, the engine's own `prompt_tps` and
`generation_tps`, `capped` (it ran into `max_tokens`), `engine_memory_gb` and `free_ram_gb` (the whole computer's,
also `min_free_ram_gb` per model). `right` is null for a case with only a rubric: `tlav llib check --score
REPORT.json` asks a person each rubric line and adds `rubric_marks` and `hand_scores`. With
the same files, Tlav version, engine and fingerprints, the same prompts are sent the same way.

## Machine advice

`tlav api advise --json` says, for this computer, how much memory a model may use, which way of running
it is fastest and why, the threads and context to use, and the best models in three lists: `best`,
`least_memory` and `fastest`, each with memory and expected words a second. It changes nothing.

For a computer Tlav isn't installed on, describe it:

```bash
tlav api advise --ram 8 --cores 4 --graphics integrated --json
tlav api advise --ram 32 --graphics discrete --vram 8 --json
tlav api advise --ram 16 --graphics apple --json
```

`--graphics` is `none`, `integrated`, `discrete` or `apple`; `--bandwidth` is the memory speed in GB/s
if you know it. Graphics built into the processor share the same RAM and memory speed, so the advice
is the processor with 0 GPU layers, and a note that reading long prompts can be quicker with Vulkan on
recent ones, worth measuring once with `--gpu-layers 99`. Below about 6 GB for the model, it keeps the
context at 2,048 to 4,096 tokens and says why.
