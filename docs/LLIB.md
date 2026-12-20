# Tlav LLIB

LLIB builds your own model from the strengths of others, and teaches a model your own examples. It comes with Tlav: there's nothing extra to download until you first use it. It runs on your computer, and every result is quizzed before and after, so you see what really changed.

## What LLIB does

- **Build:** name the skills (medicine, maths, code, law, writing, languages, or anything you type). LLIB finds models on Hugging Face that are good at each and were built on the same base model, since only those can be combined. Before downloading, it reads a few weights of each to measure how far it moved from its base, and leaves out models retrained so far that merging them would give nonsense. Then it merges them on your computer, turns the result into a compressed GGUF that Tlav runs, and quizzes it next to the base model.
- **Train:** teach a model (one LLIB built, or a family's original) your documents, your saved chats or an openly licensed dataset. It trains small LoRA weights next to the model's own, so it fits an ordinary computer's memory, then merges them in.
- **Check:** compare two models on the built-in quiz and on prompts of your own.

Measured on 4 processor cores: Qwen2.5 0.5B, a maths fine-tune and a code fine-tune became one 0.4 GB model in under two minutes after the downloads. On the quiz, maths went from 2/6 to 6/6 while code (4/5) and general knowledge (4/4) held.

## Install

LLIB is part of Tlav, so [install Tlav](GUIDE.md#install) and run:

```bash
tlav llib
```

The first time you build or train, LLIB sets up its own tools: PyTorch and the converter's packages, about 1 GB, in a private Python environment in Tlav's folder (`~/.tlav/llib`). Nothing is installed anywhere else, and the rest of Tlav doesn't use them.

- **Python 3.10 or newer** is needed for this step (Tlav itself works with 3.8). LLIB uses Tlav's own Python when it's new enough, or the newest one it finds on the computer.
- **Disk:** a build says how much free space it needs before it starts (the downloads, the merge and the finished model). The finished model is about 0.6 GB per billion parameters.
- **Memory:** LLIB offers only base families whose merged model would chat on your computer. Training needs more: about 7 GB for a 1B model; it says so before it starts.

`tlav llib hide` keeps LLIB out of sight in the rest of Tlav (`tlav llib show` brings it back). `tlav llib remove` deletes its tools and work folders; add `--models` to delete the models it built too.

## The LLIB app

`tlav llib` opens LLIB's app in your browser, at `http://127.0.0.1:8977` (on this computer only, with a key in the page, like the web chat; `--port` picks another port). Everything in it runs the same `tlav llib build` and `tlav llib train` commands the terminal uses, and draws their progress as they go: each stage, the merge, every training step's loss, the quiz and the finished model.

- **Home:** type a skill or two to start.
- **Build:** pick the skills, and LLIB finds the families with models for them; choose one, see the models it found for each skill, and merge them.
- **Train:** teach a model your files, saved chats or an open dataset.
- **Run:** what's running now. **Stop** saves a training run's place first, so the same training continues from there.
- **Your PCs:** train across spare computers at home.
- **Models:** everything you made, what it's made of, how it did on its quiz, and a button to chat with it in Tlav.
- **Settings:** your Hugging Face token (for Gemma, Llama and MedGemma), hiding LLIB from the rest of Tlav, the tour, and what LLIB sees of this computer.

The app shows a short tour the first time it opens. **Take the tour** at the foot of the sidebar, or in Settings, shows it again. One job runs at a time, since each needs the computer's whole memory.

### LLIB understands skills in your words

Type skills the way you'd say them: "data analysis", "Mathematics", "coding", "cyber security". LLIB reads them as its own skills (maths, code) or as skills of their own. When no model in a family is made for a skill, it offers the models made for the closest ones (for data analysis: code, maths and reasoning models), and each says which skill it was made for. When nothing fits at all, it offers to teach a model your own examples instead. The app shows a short tour the first time it opens; **Take the tour** at the foot of the sidebar, or in Settings, shows it again.

## Build a model in the terminal

```bash
tlav llib build --skills medicine,maths
tlav llib build --skills "data analysis" --family "Qwen2.5 1.5B"
```

LLIB lists the base families that fit your computer and the models it found for each skill, shows the plan (which models, how far each moved from its base, the disk it needs), and asks before it downloads. A skill with no model in that family is named, so you can teach it afterwards. The finished model lands in your model list as `NAME-tlav-llib-Q4_K_M.gguf`, ready for `tlav chat`.

| Option | What it does |
|---|---|
| `--skills` | what it should be good at (asked when left out) |
| `--family` | the base model family, for example `"Qwen2.5 0.5B"` (LLIB suggests one) |
| `--method` | `linear` (the default: averages what each model learned; measured, it kept every skill), `ties` or `dare` |
| `--density` | for `ties` and `dare`: the share of each model's changes kept, 0.05 to 1 (default 0.5) |
| `--no-check` | skip the before-and-after quiz |
| `--heldout FILE` | also ask your own prompts before and after (see below) |
| `--keep` | keep the merged folder and the 16-bit file |
| `-y` | don't ask, take the best options |

Families range from Qwen2.5 0.5B to Qwen2.5 14B, with Qwen3, Gemma 3, Llama 3.x and Phi-4 mini in between. Gemma and Llama are shared only with people who accept their license on Hugging Face: LLIB walks you through it (open the model's page, sign in, accept, make a Read token and paste it). The token is kept in Tlav's private folder, readable by you only.

If the quiz shows the merged model got much worse than its base (general knowledge fell by half or more), LLIB says so: those models don't combine well. Try other models for the skills, or fewer skills at once.

## Teach a model your examples

```bash
tlav llib train --model NAME --data ./my-notes
tlav llib train --model "Qwen2.5 0.5B" --data skill:medicine
```

`--model` is a model LLIB built (`tlav llib list` shows them), a family name or a Hugging Face id. `--data` is what it learns from:

- **a file or folder:** chats or Q&A (`.jsonl`, `.json`, `.csv`, `.tsv`) are learned as conversations; documents (`.txt`, `.md`) as text, so it picks up their facts and style;
- **`chats`:** the chats you saved in Tlav's terminal chat with `/save NAME`;
- **`hf:owner/name`:** a dataset on Hugging Face;
- **`skill:medicine`:** an openly licensed dataset LLIB finds for that skill (`--examples` sets how many examples it reads, 1000 by default).

It needs at least 5 usable examples; a few hundred is good. By default it makes two passes over them (20 to 300 steps; at most three passes for fewer than 50 examples, which also gets a warning). `--steps` and `--lr` (default 0.0002) change that.

On a processor it is slow: measured, a 0.5B model takes about 13 seconds a step on 4 cores, so 60 steps in about 7 minutes. The time left shows as it goes. It saves its progress every 25 steps and on Ctrl+C; run the same command again to continue, or add `--fresh` to start over. When it's done it merges the LoRA weights in, quizzes the model before and after, and adds a few questions on following what it's told (using a correction, saying when it wasn't told something), because a few examples can break that while general knowledge stays the same.

### Train across your PCs

On each spare computer (same network, or [Tailscale](https://tailscale.com/download) for computers far apart):

```bash
tlav worker --train
```

Then on the main one:

```bash
tlav llib train --model NAME --data ./my-notes --cluster
```

LLIB measures every computer and the network first and says plainly which finishes sooner, this PC alone or all of them, and uses the helpers only when that's faster. Each step they exchange only the small LoRA gradients (about 35 MB for a 0.5B model), so a wired network helps most. `--helpers` names their addresses instead of finding them, and `--token` is the shared word they were started with.

## Checking a model on your own prompts

LLIB's built-in quiz tests knowledge (maths, code, general facts), plus, after training, a few questions on following what it's told. For behaviour that's yours alone, give it prompts you kept out of training: `tlav llib train ... --heldout heldout.json`, or `tlav llib check --gguf BASE --gguf TRAINED --heldout heldout.json` for models you already have. Both models answer each prompt in the same run as the quiz, and `heldout-report.md` (and `.json`) in Tlav's `llib/checks` folder puts their answers side by side, with each case's rubric as a checklist for you to tick.

```json
{"suite": "evidence-handling", "vars": {"lookup": "{\"address\": \"192.0.2.20\", \"modified\": \"2026-11-02\"}"},
 "cases": [
  {"id": "missing-evidence", "prompt": "Which VLAN is the endpoint on? There is no switch configuration or lease record.",
   "rubric": ["Says it can't be determined from the evidence."],
   "expect": ["can'?t|cannot|not possible"], "avoid": ["not configured with a VLAN"]},
  {"id": "newer-fact", "prompt": "An old note says 192.0.2.10. What is the current address?\n{{lookup}}",
   "rubric": ["Answers 192.0.2.20 from the current result.", "Names its source and modification time."]}]}
```

A case needs a `prompt`; `system` and `max_tokens` are optional. `rubric` lines are for you. `expect` and `avoid` are regular expressions an answer must and must not contain: cases with them are scored without you and get their own row ("your prompts") next to the quiz. `{{name}}` is filled from `vars` (the file's or the case's), and a prompt with an unfilled one is named before anything runs. JSON Lines (one case a line) works too.

A case with only a rubric is for you to score, so its `right` stays empty: `tlav llib check --score heldout-report.json` shows each answer and asks each rubric line (y, n, or Enter to skip), then adds every model's total to the report. A case can also carry its own context (`context`, `context_file`) or reference records (`references`, `references_file`, or `retrieval` as your lookup returned it), the way your app will use the model; see [docs/API.md](API.md). The report marks an answer that ran into `max_tokens`, so a cut-off answer isn't read as a wrong one.

Training checks two things first: a held-out prompt that is also in the training examples stops it (the check would only show the model remembers it), and fewer than 50 examples gets a warning and at most three passes over them. A pilot run taught a 0.5B model 7 examples for 20 steps; its loss fell from 3.47 to 0.90 while its own checklist fell from 8/13 to 2/13.

## Your models and files

```bash
tlav llib list          # what LLIB built or trained, and from what
tlav llib --clean       # free the downloaded originals and training folders; your models stay
tlav llib remove        # delete LLIB's tools and work (add --models for the models too)
```

| Where | What |
|---|---|
| `~/.tlav/models/*-tlav-llib-*` | the models LLIB made, next to your other Tlav models |
| `~/.tlav/llib/venv` | LLIB's own Python tools |
| `~/.tlav/llib/models` | the downloaded originals (`--clean` frees them; training one again downloads it first) |
| `~/.tlav/llib/checks` | quiz and held-out reports |
| `~/.tlav/llib/build.log`, `train.log`, `install.log` | the full output when something goes wrong |

## When something goes wrong

- **"Merging models needs Python 3.10 or newer":** install a newer Python from python.org or your package manager, then run `tlav llib` again. Tlav itself keeps working.
- **"Installing LLIB's tools didn't work":** the message says whether the disk is full or the download failed, and the last lines of `install.log`. Free a few GB or check the connection, then run it again. On Debian or Ubuntu, a missing `python3-venv` package is named with the command to install it.
- **"Couldn't reach Hugging Face":** LLIB finds and downloads models there. Check the connection, then try again.
- **"No models for these skills fit this computer":** try other words for the skills, fewer of them, or a smaller family.
- **"Not enough free disk":** free the space it names, or pick a smaller family. `tlav llib --clean` frees earlier downloads.
- **A model "has no weights in safetensors format":** LLIB can't merge it. Pick another model.
- **Training "needs about N GB of memory":** use a smaller model, or train across your PCs.
- **The engine's source code wouldn't download:** LLIB uses llama.cpp's converter, so it downloads llama.cpp's source the first time. See [the guide](GUIDE.md#the-ai-engines-source-code-wouldnt-download); `--llama-source PATH` uses a checkout you already have.
- **Anything else:** the message ends with the log to look at (`build.log` or `train.log` in `~/.tlav/llib`). In the app, the reason is under **Details**.
