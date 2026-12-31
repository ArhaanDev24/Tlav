<p align="center">
  <img src="docs/media/banner.svg" alt="Tlav. Old PCs. New minds." width="100%">
</p>

<p align="center">
  <b>Your old computer can run a private AI.</b><br>
  Tlav installs the AI engine (llama.cpp), picks the best model your computer can handle, shrinks it to fit and runs it for you. One command, then chat offline.
</p>

<p align="center">
  <a href="https://www.tlav.online/"><img src="https://img.shields.io/badge/website-tlav.online-f26b3a?style=flat-square" alt="Website: tlav.online"></a>
  <a href="https://github.com/ArhaanDev24/Tlav/actions/workflows/ci.yml"><img src="https://github.com/ArhaanDev24/Tlav/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.8%2B-264530?style=flat-square&logo=python&logoColor=white" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/macOS%20%C2%B7%20Linux%20%C2%B7%20Windows-264530?style=flat-square" alt="macOS, Linux, Windows">
  <img src="https://img.shields.io/badge/runs-100%25%20offline-f26b3a?style=flat-square" alt="Runs 100% offline">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-264530?style=flat-square" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#install"><img src="docs/media/nav/install.svg" alt="Install" height="40"></a>
  <a href="#see-it-work"><img src="docs/media/nav/see.svg" alt="See it work" height="40"></a>
  <a href="#chat"><img src="docs/media/nav/chat.svg" alt="Chat" height="40"></a>
  <a href="#how-it-picks"><img src="docs/media/nav/picks.svg" alt="How it picks" height="40"></a>
  <a href="#cluster"><img src="docs/media/nav/cluster.svg" alt="Cluster" height="40"></a>
  <a href="#fresh-tricks"><img src="docs/media/nav/tricks.svg" alt="New tricks" height="40"></a>
  <a href="#commands"><img src="docs/media/nav/commands.svg" alt="Commands" height="40"></a>
  <a href="docs/GUIDE.md"><img src="docs/media/nav/guide.svg" alt="Full guide" height="40"></a>
</p>

<br>

<p align="center">
  <img src="docs/media/setup.gif" alt="A real tlav run: it measures the computer, picks Qwen3.5 9B, runs a speed test and asks where to chat" width="860">
  <br><sub>A real run on a 16 GB, 4-core PC. Only the one-minute speed test is sped up.</sub>
</p>

<table>
  <tr>
    <td width="33%" valign="top"><img src="docs/media/icons/detect.svg" width="40" alt=""><br><b>Knows your PC</b><br><sub>RAM, CPU, disk and real memory speed.</sub></td>
    <td width="33%" valign="top"><img src="docs/media/icons/find.svg" width="40" alt=""><br><b>Finds the best model</b><br><sub>50+ models, checked against the real files.</sub></td>
    <td width="33%" valign="top"><img src="docs/media/icons/shrink.svg" width="40" alt=""><br><b>Shrinks it to fit</b><br><sub>Near-lossless, and quality-checked.</sub></td>
  </tr>
  <tr>
    <td valign="top"><img src="docs/media/icons/speed.svg" width="40" alt=""><br><b>Makes it faster</b><br><sub>Same answers, more words per second.</sub></td>
    <td valign="top"><img src="docs/media/icons/chat.svg" width="40" alt=""><br><b>Opens a chat</b><br><sub>In your terminal or your browser.</sub></td>
    <td valign="top"><img src="docs/media/icons/cluster.svg" width="40" alt=""><br><b>Pools old PCs</b><br><sub>Several computers, one bigger model.</sub></td>
  </tr>
</table>

## Fresh tricks

<table>
  <tr>
    <td width="33%" valign="top"><img src="docs/media/icons/purpose.svg" width="40" alt=""><br><b>Asks what you need</b><br><sub>Everyday chat, fast answers, deep thinking or coding. The pick follows your answer.</sub></td>
    <td width="33%" valign="top"><img src="docs/media/icons/gpu.svg" width="40" alt=""><br><b>Uses your graphics card</b><br><sub>Asks first, picks for the card's memory and shows how much of the model fits on it.</sub></td>
    <td width="33%" valign="top"><img src="docs/media/icons/boost.svg" width="40" alt=""><br><b>Built-in speed boost</b><br><sub>Qwen3.5 and 3.6 (7B and up) draft words ahead with their own layers: up to 75% faster on code, measured.</sub></td>
  </tr>
  <tr>
    <td valign="top"><img src="docs/media/icons/files.svg" width="40" alt=""><br><b>Reads your files</b><br><sub>PDF, Word, PowerPoint, text and code in the web chat. Long files are compressed to fit.</sub></td>
    <td valign="top"><img src="docs/media/icons/update.svg" width="40" alt=""><br><b>Updates itself</b><br><sub>Every time you open it. Your models and settings stay.</sub></td>
    <td valign="top"><img src="docs/media/icons/clean.svg" width="40" alt=""><br><b>Easy to clean up</b><br><sub><code>tlav remove</code> for models, <code>tlav uninstall</code> for everything.</sub></td>
  </tr>
  <tr>
    <td valign="top"><img src="docs/media/icons/make.svg" width="40" alt=""><br><b>Makes things too</b><br><sub>Pictures, short videos, speech, written-down recordings and songs, in your browser.</sub></td>
    <td valign="top"><img src="docs/media/icons/sees.svg" width="40" alt=""><br><b>Looks at your pictures</b><br><sub>Give the chat a photo or a screenshot and ask about it (Qwen3.5, Qwen3.6, Gemma 4).</sub></td>
    <td valign="top"><img src="docs/media/icons/chat.svg" width="40" alt=""><br><b>Files in the terminal</b><br><sub><code>/file notes.csv</code> or <code>/file photo.jpg</code>, then ask about it.</sub></td>
  </tr>
</table>

## Install

**macOS / Linux** (in Terminal)
```bash
curl -fsSL https://www.tlav.online/install.sh | bash
```

**Windows** (in PowerShell)
```powershell
irm https://www.tlav.online/install.ps1 | iex
```

**Have Node.js?** `npx tlav-ai` (or `npm i -g tlav-ai`) sets up the same thing.

Then just type `tlav`. You only need Python 3.8+, and on Windows the installer offers to install it for you.

<sub>The website counts how many times the install script is downloaded: just a number per day, nothing about you. Tlav itself never sends anything.</sub>

<details>
<summary><b>Check the install script before you run it</b></summary>

The checksums of both install scripts are in [SHA256SUMS](SHA256SUMS), kept on GitHub (a different server from the website). Download the script, check it, then run it.

macOS / Linux:
```bash
curl -fsSLo install.sh https://www.tlav.online/install.sh
curl -fsSL https://raw.githubusercontent.com/ArhaanDev24/Tlav/main/SHA256SUMS | grep ' install.sh$' | sha256sum -c -
bash install.sh
```
On a Mac, use `shasum -a 256 -c` in place of `sha256sum -c -`. It should say `install.sh: OK`.

Windows (PowerShell):
```powershell
iwr https://www.tlav.online/install.ps1 -OutFile install.ps1
$want = ((irm https://raw.githubusercontent.com/ArhaanDev24/Tlav/main/SHA256SUMS) -split "`n" | Select-String ' install.ps1$').Line.Split(' ')[0]
if ((Get-FileHash install.ps1).Hash -eq $want) { "OK"; Get-Content install.ps1 -Raw | iex } else { "Doesn't match: don't run it" }
```

If they don't match just after a Tlav update, wait five minutes (both servers keep a copy that long) and try again. If they still don't match, don't run it, and please [report it](SECURITY.md).

Every model Tlav downloads is checked against the checksum Hugging Face publishes for it, and AI engines against the one GitHub lists. A file that doesn't match is deleted, not used. `tlav verify` checks your downloaded models again at any time.
</details>

**Old or new, any 64-bit PC.** Tlav picks an AI engine that really starts on your computer (it checks), best first: a ready-made one for your system, one built for your processor, or the universal one ([llamafile](https://github.com/mozilla-ai/llamafile)), which needs nothing else.

| Computer | What Tlav uses |
|---|---|
| Windows 10 and 11, usually 8 too (Intel/AMD or ARM) | ready-made engine (a graphics card one when you choose to use the card) |
| Linux, recent (Ubuntu 22.04+ and the like; Intel/AMD or ARM, e.g. Raspberry Pi 4/5) | ready-made engine |
| Linux, older (e.g. Ubuntu 18.04/20.04, Debian 10/11) | built for your processor if a compiler is there, else the universal engine |
| Mac with Apple chip, or Intel Mac on macOS 13.3+ | ready-made engine |
| Intel Mac on macOS 10.12 to 13.2 (e.g. a 2011 or 2013 iMac) | Tlav's own ready-made engine for older Macs: no compiler, no Homebrew, joins a cluster |
| Intel Mac on OS X 10.11 | the universal engine: no compiler, no Homebrew |

On the universal engine, chat (including files and pictures) works; making pictures, videos, speech and music needs a newer system, and so does joining a cluster. Windows 7: use Python 3.8.10 (the last for Windows 7) and PowerShell 5.1; whether its engine starts depends on the PC, and Tlav says so plainly if it doesn't. 32-bit systems can't run AI models.

**No internet there?** `tlav pack FOLDER` on a computer with internet puts Tlav, the AI engine and your model in one folder; on the offline one, `python3 FOLDER/install.py` sets it all up. See [the guide](docs/GUIDE.md#a-computer-with-no-internet-airgapped).

Windows says **"An Application Control policy has blocked this file"**? That PC only runs signed programs (Smart App Control). Run the install command again: Tlav then starts through Python. If Windows blocks the AI engine too, Tlav tells you what to do; see [the guide](docs/GUIDE.md#windows-an-application-control-policy-has-blocked-this-file).

## See it work

<table>
  <tr>
    <td width="50%" valign="top"><b>Terminal chat</b><br><br><img src="docs/media/chat.gif" alt="Tlav terminal chat answering at 3.3 tokens per second" width="100%"></td>
    <td width="50%" valign="top"><b>Web chat</b><br><br><img src="docs/media/web-chat.gif" alt="Tlav web chat streaming an answer" width="100%"></td>
  </tr>
</table>

<table>
  <tr>
    <td width="40%" align="center"><img src="docs/media/web-light.png" alt="Web chat, white theme" width="100%"><br><sub>White</sub></td>
    <td width="40%" align="center"><img src="docs/media/web-dark.png" alt="Web chat, dark theme" width="100%"><br><sub>Dark</sub></td>
    <td width="20%" align="center"><img src="docs/media/web-phone.png" alt="Web chat on a phone" width="100%"><br><sub>Phone</sub></td>
  </tr>
</table>

<sub>All real recordings. MP4s: <a href="docs/media/setup.mp4">setup</a> · <a href="docs/media/chat.mp4">terminal</a> · <a href="docs/media/web-chat.mp4">web</a> · <a href="docs/media/cluster.mp4">cluster</a></sub>

## Chat

Type `tlav`, then pick **terminal** or **browser**. Nothing leaves your computer unless you type `/search` or `/read`, or let `/tlav` look facts up.

- **Files**: drop in a PDF, Word, Excel, PowerPoint, web page, code, CSV or JSON. Long files are trimmed to what matters for your question.
- **Pictures**: Qwen3.5, Qwen3.6 and Gemma 4 can look at photos, screenshots and charts.
- **Your chats** are listed on the left. **New chat** stops the answer and starts fresh.
- **Edit** any question, **Retry** for another answer, flip between answers with ‹ 1/2 ›.
- **Code** comes in a box with Copy and Save.
- **Switch models** from the name at the top, keeping the conversation.
- **Voice typing** with the mic (your browser's speech service, so it needs internet).
- **Export** a chat to another model, to another AI, or as a Markdown file.
- **Reasoning** on or off, for models that can think step by step.
- **Model memory**: a ring at the top shows how full the model's memory (context) is; **Compact** turns the older part of a long chat into a short summary, and Tlav's pet says when it's getting full.

**Skills:** type a skill's name in front of your question. `/tlav` is Tlav's best try at a hard question: facts looked up, sums worked out three times. `/writing`, `/code` and `/summarise` come with it too, and you can write your own or add any `SKILL.md` from GitHub ([more](docs/GUIDE.md#skills)).

**Look things up:** `/search best budget graphics card` finds pages and answers with links to them; `/read https://example.com what does it cost?` answers from one page. Type `/` for every command. The chat stays offline otherwise, and only the words or the address you typed are sent. Old computers use Tlav's own page reader; newer ones get [trafilatura](https://github.com/adbar/trafilatura) and [ddgs](https://github.com/deedy5/ddgs). [More](docs/GUIDE.md#search-the-web-and-read-pages)

Terminal: `/skills` · `/search WORDS` · `/read ADDRESS` · `/file PATH` · `/new` · `/retry` · `/models` · `/think on` · `/save` · `/export` · `/context` · `/compact` · `/undo` · `/web`

Everything else is in [the guide](docs/GUIDE.md#the-tlav-chat).

## Make things

Not only chat. Pick one of the **Create** options when Tlav asks what you'd like to do (Images, Video, Text to speech, Speech to text, Music), or type `tlav make pictures` (or `video`, `voice`, `listen`, `music`). Tlav shows the three best models for that job on your computer, with how long each takes, and you choose (voice and listening models are found on Hugging Face each week, and only those the engine really runs are offered); it reads the model's real file list on Hugging Face, takes its newest release, and the least compressed version that fits your memory; it downloads it and opens a page for it in your browser. You give it a description, a picture or a recording, and get a file back to save. If a model can't start, Tlav repairs damaged downloads and falls back to the processor by itself. A **History** button keeps everything you made, so you can reopen, save or delete it later (it's kept in that browser on that computer). Nothing leaves your computer.

| `tlav make …` | What you get | Models it chooses from | Measured on 4 processor cores (AVX-512), no graphics card |
|---|---|---|---|
| `pictures` | A picture from a description; or give it your own picture to change | SD-Turbo · FLUX.2 klein 4B · Z-Image Turbo | SD-Turbo: a 512×512 picture in ~10 s. FLUX.2: ~10 min (much faster with a graphics card) |
| `video` | A short clip from a description | Wan 2.1 (1.3B) · Wan 2.2 TI2V (5B) · Wan 2.2 T2V (A14B) · LTX-2.3 (22B, makes the sound too), the most capable (about 24 GB RAM and a graphics card) | Wan 2.1: a 1-second clip in ~9 min. With a graphics card and 32 GB Tlav picks LTX-2.3 |
| `voice` | Text read aloud, saved as a sound file (54 voices) | Kokoro · Qwen3-TTS (copies a voice from a recording) | 36 s of speech in 22 s |
| `listen` | A recording written down as text, in 30 languages; record with the microphone or give it a file | Qwen3-ASR 0.6B / 1.7B | 36 s of speech written down in 7 s |
| `music` | A song with vocals from a style and lyrics | ACE-Step 1.5 · ACE-Step 1.5 XL · MiniMax Music 3, the best (a graphics card) · YuE2 3B | Settings for tempo, key, language, versions and more, each explained. ACE-Step: a 15-second song in ~80 s. MiniMax Music 3: 10 s in ~18 min here, minutes on a graphics card |

<p align="center"><img src="docs/media/studio-pictures.png" alt="Tlav making pictures in the browser: two pictures, then the same lighthouse changed to night, made on a 4-core processor" width="88%"></p>

On a slow computer Tlav prefers the quicker model and says so; with a graphics card (or an Apple chip) it goes for the better one. One model runs at a time, so the memory stays free for it.

## Let it do the job (Tlav Hands)

`tlav hands`, or the Hands button in the web chat. Write a job like "put my PDFs into one folder" and your own model does it on your screen: a green light around the screen, a hand where it acts, and a Stop button.

| Ask me | Auto | Full control |
|---|---|---|
| Waits for your yes at every action | Asks before it deletes, sends or buys | Doesn't ask, for one job |

It works with your files and in its own browser window. It never types passwords or card numbers, deleted files go to the bin, and one button puts your files back. Small models make mistakes, so give it one small job at a time. [More in the guide](docs/GUIDE.md#tlav-hands-the-ai-does-small-jobs-for-you).

## Put steps together once (Tlav Workflows)

`tlav workflows`, or the Workflows button in the web chat. Put steps on a board, switch it on, and your computer does them by itself: a new bill arrives, your own AI reads it, big ones ask you first, and the row lands in your table.

Say in a sentence what you want, and it puts the steps together for you. It reads photos and scans, writes down recordings, answers from your documents and shows where it stands, translates, reads aloud and makes pictures, all with models on your own computer.

Every step checks its own result, and is only green when the check passes. Otherwise the run waits and asks you. After a power cut it goes on where it was, and nothing is done twice. [More in the guide](docs/GUIDE.md#tlav-workflows-put-steps-together-once).

## How it picks

**Every model comes from Hugging Face, checked against the engine.** Each week Tlav scans Hugging Face (trusted GGUF publishers plus the most downloaded and trending models from anyone), keeps original models (no merges, role-play tunes or "uncensored" edits; a new lab counts once people really use its model), reads each file's header, and offers only what the exact llama.cpp build it ships can run. Speech and music models are found the same way, from their real files. No account or key needed.

First Tlav asks what you'd like to do. Then it shows the three strongest models for that which run smoothly on **your** machine, and you choose (Enter takes the recommended one; answering no to the download takes you back to the question):

| You choose | Tlav goes for |
|---|---|
| **Everyday chat** | The best balance of smart and quick |
| **Fast answers** | At least 6 tokens/s; reasoning off in the chat |
| **Deep thinking** | Models that reason step by step; reasoning on in the chat |
| **Coding** | The best coding scores |
| **Maths** | Models trained to solve maths step by step, such as DeepSeek R1 Distill; reasoning on. Ask for a graph or a chart and the web chat draws it |
| **Health questions** | Models with medical knowledge, such as Google's MedGemma. Not a doctor: Tlav says so in the chat |

Everyday picks on a 2013 iMac:

| Your RAM | Tlav picks | Speed |
|---|---|---|
| 4 GB | Qwen3.5 2B | ~8 tok/s |
| 8 GB | Qwen3.5 4B | ~5 tok/s |
| 16 GB | Qwen3.5 9B | ~3 tok/s |
| **2 × 16 GB** | **Gemma 4 26B-A4B, split across both** | ~5 tok/s |

<sub>Processor only, no graphics card. Tlav offers to use a graphics card with its own memory (NVIDIA, AMD or Intel Arc) and always uses an Apple chip's graphics, which is usually much faster. Want speed over smarts? <code>tlav setup --for fast</code> (10.6 tok/s measured on a 4-core PC).</sub>

<sub>Try yours: <code>tlav recommend</code>, or <code>tlav recommend --for thinking</code> (fast, code, math, health)</sub>

When setup asks which model to download, each choice is one line: the download size, the speed and the quality on **your** computer. `tlav recommend` shows the full details, such as compression, context and where the model runs.

```
? Which model?
   1  Qwen3.5 9B            5.1 GB · steady, tokens/s ~4.6 · quality 78  recommended
   2  Qwen3.5 4B            3.3 GB · comfortable, tokens/s ~6.4 · quality 73  fastest
```

**Have a graphics card?** Setup asks first, only when the card can hold part of a model. Then it picks for the card's memory and tells you how much fits:

```
■ Graphics card        NVIDIA GeForce RTX 3060 · 12 GB of its own memory
? Use your graphics card for the AI? [Y/n] y
? What do you want your AI for?  4  Coding
■ Best model           Qwen3.6 35B-A3B · Q4_K_L · ~18 tokens/s
                       graphics card: 19 of 41 layers (9.8 GB) in its memory, the other 22 (11.3 GB) in RAM
```

The card's layers don't take up RAM, and a model that's only a little better but much slower never wins the pick. Models that ship their own prediction layers (Qwen3.5, Qwen3.6) get them switched on too: up to ~1.4× faster, same quality.

## Build your own model (Tlav LLIB)

`tlav llib` opens LLIB's app in your browser (on this computer only), where you build, teach and test models and watch training as it happens; the same steps work in the terminal with `tlav llib build` and `tlav llib train`. LLIB builds a model from the strengths of others. Name the skills (medicine, maths, code, law, writing, languages, or anything you type), and LLIB finds models on Hugging Face that are good at each and were built on the same base model, since only those can be combined. Before downloading, it reads a few weights of each one to measure how far it moved from its base, and leaves out models retrained so far that merging them would give nonsense. Then it merges them on your computer, turns the result into a compressed GGUF and quizzes it next to the base model, so you see what got better and what got worse.

Measured on 4 processor cores: Qwen2.5 0.5B + a maths fine-tune + a code fine-tune became one 0.4 GB model in under two minutes after the downloads. On the quiz, maths went from 2/6 to 6/6 while code (4/5) and general knowledge (4/4) held. The first run sets up LLIB's own tools (PyTorch, about 1 GB) in Tlav's folder only; it needs Python 3.10 or newer. **Teach it your own examples:** `tlav llib train` trains a model (one LLIB built, or a family's original) on a folder of your documents (.txt, .md), a Q&A file (.jsonl, .csv), your saved terminal chats, or an openly licensed Hugging Face dataset LLIB finds for a skill (`--data skill:medicine`). It trains small LoRA weights next to the model's own, so it fits an ordinary computer's memory, merges them in at the end, and quizzes it before and after. It saves its progress every 25 steps and on Ctrl+C; run the same command again to continue. **Check it on your own prompts:** `--heldout FILE` asks prompts you kept out of training to both models and writes their answers side by side, scored where a case says what a right answer contains (`expect` and `avoid` patterns); `tlav llib check --gguf BASE --gguf TRAINED --heldout FILE` compares models you already have. Training also asks a few questions on following what it's told (using a correction, saying when it wasn't told something), because a few examples can break that while general knowledge stays the same. On a processor it is slow (measured: a 0.5B model takes about 13 seconds a step on 4 cores, so 60 steps in about 7 minutes); the time left shows as it goes. **Across your PCs:** run `tlav worker --train` on each helper (same network, or Tailscale), then `tlav llib train --cluster`. LLIB measures every computer and the network first and says plainly which finishes sooner, this PC alone or all of them; each step they exchange only the small LoRA gradients (about 35 MB for a 0.5B model), so a wired network helps most. [More on tlav.online/llib](https://www.tlav.online/llib)

## Cluster

Setup asks whether to combine other computers with this one. Say yes and pick how they're connected: **Tlav's own cluster** (same Wi-Fi or router, nothing else to install) or **Tailscale** (computers in different places; Tlav shows how to get it and waits until it's on). Any time later: type `tlav worker` on each spare computer, then `tlav cluster` on your main one. It finds them by itself, shows them as they join, and offers to set up a bigger, smarter model their memory can hold together.

<p align="center">
  <img src="docs/media/cluster.gif" alt="Tlav connecting two workers and splitting a model across three computers" width="860">
</p>

**Far apart works too.** With a free private network app ([Tailscale](https://tailscale.com/download)) on each computer, `tlav worker --remote` lends a computer at the office or a friend's, and `tlav cluster` finds it there. Distance costs speed: each word waits for one trip to every helper and back, so a helper in the same city allows ~40 words a second, one across the country ~10–20. Plenty for a big model, which is slow anyway. [How far?](docs/GUIDE.md#how-far-apart-can-the-computers-be)

**Your chat from anywhere:** `tlav run --remote` prints a link with a key for your phone or laptop on the same private network.

<sub>Tlav never opens a computer to the internet: home network or your own private network only. Wired Ethernet is best.</sub>

## Commands

| Command | What it does |
|---|---|
| `tlav help` | Every command, in plain words |
| `tlav` | Set up, or start chatting |
| `tlav setup --for thinking` | Pick again for everyday, fast, thinking, code, math or health (`--use-gpu` / `--no-gpu` answer the card question) |
| `tlav recommend` | What this PC can run (`--for fast` and so on) |
| `tlav chat` | Terminal chat |
| `tlav llib` | Open LLIB's app; in the terminal: build from several models (`tlav llib build --skills medicine,maths`), teach one your examples (`tlav llib train`), compare models on your own prompts (`tlav llib check --heldout FILE`), `tlav llib list`, `tlav llib hide` / `show`, `tlav llib remove` |
| `tlav make pictures` | Pictures, `video`, `voice` (read aloud), `listen` (write down speech) or `music`, in your browser |
| `tlav hands` | Let the AI do small jobs with your files and on the web |
| `tlav workflows` | Put steps together once, and this computer does them by itself |
| `tlav run` | Web chat + OpenAI-compatible API |
| `tlav worker` | Lend this PC to a cluster |
| `tlav pack FOLDER` | Take Tlav to a computer with no internet |
| `tlav cluster` | Find your helper computers and use them |
| `tlav run --remote` | Your chat from anywhere, on your private network (`tlav remote-key` shows the link) |
| `tlav stop` | Free the memory |
| `tlav port 28765` | Use your own port for the chat page (remembered) |
| `tlav update` | Update now (Tlav also updates itself every time you open it) |
| `tlav whats-new` | What the recent updates added (also shown right after each update) |
| `tlav use` | Switch to another downloaded model, or get a new one |
| `tlav remove` | Delete models you no longer need |
| `tlav uninstall` | Remove Tlav completely |

Everything else is in the **[full guide](docs/GUIDE.md)**, also on the website at [tlav.online/docs](https://www.tlav.online/docs) with search.

## Author

Made by **Arhaan Khan** · [GitHub](https://github.com/ArhaanDev24) · [LinkedIn](https://www.linkedin.com/in/arhaankhan143/)

<br>

<p align="center">
  <a href="docs/GUIDE.md"><img src="docs/media/nav/guide.svg" alt="Full guide" height="40"></a>
  <a href="CONTRIBUTING.md"><img src="docs/media/nav/contribute.svg" alt="Contribute" height="40"></a>
  <br><br>
  <sub><b>Old PCs. New minds.</b> · MIT licensed · made by <a href="https://github.com/ArhaanDev24">Arhaan Khan</a></sub>
</p>
