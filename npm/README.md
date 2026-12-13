<p align="center">
  <img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/banner.svg" alt="Tlav. Old PCs. New minds." width="100%">
</p>

<h3 align="center">Your old computer can run a private AI.</h3>

<p align="center">
  Tlav measures your machine, picks the best AI model it can handle, shrinks it to fit and runs it for you.<br>
  No graphics card, no account, no cloud. Your chats never leave your computer.
</p>

<p align="center">
  <a href="https://www.npmjs.com/package/tlav-ai"><img src="https://img.shields.io/npm/v/tlav-ai?style=flat-square&color=f26b3a&label=npm" alt="npm version"></a>
  <a href="https://www.tlav.online/"><img src="https://img.shields.io/badge/website-tlav.online-264530?style=flat-square" alt="Website: tlav.online"></a>
  <img src="https://img.shields.io/badge/runs-100%25%20offline-f26b3a?style=flat-square" alt="Runs 100% offline">
  <img src="https://img.shields.io/badge/macOS%20%C2%B7%20Linux%20%C2%B7%20Windows-264530?style=flat-square" alt="macOS, Linux, Windows">
  <a href="https://github.com/ArhaanDev24/Tlav/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-264530?style=flat-square" alt="MIT license"></a>
</p>

```bash
npx tlav-ai
```

<p align="center">
  <img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/setup.gif" alt="A real tlav run: it measures the computer, picks Qwen3.5 9B, runs a speed test and asks where to chat" width="860">
  <br><sub>A real first run on a 16 GB, 4-core PC. Only the one-minute speed test is sped up.</sub>
</p>

## How it goes

1. **Run it.** `npx tlav-ai` installs Tlav into its own private space on your computer. One time only.
2. **Answer one question.** Everyday chat, fast answers, deep thinking or coding.
3. **Chat.** Tlav downloads the right model, checks its speed on your machine, and opens the chat in your browser or terminal.

Next time, just type `tlav` (after `npm install -g tlav-ai`) or `npx tlav-ai` again.

## What your computer gets

What Tlav picks for everyday chat on a 4-core PC with no graphics card:

| Memory | Model Tlav picks | Size on disk | Quality kept after shrinking |
|---|---|---|---|
| 4 GB | Qwen3.5 2B | 2.2 GB | 99.9% |
| 8 GB | Qwen3.5 4B | 3.4 GB | 97.8% |
| 16 GB | Qwen3.5 9B | 6.3 GB | 97.5% |
| 32 GB | Qwen3.6 35B-A3B | 21.6 GB | 97.8% |

A graphics card or an Apple chip makes it faster, and Tlav uses them when you say yes. Run `npx tlav-ai recommend` to see the picks for your own computer before downloading anything.

## What it does

<table>
  <tr><td width="40" valign="top"><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/icons/detect.svg" width="32" alt=""></td><td><b>Knows your PC.</b> Memory, processor, disk, graphics card and real memory speed.</td></tr>
  <tr><td width="40" valign="top"><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/icons/find.svg" width="32" alt=""></td><td><b>Finds the best model for it.</b> Qwen, Gemma, Llama and more, checked against the real files, including new ones on Hugging Face.</td></tr>
  <tr><td width="40" valign="top"><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/icons/shrink.svg" width="32" alt=""></td><td><b>Shrinks it to fit.</b> Near-lossless compression, quality-checked.</td></tr>
  <tr><td width="40" valign="top"><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/icons/chat.svg" width="32" alt=""></td><td><b>Opens a chat.</b> In your browser or terminal. Drop in a PDF, Word file or photo and ask about it.</td></tr>
  <tr><td width="40" valign="top"><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/icons/make.svg" width="32" alt=""></td><td><b>Makes things too.</b> Pictures, speech and music, on your own computer.</td></tr>
  <tr><td width="40" valign="top"><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/icons/cluster.svg" width="32" alt=""></td><td><b>Pools old PCs.</b> Several computers on your network run one bigger model together.</td></tr>
  <tr><td width="40" valign="top"><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/icons/update.svg" width="32" alt=""></td><td><b>Keeps itself up to date.</b> Every time you open it. Your models, chats and settings stay.</td></tr>
</table>

<p align="center">
  <img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/web-chat.gif" alt="Tlav's web chat answering a question, word by word" width="860">
  <br><sub>The web chat, running on the same computer.</sub>
</p>

## Made on a 4-core PC

`tlav make pictures`, then describe what you want. No graphics card; each took 17 to 19 seconds.

<table>
  <tr>
    <td><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/site/media/made-1.webp" width="200" alt="A red lighthouse on a green cliff above a blue sea, oil painting"></td>
    <td><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/site/media/made-2.webp" width="200" alt="A cozy wooden cabin in the snow at night, warm light in the windows"></td>
    <td><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/site/media/made-3.webp" width="200" alt="A retro robot reading a newspaper in a cafe, watercolour"></td>
    <td><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/site/media/made-4.webp" width="200" alt="A bowl of ramen on a wooden table, steam rising, soft morning light"></td>
  </tr>
</table>

It also reads text aloud (`tlav make voice`), writes down recordings (`tlav make listen`) and makes short songs (`tlav make music`).

## Everyday commands

| Command | What it does |
|---|---|
| `tlav` | Set up, or start chatting |
| `tlav chat` | Chat in the terminal |
| `tlav run` | Chat in your browser (plus an OpenAI-compatible API) |
| `tlav make pictures` | Pictures, or `voice`, `listen` and `music`, in your browser |
| `tlav recommend` | What this computer can run, before you download anything |
| `tlav use` | Switch to another model |
| `tlav stop` | Free the memory |
| `tlav help` | Every command, in plain words |

With `npx`, put `npx tlav-ai` in front: `npx tlav-ai chat`.

## What you need

- **A 64-bit computer:** Windows 10 or 11 (usually 8 too), macOS 10.12 or newer, or Linux (Raspberry Pi 4 and 5 too).
- **4 GB of memory or more.** More memory, smarter model.
- **Python 3.8 or newer.** Tlav is a Python program; this package carries its full code and sets it up for you. No Python yet? On Windows: `winget install -e --id Python.Python.3.12 --scope user`. On a Mac: [python.org](https://www.python.org/downloads/macos/). On Linux: `sudo apt install python3 python3-venv`.

## Questions

**Where does it install?** In `~/.tlav` (on Windows, `%USERPROFILE%\.tlav`): Tlav, its AI engine and your models, all in one place.

**How do I update?** You don't need to. Tlav updates itself every time you open it.

**How do I remove it?** `tlav uninstall` removes Tlav with its models, chats and settings, and asks first. Then `npm uninstall -g tlav-ai` if you installed it globally.

**Is anything sent to the internet?** No. The model runs on your computer and your chats, files and pictures stay there. Tlav only goes online to download a model and its own updates.

**No Node?** Use Tlav's installers instead: `curl -fsSL https://www.tlav.online/install.sh | bash` on macOS and Linux, or `irm https://www.tlav.online/install.ps1 | iex` in Windows PowerShell.

---

<p align="center">
  <b><a href="https://www.tlav.online">tlav.online</a></b> · <b><a href="https://github.com/ArhaanDev24/Tlav">GitHub</a></b> · <b><a href="https://github.com/ArhaanDev24/Tlav/blob/main/docs/GUIDE.md">Full guide</a></b> · MIT licensed
</p>
