<p align="center">
  <img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/banner.svg" alt="Tlav. Old PCs. New minds." width="100%">
</p>

<p align="center">
  <b>Your old computer can run a private AI.</b><br>
  Tlav measures your machine, picks the best AI model it can handle, shrinks it to fit and runs it for you. One command, then chat offline.
</p>

<p align="center">
  <a href="https://www.npmjs.com/package/tlav-ai"><img src="https://img.shields.io/npm/v/tlav-ai?style=flat-square&color=f26b3a&label=npm" alt="npm version"></a>
  <a href="https://www.tlav.online/"><img src="https://img.shields.io/badge/website-tlav.online-264530?style=flat-square" alt="Website: tlav.online"></a>
  <img src="https://img.shields.io/badge/runs-100%25%20offline-f26b3a?style=flat-square" alt="Runs 100% offline">
  <img src="https://img.shields.io/badge/macOS%20%C2%B7%20Linux%20%C2%B7%20Windows-264530?style=flat-square" alt="macOS, Linux, Windows">
  <a href="https://github.com/ArhaanDev24/Tlav/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-264530?style=flat-square" alt="MIT license"></a>
</p>

## Start

```bash
npx tlav-ai
```

That's it. The first run sets Tlav up, then asks what you need the AI for and gets the right model.

To keep the `tlav` command around:

```bash
npm install -g tlav-ai
tlav
```

<p align="center">
  <img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/setup.gif" alt="A real tlav run: it measures the computer, picks Qwen3.5 9B, runs a speed test and asks where to chat" width="860">
  <br><sub>A real run on a 16 GB, 4-core PC. Only the one-minute speed test is sped up.</sub>
</p>

## What it does

<table>
  <tr><td width="40" valign="top"><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/icons/detect.svg" width="32" alt=""></td><td><b>Knows your PC.</b> Memory, processor, disk, graphics card and real memory speed.</td></tr>
  <tr><td width="40" valign="top"><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/icons/find.svg" width="32" alt=""></td><td><b>Finds the best model for it.</b> Qwen, Gemma, Llama and more, checked against the real files.</td></tr>
  <tr><td width="40" valign="top"><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/icons/shrink.svg" width="32" alt=""></td><td><b>Shrinks it to fit.</b> Near-lossless compression, quality-checked.</td></tr>
  <tr><td width="40" valign="top"><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/icons/chat.svg" width="32" alt=""></td><td><b>Opens a chat.</b> In your terminal or your browser, with your files and pictures.</td></tr>
  <tr><td width="40" valign="top"><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/icons/make.svg" width="32" alt=""></td><td><b>Makes things too.</b> Pictures, speech and music, on your own computer.</td></tr>
  <tr><td width="40" valign="top"><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/icons/cluster.svg" width="32" alt=""></td><td><b>Pools old PCs.</b> Several computers on your network run one bigger model.</td></tr>
  <tr><td width="40" valign="top"><img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/icons/update.svg" width="32" alt=""></td><td><b>Keeps itself up to date.</b> Every time you open it. Your models and settings stay.</td></tr>
</table>

<p align="center">
  <img src="https://cdn.jsdelivr.net/gh/ArhaanDev24/Tlav@main/docs/media/web-chat.gif" alt="Tlav's web chat answering a question, word by word" width="860">
  <br><sub>The web chat, on the same computer. Nothing leaves it.</sub>
</p>

## Everyday commands

| Command | What it does |
|---|---|
| `tlav` | Set up, or start chatting |
| `tlav chat` | Chat in the terminal |
| `tlav run` | Chat in your browser (plus an OpenAI-compatible API) |
| `tlav make pictures` | Pictures, `voice`, `listen` or `music`, in your browser |
| `tlav recommend` | What this computer can run, before you download anything |
| `tlav use` | Switch to another model |
| `tlav stop` | Free the memory |
| `tlav uninstall` | Remove Tlav completely (it asks first) |
| `tlav help` | Every command, in plain words |

With `npx`, put `npx tlav-ai` in front instead: `npx tlav-ai chat`.

## What you need

- **Any 64-bit computer:** Windows 10 and 11 (usually 8 too), macOS 10.12 or newer, Linux (Raspberry Pi 4 and 5 too). No graphics card needed.
- **Python 3.8 or newer.** Tlav is a Python program, and this package carries its full code. The first run installs it into its own private space (`~/.tlav`), the same way Tlav's installers do. On Windows, `winget install -e --id Python.Python.3.12 --scope user` gets Python.
- **4 GB of memory** runs a small model; **16 GB** runs a much smarter one.

## Private by design

The model runs on your computer. Your chats, files and pictures stay there. Tlav only goes online to download a model and its own updates. No account, no subscription.

## Without Node

```bash
curl -fsSL https://www.tlav.online/install.sh | bash
```

```powershell
irm https://www.tlav.online/install.ps1 | iex
```

The first is for macOS and Linux (in Terminal), the second for Windows (in PowerShell).

---

**[tlav.online](https://www.tlav.online)** · **[GitHub](https://github.com/ArhaanDev24/Tlav)** · **[Full guide](https://github.com/ArhaanDev24/Tlav/blob/main/docs/GUIDE.md)** · MIT licensed
