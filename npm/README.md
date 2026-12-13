# Tlav

**Old PCs. New minds.** Tlav turns the computer you already own into a private AI. It measures your machine, picks the best model for it, shrinks the model to fit and runs it offline, in your terminal or your browser. Nothing leaves your computer.

```bash
npx tlav-ai
```

or install the `tlav` command for good:

```bash
npm install -g tlav-ai
tlav
```

Tlav is a Python program: the first run sets it up in its own private Python environment (`~/.tlav`), the same way Tlav's own installers do. You need **Python 3.8 or newer**; on Windows, `winget install -e --id Python.Python.3.12 --scope user` gets it.

Without Node, use Tlav's installers instead:

```bash
curl -fsSL https://www.tlav.online/install.sh | bash        # macOS, Linux
```

```powershell
irm https://www.tlav.online/install.ps1 | iex               # Windows
```

More: [tlav.online](https://www.tlav.online) · [GitHub](https://github.com/ArhaanDev24/Tlav) · MIT licensed
