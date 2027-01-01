# Tlav guide

Everything Tlav does, in detail. For the short version, see the [README](../README.md).

## What `tlav` does, step by step

1. **Detects** your hardware: RAM, CPU cores, AVX/AVX2/AVX-512, GPU, disk. If there's a graphics card that can hold a model, it asks whether to use it.
2. **Asks what the AI is for**: everyday chat, fast answers, deep thinking (step-by-step reasoning, slower) or coding. The pick depends on it.
3. **Benchmarks** memory bandwidth, which decides how fast a model can talk on a CPU, and self-calibrates against real runs.
4. **Finds the best model** for *this* PC: it ranks the catalog by your specs, then checks the top five against the files that really exist on Hugging Face (exact sizes, no weights downloaded) and tells you why the winner won. Any GGUF on Hugging Face works too (`tlav search`).
5. **Makes it use less RAM** with measured, near-lossless compression (and a compressed context cache when memory is tight), then **verifies the quality**.
6. **Speeds it up** with speculative decoding, which gives exactly the same answers, faster.
7. **Measures it**: one quick speed test on the installed model; if your PC is slower than expected, Tlav offers a faster pick.
8. **Opens the Tlav chat** in your terminal. A web chat and an OpenAI-compatible API run too, and it can start at boot as an always-on AI box.

## Install

Requires Python 3.8+ and nothing else. On first setup Tlav builds [llama.cpp](https://github.com/ggml-org/llama.cpp), tuned for your exact CPU.

**macOS / Linux** (in Terminal)
```bash
curl -fsSL https://www.tlav.online/install.sh | bash
```

**Windows** (in PowerShell)
```powershell
irm https://www.tlav.online/install.ps1 | iex
```

If the website can't be reached from your network, the same installers work straight from GitHub:
`irm https://raw.githubusercontent.com/ArhaanDev24/Tlav/main/install.ps1 | iex` (Windows) or
`curl -fsSL https://raw.githubusercontent.com/ArhaanDev24/Tlav/main/install.sh | bash` (macOS/Linux).

<details>
<summary>Installing from a downloaded copy instead</summary>

```bash
git clone https://github.com/ArhaanDev24/Tlav
cd Tlav
./install.sh                                              # macOS / Linux
powershell -ExecutionPolicy Bypass -File .\install.ps1    # Windows
```
</details>

### A computer with no internet (airgapped)
Set Tlav up once on a computer with internet, then carry it over in one folder (a USB stick, say):

```bash
tlav pack /media/usb/tlav                  # Tlav, this computer's AI engine and the model in use
tlav pack /media/usb/tlav --for windows    # the engine for another kind of computer (also: linux, linux-arm, mac, mac-intel, old-mac, windows-arm)
tlav pack /media/usb/tlav --no-model       # engine only, for a cluster helper
```

On the computer with no internet (it needs Python 3.8 or newer), run `python3 /media/usb/tlav/install.py` (Windows: `py E:\tlav\install.py`). It installs Tlav from the folder into its usual place, puts the engine and the model there, and fits the model's settings to that computer's memory and processor. Then type `tlav`. Nothing is downloaded there: Tlav goes in as a wheel made from its own files, so pip needs no internet. If the engine is for another kind of computer, Tlav says which `--for` to pack instead; if it doesn't start there (an older Linux, say), it says why. `tlav doctor` and `tlav recommend` need no internet either, to see what a machine can run before you pack.

### Windows: "An Application Control policy has blocked this file"
Some Windows PCs only run signed programs: Windows 11's **Smart App Control** (on by default on many new PCs), or a work or school PC's app-control rules. On those, Windows refuses `tlav.exe`, the little launcher Python's installer makes. The installer notices this and starts Tlav through Python itself instead (`%USERPROFILE%\.tlav\bin\tlav.cmd`), so `tlav` still works. If you installed before 0.9.2, run the install command again.

Tlav's AI engines aren't signed either, so Windows may block them too. Tlav then says so plainly instead of trying other builds:
- **Your own PC:** Windows Security → App & browser control → Smart App Control settings → Off, then run `tlav` again. On some Windows versions it can't be turned back on without resetting Windows, so decide whether that's OK for you.
- **A work or school PC:** ask IT to allow the programs in `%USERPROFILE%\.tlav\runtime`.

### The AI engine's source code wouldn't download

Building the engine (and LLIB, for its converter) downloads llama.cpp's source code with Git, at the version every Tlav uses. If that fails, Tlav shows what Git said, with the fix for the usual causes (on Windows, a path longer than Windows allows: `git config --global core.longpaths true`), and keeps Git's full output in `llama-download.log`. Already have a checkout of that version? Point Tlav at it: `TLAV_LLAMA_SOURCE=/path/to/llama.cpp` (or `tlav llib build --llama-source PATH`). Tlav checks its version and copies it in; your folder isn't changed. A checkout of the right version placed in Tlav's own folder is used as it is.

### Intel Macs (2010–2020), including the 2013 iMac
**On macOS 10.12 (Sierra) to 13.2**, Tlav downloads its own ready-made build of the AI engine, made for older Intel Macs: no compiler, no Apple command line tools, no Homebrew. It's the same llama.cpp release every other computer runs, with Metal off (old Mac GPUs are slower than the processor for this), in three versions for the processor (Macs from 2013 on, 2011–2012, and older), and it **can join a cluster**, as a helper or as the main computer. It's built and checked on GitHub (`.github/workflows/old-mac-engine.yml`): each program must ask macOS for nothing newer than 10.12, run, and share a model with the official build. If it doesn't start on a Mac, Tlav says why and falls back (below).

**On OS X 10.11**, or if that engine doesn't start, Tlav uses [llamafile](https://github.com/mozilla-ai/llamafile) instead: Mozilla's ready-made, universal build of the same engine, which runs on Intel Macs from OS X 10.11 on. It downloads once (about 370 MB) and needs nothing else. It's somewhat slower and can't join a cluster. A Mac already on llamafile gets the cluster engine with the next `tlav update`, or with `tlav worker`. Making pictures, videos, speech and music needs macOS 10.15 or newer. Not sure which macOS you have? Run `sw_vers`.

## What will my machine run?

```bash
tlav doctor                   # what Tlav sees
tlav recommend                # ranked models for this machine
tlav recommend --ram 16       # simulate a computer with 16 GB of RAM
tlav recommend --ram 16 --ram 16   # simulate two computers with 16 GB of RAM each, working together
```

Typical picks for a 2013 iMac (quad-core Haswell, DDR3-1600):

| Setup | Best pick | RAM used | Speed |
|---|---|---|---|
| 2 GB (light Linux) | Qwen3.5 0.8B @ Q4_K_M | ~0.8 GB | fast |
| 4 GB | Qwen3.5 2B @ Q8_0 | ~2.3 GB | ~8 tok/s |
| 8 GB | Qwen3.5 4B @ Q5_K_M | ~3.8 GB | ~5 tok/s |
| 16 GB | Qwen3.5 9B @ Q4_K_M | ~6.7 GB | ~2.5–3 tok/s |
| **two PCs with 16 GB of RAM each** | **Qwen3.6 35B-A3B (MoE) @ Q4_K_M, split across both** | ~11 GB each | ~7 tok/s on Ethernet |

`tlav setup --min-tps 5` prefers faster models, and `tlav setup --task code` picks coding models.

## The Tlav chat

`tlav` (or `tlav chat`) opens a chat in your terminal and starts your model if it isn't running. Conversations are kept on your disk only.

While an old PC gets going, Tlav shows what it's "doing" (*Defragmenting the C: drive…*, *Counting to 640K…*). After each answer it shows the speed.

```
  ████  Tlav  Qwen3.5 9B  Q4_K_M
  ████  this PC · offline · 8,192 tokens of memory · reasoning off

  / commands · /search the web · /file add a file · Ctrl+C stops an answer

› Explain RAM like I'm ten
  RAM is your computer's desk...
  64 tokens · 2.8 tokens/s · 23.1s
```

| Command | |
|---|---|
| `/new` | fresh conversation (the previous one is kept as `last`) |
| `/retry` | ask your last question again (the old answer stays if you stop the new one) |
| `/models` | switch to another downloaded model and keep the conversation |
| `/system TEXT` | how the assistant should behave |
| `/think on\|off` | let reasoning models think first: smarter, slower (on by default only on fast PCs with a 3B+ model) |
| `/thoughts` | show the reasoning text as it's written (normally only the status line shows progress) |
| `/temp X` | 0 = precise, 1 = creative |
| `/save NAME`, `/load NAME`, `/list` | keep and reopen conversations |
| `/skills` | the skills you have: ways of working you use by name ([more](#skills)) |
| `/search WORDS` | look something up on the web, with links ([more](#search-the-web-and-read-pages)) |
| `/read ADDRESS` | open one web page and answer from it |
| `/file PATH` | give it a file: text, code, CSV, JSON, Word, Excel, PowerPoint, a web page, or a picture for models that see. Long files are compressed to what matters for your next question (and Tlav says when a file is too big for the model); Enter alone asks for a summary (PDF: use the web chat) |
| `/copy` | copy the last answer |
| `/export PATH` | write the conversation to a Markdown file (never over a file that is there) |
| `/stats` | speed, memory, context used |
| `/context` | how full the model's memory is: instructions, conversation, room kept for the answer |
| `/compact` | the older part of the chat becomes a short summary the model writes (the last two exchanges stay word for word); frees memory. Ctrl+C cancels it and changes nothing |
| `/undo` | take back the last `/compact`; what was said since stays |
| `/web` | open the browser chat |
| `/stop` | stop the model and free its memory |
| `"""` | start/end a message with several lines |

- A pasted email or list arrives as one message.
- A small model can get stuck repeating itself. Tlav notices, takes the repeats back and lets it carry on from before them, in the terminal and the web chat. Answers from a file or a web page just end there, so nothing is made up. Ask for something to be repeated ("write it 50 times") and it is left alone.
- When a long chat no longer fits the model's memory, the oldest turns are left out by themselves.
- `tlav chat --model file.gguf` chats with any model file. `tlav chat --url http://host:8080` chats with a Tlav on another PC.

### Skills

A skill tells the model how to do one kind of work well. Type its name in front of your question, in the terminal or the web chat. It counts for that message only, so your other chats stay as they are.

| | |
|---|---|
| `/tlav QUESTION` | Tlav's best try at a hard question. It looks facts up on the web (asked once; never a question about yourself), and works sums out three times: it says when all three agree, and when they differ and you shouldn't trust the answer |
| `/writing TASK` | write, rewrite, shorten or fix emails, messages and texts, with your meaning kept |
| `/code TASK` | explain, fix, review or write code, in small steps |
| `/summarise` | the key points, dates and to-dos of a file, a web page, a pasted text or the chat so far |

- **Your own:** in the web chat, **Skills** in the left column, then *Write your own*. In a terminal: `tlav skills new`.
- **From GitHub or anywhere else:** *Upload or add from a link*, or `tlav skills add FILE-OR-LINK`. It takes a `SKILL.md`, a `.zip` or `.skill` package, a folder, or a link: to a file, a skill's folder, or a whole GitHub repository (then you pick one). It's the same format Claude and other AI tools use.
- **You see all of it before it's added.** A skill is text the model will follow, so only add one you're fine with. Tlav uses the skill's texts and never runs the programs some bring; it says so when a skill mentions them.
- **Small models:** a skill gets at most a quarter of the model's memory. When a long one doesn't fit, the model gets its beginning and Tlav says how much. Short skills work best.
- `tlav skills` lists them, `tlav skills show NAME` prints one, `tlav skills remove NAME` takes one of yours away. They're kept in `~/.tlav/skills`.

### Search the web and read pages

The chat is offline. Two commands go online, only when you type them, in the terminal and in the web chat (and [`/tlav`](#skills), once you allow it, for a question about facts):

| | |
|---|---|
| `/search WORDS` | looks something up, reads the best few pages and answers from them, with numbered links to each page |
| `/read ADDRESS QUESTION` | opens one public web page (or a PDF on the web) and answers from it. Without a question: a short summary |

Type `/` to see every command: in the web chat a list opens as you type (arrow keys, Enter or Tab, Esc closes it); in the terminal press Enter after `/`, or Tab after the first letters.

- **What is sent:** the search words, or the page's address, and nothing else. Your chat, files and settings never are. The sites you read see your internet address, as they do when you open them in a browser. Tlav asks once before it goes online the first time; `tlav web off` turns it off, `tlav web on` allows it.
- **Old and new computers:** every computer can use Tlav's own page reader, which is plain Python. With Python 3.10 or newer, Tlav also gets better tools in the background after your first yes: trafilatura (finds a page's main text) and ddgs (searches), about 60 MB in Tlav's own folder. `tlav web remove` takes them away, `tlav web install` brings them back.
- **How much it reads:** about as much as your computer reads in 40 seconds. Long pages are compressed to the parts that match your question.
- **Search services:** DuckDuckGo, and Wikipedia when DuckDuckGo doesn't answer (it sometimes turns programs away). For more searches or better ones, use your own: `tlav web key brave`, `tlav web key tavily` (each asks for a key from their website) or `tlav web searxng http://192.168.1.10:8888`. Then only that service is used. `tlav web duckduckgo` goes back and deletes the key.
- **What can't be read:** pages that need you to sign in, build themselves with JavaScript, or turn programs away. Copy their text into the chat instead. Addresses on your own network (your router, a printer) are refused, also when a public address sends Tlav there.
- **Check what matters:** pages can be wrong, and a small model can misread them. The links are there so you can look. Text from a page is given to the model as information, never as instructions, but a page written to mislead can still colour an answer.

### The web chat

Choose **web** and Tlav opens its own chat page, served by your computer.

- It works with no internet, and on phones too (`tlav run --host 0.0.0.0`, then open the address it prints).
- There's a **Stop** button. Reasoning sits in a collapsed "Thought for 12s" section.
- If port 8080 is taken by another program, Tlav uses the next free one and tells you, so it never talks to someone else's model.

#### Files

Attach with the paperclip, by dragging onto the page, or by pasting.

- **Types**: text, code, CSV, JSON, web pages, PDF, Word (.docx), Excel (.xlsx, every sheet) and PowerPoint (.pptx).
- **PDFs**: ones "protected" with an empty password (they open without asking but block printing or copying, like many bank statements) work normally. Only a PDF that asks for a password is refused. Scanned PDFs (no text inside) get a short message.
- **Tables** keep their column names. A PDF table that comes out one cell per line is put back into rows, so the model doesn't mix up two number columns.
- **Pasting a whole document** (over 12,000 characters) attaches it as a file, so the box stays free for your question.
- **Pictures** go to models that can see (Qwen3.5, Qwen3.6, Gemma 4), scaled to 1024 pixels at most. Setup adds the small extra part they need (the "projector") when there's memory; `--no-pictures` skips it. Models that can hear take recordings the same way.
- **Private**: files are read in your browser and never leave your computer.

**Long files are compressed to fit.**

- Tlav measures a file with the model's own tokenizer, not a guess. IDs, dates and numbers can take 2-3× the room of plain English.
- Page headers, footers and page numbers go first. Then it keeps the passages that matter most for your question (for "summarise this", passages from the whole file), in order, with `[…]` where parts were left out.
- The chip says before you send that a file will be compressed. A note after the answer says how much was used.
- If a file is far too big (under 15% fits), the chat box names the model and says what to do. Under 5% it says plainly that the file is too big.
- While the model reads, the status shows **Reading the file · N%**. If an answer still comes back empty, Tlav compresses more and asks again by itself.
- A follow-up question compresses the file again for the new question. A follow-up that isn't about the file leaves it as the model already read it, so the answer starts at once.

#### Edit, Retry and code

- Point at one of your messages and press the **pencil** to change it. The chat continues from there.
- **Retry** asks again. Every answer is kept, and **‹ 1/2 ›** flips between them (the one shown is what the model reads next).
- **Code** comes in its own box with its language, plus **Copy** and **Save** (Save downloads it with the right ending, like `code.py`).

#### Reasoning

- The **Reasoning** switch appears only when the model can reason (Tlav asks the model itself).
- With it on, a live *Thinking…* line shows, and you can open it.
- If a small model thinks in circles without answering, Tlav asks again with reasoning off, so you still get an answer.

#### Tlav's logo

- It sits on the message box and reacts: its orange corner circles while the model thinks, it takes bites of a file, hops after a fast answer, and greys out for a nap after a few quiet minutes.
- A short note says what's happening (Reading the file · 45%, Thinking · 12s, Writing · 24 tokens/s) and how it went (Done in 8.1s · 412 tokens, Stopped, or what went wrong).
- Tap it for a tip that fits the moment (for example when the chat is filling the model's memory). It never asks the model anything. **Hide Tlav** puts it away.

#### Graphs

- Ask for a graph ("plot y = x² − 3x + 2", "draw sin x and cos x together") and any model can draw one. Tlav tells the model how only when you ask; other questions get plain answers.
- The model writes a small `plot` block (one curve per line, such as `y = x^2 - 3x + 2`, and an optional range such as `x: -2..5`). Tlav reads the formula itself and draws it on this computer; it is never run as code.
- Up to 4 curves, each in its own colour. Where a curve crosses the x-axis, and where two curves meet, is marked and written under the graph.
- Drag to move, + and − (or a pinch) to zoom, Reset, and Save as a picture (SVG).
- If you asked for a graph and the model only wrote the formula (y = …), Tlav draws that.
- **Charts:** ask for a bar, line or pie chart ("a pie chart of my budget: rent 1,200, food 450, travel 150", "a bar chart of the calories in an apple, a banana and an orange") and Tlav draws it from the numbers in the answer: a `chart` block, a table, or a list of "Label: value" lines. Units ("95 calories", "$1,200", "12%") are read, several series get a key, a pie shows each share, and a line chart shows its own range so a trend isn't flattened. Save it as a picture (SVG).
- The terminal chat shows the block as text and says the web chat draws it.

#### Switching models

- The model's name at the top always opens a menu of every model you downloaded: chat models first, then picture, video, voice and music models. It shows the size, which one is in use, which can see pictures, and a warning when one is too big to run well. With one model it says how to get more.
- Pick a chat model and Tlav loads it on the same address. Your chats stay, a line marks the change, and the page adapts to the model (the Reasoning switch, picture attachments, the memory ring). If it won't start, Tlav says why and starts the one you had again.
- Pick a picture, video, voice or music model and its page opens in the same tab. Its **Models** button takes you back to a chat model.
- A tiny helper does this. It only answers Tlav's own page, only switches between downloaded models, and ends a minute after the last model stops. On this computer the page proves itself with a secret; on a phone or laptop (the chat opened with `--host` or `--remote`) it sends the chat's key, so the menu works there too. Picture, video, voice and music pages open only on the computer running Tlav.

#### Voice typing

- The **mic** next to the paperclip turns speech into text as you talk. Press it again, press Escape or send to stop.
- It uses the browser's speech service (Chrome, Edge, Safari; not Firefox). Chrome and Edge send your voice to Google or Microsoft, so it needs internet. Tlav says so and asks the first time.
- Browsers only allow the mic on the computer running Tlav (or over https), so it's off on other devices.

#### Export a chat

The export button at the top (once a chat has messages) has three choices:

- **Continue with** a model: another of yours, or this one fresh. The new chat starts with a *Carried over* card that shows exactly what the model got, so you can just carry on.
- **Copy for another AI**: a short version (about 7,000 tokens at most) to paste into ChatGPT, Claude or any other assistant.
- **Download the whole chat** word for word, as a Markdown (.md) file.

How shortening works:

- No model is needed, and it takes under a second. Nothing is reworded or made up.
- The newest messages go over word for word (up to 60% of the room). Older ones keep their most telling passages. Only if that still doesn't fit are the oldest left out (the card says how many).
- A carried chat takes at most half of the next model's memory. Attached files are named but not copied, so attach them again if needed.

#### Your chats

- Chats are listed on the left (a **Chats** button on phones), grouped by day. Open one to carry on, or delete it with ×.
- They're kept in that browser only.
- **New chat** (or opening another chat) stops the answer being written, and the model stops too.

## Tlav Hands: the AI does small jobs for you

`tlav hands`, or the **Hands** button in the web chat. Write what you want, and your model does it on your screen while you watch.

- **My files:** finds, reads, moves, renames, copies and deletes in your Desktop, Documents, Downloads, Music, Pictures and Videos folders, and writes text files. It can't go anywhere else on your computer, unless you [add a folder](#let-hands-use-another-folder).
- **The web:** opens its own Chrome, Edge, Brave or Chromium window and clicks through pages. That window is separate from your normal browser, so it isn't signed in to your accounts. This needs the internet, and Tlav asks before the first time.

| You choose | What it does |
|---|---|
| **Ask me** (the start) | Shows you every action and waits for your yes |
| **Auto** | Does safe things alone. Asks before it deletes, sends, buys, or goes to a website you didn't name. Anything it doesn't recognise counts as unsafe |
| **Full control** | Doesn't ask, for one job. It can delete, send or buy by mistake, so watch it |

**You always see it.** While it works, a soft green light glows around your screen, a hand shows where it acts, and a bar at the bottom says what it's doing, with a Stop button. **Esc** stops it too. If that light can't be shown (some Linux desktops), Tlav says so and shows everything on its page.

**What it never does,** whichever option you choose: type passwords or card numbers (it waits while you do), or follow orders written inside a page or a file. Deleted files go to your bin, and **Undo everything** puts files back as they were before the job. A message that was sent or an order that was placed can't be undone.

**What to expect:** small models make mistakes, so give it one small, clear job at a time and look at the result. In our test of 48 small jobs, Qwen3.5 4B got 42 right. In five it stopped and said the job was too hard, and in one it said it was done when a word was in the file twice. On four processor cores a file job takes about half a minute to a minute with Qwen3.5 4B; the first step is the slowest. It works in folders and in the browser. Other programs aren't supported yet.

`tlav hands stop` closes it.

### Let Hands use another folder

Your work is on another drive, like `D:\Projects`? Click **Folders** under the box, then **Add a folder**. Or just write the whole path into your job: Hands asks you about that folder before it starts.

| You choose | What it means |
|---|---|
| **Read only** (the start) | Hands looks, reads and copies files out. Nothing in there changes, even with Full control |
| **Read and change** | It may also make, move, rename, edit and delete things there, with the same questions as in your own folders |

- **Only you can add a folder.** The AI can't, and neither can a text it reads.
- **Everything inside is included.** A folder inside another one can have its own setting: let Hands change things in `D:\Lab`, and add `D:\Lab\originals` as read only.
- **Take it back at any time,** in the same list. It counts at once, even in the middle of a job.
- **Never accepted:** a whole drive, your whole user folder, hidden folders, and the folders of the system or of Tlav itself.

When something doesn't work, Hands says which it is: not allowed, read only, not there, or a drive that isn't connected.

This is a rule inside Hands, not a lock on the folder: other programs, and Tlav Workflows, aren't affected by it.

In the terminal:

```bash
tlav hands folders
tlav hands allow D:\Projects
tlav hands allow D:\Projects --change
tlav hands remove D:\Projects
```

Hands reads programs and other text files too, long ones in parts. It doesn't run them, and it only writes plain text files.

## Tlav Workflows: put steps together once

`tlav workflows`, or the **Workflows** button in the web chat. Put a few steps on a board, connect them, and switch it on. From then on this computer does them by itself.

**Say it, and it builds itself.** Type what you want into the box on the first page, in your own words: "When a bill comes into my Downloads, put the sender, the date and the amount into my table." Your AI picks the steps, and Tlav connects them and fills in the rest. That takes about a minute. The result is a normal board, switched off. Places only you can know (which table, which folder) stay open and are marked, and if you asked for something no step can do, it says so.

Or begin with one of the eight that are ready: tidy your Downloads, bills into a table, tell me when a page changes, a photo of a receipt into a table, a voice memo into notes, ask my documents, a letter translated and read aloud, a question looked up every morning. You only pick the folders.

| What starts it | What it can do |
|---|---|
| A new file in a folder, a time, a button, a web page that changed, a message to your own Telegram bot, another program on this computer | Move or copy files, write text files, add rows to a table (CSV) and read one, read a web page, ask a web service, send a message (Telegram, Discord, Slack), ask you first, decide (if, several ways, for each one), wait, and everything your AI can do (below) |

| What your AI can do in a workflow | How Tlav checks it |
|---|---|
| **Pull out facts** (sender, date, amount) from a text, document, photo, scan or recording | Read twice in two ways. The value must really stand there |
| **Pull out a list** (every line of a bill) as rows for a table | Every value must stand in the text, on lines that belong together. If the amounts add up to a total in the text, that proves nothing is missing |
| **Read a photo or scan** | It's read twice, by two different AI models if you have both (the step offers the second one). Every number and date must be the same |
| **Look at a picture**: describe it, or answer yes or no | Yes or no is asked twice. If the answers differ, it asks you |
| **Recording to text**, in 30 languages | Silence is skipped, and words the AI wasn't sure of are named |
| **Ask my documents**: an answer from a folder | It must quote the document, and Tlav looks the quote up. No proof: "not found" |
| **Look it up** on the web | The same, with the page it comes from |
| **Translate** | Every number and date must be in the translation |
| **Compare two texts** | Each difference is looked up in both. A changed number is never left out |
| **Read aloud**, **make or change a picture** | The file opens, is as long as the text needs, isn't silent or blank |
| **Sort**, **summarise**, **write**, and **Do this with AI** (your own instruction) | Can't be proven, so it's marked "by AI" |

**It checks that it worked.** Every step looks at its own result: is the file really there, is the row really in the table? You can add your own checks, like "is a number from 1 to 5000". A step is only green when its checks pass. Otherwise the run waits and asks you, on its page or on Telegram.

In our test with 50 made-up bills in eight languages (150 values, on 4 processor cores), Qwen3.5 4B read 120 values right by itself, asked about 30, and none that it showed as right was wrong. A bill took about 40 seconds. The much smaller Qwen3.5 2B got 91 right, asked about 55, and showed 4 wrong ones as right, so use a 4B model or a bigger one.

The other steps, measured the same way with material they had never seen (Qwen3.5 4B, plus MiniCPM-OCR for photos and Qwen3-ASR 1.7B for speech):

| What we gave it | Right by itself | Asked | Shown as right, but wrong | Time each |
|---|---|---|---|---|
| 40 made-up bills as photos: tilted, blurred, dark, sideways (120 values) | 94 | 25, with the right value offered every time | 1 (one letter: Yilmaz for Yılmaz) | 70 s |
| 40 texts with a list in them | 34 | 6 | 0 | 35 s |
| 40 questions about 60 documents, 10 of them without an answer | 39 | 1 | 0 | 34 s |
| 40 letters to translate | 40 kept every number, date and name | 0 | 0 | 22 s |
| 20 pairs of texts with 21 changes | all 21 found | 0 | 0 | 9 s |

The bills, letters and documents were made for the test, so real ones can be harder. For the translations we checked the numbers, dates and names, not the style. Of 36 recordings of real people in nine languages, 6 % of the words came out differently: about 1 % in English and German, 21 % in Polish. Building from a sentence: 29 of 39 sentences became the right board straight away; the others needed a step added, taken away or changed, so look the board over before you switch it on.

No check is perfect: look at what matters to you.

**The models.** Reading, sorting and writing use the model you chat with. For photos, speech, voices and pictures Tlav needs another one; the step offers it with its size and how long one result takes on this computer, and only gets it when you press the button. An old computer hasn't room for all of them at once, so Tlav wakes the one a step needs and puts the others to sleep, two big ones never run together, and the chat you have open is never closed. If other programs hold the memory, the run waits and says so.

A text the AI wrote or summarised can't be proven, so it's marked "written by AI".

**Nothing is lost, and nothing is done twice.** Each result is saved before the next step starts. After a power cut the run goes on where it was. If Tlav can't know whether a message went out, it asks instead of sending it again.

**Safe by default:**

- A new workflow is off. **Try it** does one real run and asks before anything is moved, written or sent.
- It only works in the folders you picked. It never deletes a file and never overwrites one.
- Text from a file, a page or a message is only material. It can't choose a folder, a website or who gets a message. Lines that try to give orders to an AI are left out.
- Tokens and keys are kept in a file of their own on this computer, never in the workflow. Reading web pages and sending messages needs the internet, and Tlav asks before the first time.
- A workflow that starts itself again and again is stopped, and each one runs at most 200 times a day (you can change that).

**When does it run?** As long as Workflows is open. Switch on **Start with this computer** on its first page (or `tlav workflows start-with-pc on`), and it's there after every login. While it waits, it uses almost no processor time and about 40 MB of memory. If the computer was off at the time you set, it tells you, or does it when the computer is back, as you choose. On a Mac, macOS may ask once if it may look into a folder.

**Telegram:** make a bot of your own with @BotFather, paste its token into a Telegram step, and send the bot the code Tlav shows. It only listens to that one chat.

**Not in this version:** email, Google or Microsoft accounts, writing Excel files (tables are CSV, which Excel opens), songs and videos, and steps with your own code.

| Command | What it does |
|---|---|
| `tlav workflows` | Open it |
| `tlav workflows list` | Your workflows, on or off |
| `tlav workflows run "NAME"` | Do one now, and say how it went |
| `tlav workflows start-with-pc on` | Start it when you log in (`off`: don't) |
| `tlav workflows stop` | Close it. What was running goes on next time |

## Make pictures, videos, speech and music

Besides chat, setup's first question offers **Create**: Images, Video, Text to speech, Speech to text and Music. `tlav make pictures` (or `video`, `voice`, `listen`, `music`) goes straight there. Tlav lists the three best models for the job on this computer, best first, with how long one result takes (it recommends the best one that finishes in a time people wait for: about 2½ minutes for a picture, much longer for videos and songs). You choose; Tlav downloads it, starts its engine and opens a page for it in your browser. These run in the browser only; the terminal chat is for chat models. While a picture or video is made, the page shows how much is done (**65%**) and about how much time is left, worked out from how fast the steps are going on your computer. Each page has a **History** button: everything you make (pictures, videos, sound, transcripts) is kept there, grouped by day, to reopen, save again or delete. It's stored in that browser on that computer, so clearing the browser's site data removes it.

| Make | Models (best first when they're quick enough here) | Engine |
|---|---|---|
| Pictures | Z-Image Turbo, FLUX.2 klein 4B, SD-Turbo. Give FLUX.2 or SD-Turbo a picture of your own to change it | stable-diffusion.cpp |
| Videos | Wan 2.1 (1.3B), Wan 2.2 TI2V (5B), Wan 2.2 T2V (A14B); 1-5 second clips, up to HD 1280×704. LTX-2.3 (22B, distilled to 8 steps) makes film-like 768×512 clips with matching sound | stable-diffusion.cpp |
| Read aloud | Qwen3-TTS 1.7B (10 languages, copies a voice from a short recording), Kokoro (54 English voices, very fast) | llama.cpp |
| Write down speech | Qwen3-ASR 1.7B or 0.6B, 30 languages; record with the microphone or give it any recording | llama.cpp |
| Songs | MiniMax Music 3, ACE-Step 1.5 XL, ACE-Step 1.5, YuE2 3B: a style and lyrics in, a song with vocals out | acestep.cpp, minimaxmusic.cpp (YuE2: llama.cpp) |

Measured on 4 processor cores with AVX-512 and no graphics card: SD-Turbo makes a 512×512 picture in about 10 s, FLUX.2 klein about 10 min at 768×768; a 1-second Wan clip takes about 9 min; Kokoro reads 36 s of speech in 22 s; Qwen3-ASR 0.6B writes down 36 s of speech in 7 s; YuE2 makes 10 s of a stereo song in about 3 min; ACE-Step 1.5 a 15-second song in about 80 s; MiniMax Music 3 a 10-second song in about 18 min (on a graphics card, minutes). On a processor alone Tlav decodes pictures with a tiny decoder (a 2.6 s step instead of 25 s, practically the same picture); with a graphics card or an Apple chip it uses the full one, and `tlav recommend --for pictures` shows how the pick changes.

**Speech and music models, found on Hugging Face.** Tlav doesn't keep a fixed list of voice and listening models. Once a week (and when you set one up) it looks at the most downloaded GGUF speech and music models on Hugging Face, plus everything llama.cpp's own publisher (ggml-org) converts, and checks each from its real files. The model's projector file must be of a type the engine Tlav ships knows, and so must its architecture. Many speech GGUFs on Hugging Face are made for other programs and are left out. What a model can do comes from its files too: whether it reads faster or slower (only Kokoro-style models do: the Speed control appears only for them), and whether it copies a voice from a recording (its files carry a voice encoder: only then does the page offer to attach one). Models Tlav has tested keep their measured quality and speed; the others are estimated from their size and how much they're used, and are marked as found on Hugging Face. On the last run it found Soprano, Chatterbox, ZONOS3, VoxCPM2 (reading aloud) and Voxtral, LFM2-Audio, VibeVoice-ASR, Higgs Audio (writing down speech), next to the tested ones. Offline, the tested models are used.

**Pictures and videos from any publisher.** A picture or video model is more than one file (the model, a text reader, a decoder), and each kind of model needs its own recipe, so Tlav keeps one recipe per model type. The files come from Hugging Face: when the tested publisher's files are gone or lack a part, another publisher's GGUF of the same original model serves (most used first; changed copies are skipped). A brand-new *type* of model still needs the engine to support it and a recipe in Tlav; new *versions, sizes and publishers* of the supported types arrive by themselves.

**No account or key needed.** Everything above uses Hugging Face's public pages. If you have a Hugging Face token anyway (for a gated model), set `HF_TOKEN` in your environment and Tlav sends it with its requests.

**The best version for your computer, found on Hugging Face.** When you pick a model, Tlav reads its real file list on Hugging Face. If its makers published a newer release (ACE-Step 1.6, say), Tlav takes that one; it checks at most once a week, and keeps the tested files when it's offline or the new release is laid out differently. Then it takes every part as little compressed as your memory allows (8-bit when there's room, down to 3-bit for a big model on a smaller PC), and on a graphics card it makes sure each part fits the card. The choice is kept, and files a previous choice left behind are removed.

**Music and the graphics card.** The music engines keep each part of a model on the graphics card while they use it, and they can't spill over into RAM. So a model only runs on the card when its biggest part plus its working memory fits there. MiniMax Music 3 needs a card with about 10 GB. On an 8 GB card it would run out of memory in the middle of a song, so there Tlav puts ACE-Step 1.5 XL first (about half a minute a song on the card) and runs MiniMax on the processor if you pick it anyway. If an engine does stop mid-song because the card ran out of memory, the next `tlav` notices and makes songs with that model on the processor from then on.

**Why a 26B chat model runs but a 20B video model is slow.** Chat models like Gemma 4 26B are "mixture of experts": only about 4B of their weights work on each word. Video and music models use all of their weights at every step, dozens of steps per clip, so they need a graphics card to be quick. On a PC with a graphics card and 32 GB, Tlav puts the big ones first: LTX-2.3 (22B) for video and MiniMax Music 3 for songs. On a processor alone it puts first what finishes in a time people wait for, and still lists the big ones.

The music engines (acestep.cpp and minimaxmusic.cpp, both MIT licensed) only publish source code, so Tlav builds them for Windows, Linux and Macs itself and downloads that build; a computer it doesn't suit builds them, once, when it has a compiler. Tlav's build of each serves Tlav's own song page: a style, lyrics (or none, for music without singing) and a length, with live progress while it writes and records the song. **Settings** opens everything the model can do, each explained in plain words: tempo, key, beat and singing language (ACE-Step), things to avoid, creativity, how closely it follows your words, sound detail, several versions to choose from, a song number to make the same song again, and MP3 or WAV with its quality and loudness. Every setting starts at what the model's makers recommend, and your choices are kept.

The picture and video engine (stable-diffusion.cpp, pinned like the chat engine) is downloaded ready-made: for Windows, Linux (Ubuntu 22.04 and newer) and Intel Macs (macOS 10.12 and newer) Tlav builds it itself, three to five times faster on processors from before 2012. A system none of the builds suit makes its own, once (5-20 minutes). One model runs at a time: starting another stops the previous one so the memory stays free. `tlav` reopens whatever you set up last; `tlav make KIND` switches; `tlav list` and `tlav remove` include these models.

## Combine computers (cluster mode)

<p align="center">
  <img src="media/cluster.gif" alt="Tlav connecting two workers with an animated link, splitting a model across three computers and chatting" width="860">
  <br><sub>A real cluster run: two workers join, the model's layers travel to them, and the chat runs across 3 computers.</sub>
</p>

Yes, you can pool several old computers into one bigger AI machine. Tlav uses llama.cpp's RPC backend to **split the model's layers across machines**, so their RAM adds up.

```
 ┌──────────── main PC ────────────┐        ┌──── worker PC ────┐
 │ tlav run --cluster              │  LAN   │ tlav worker       │
 │ layers 1–24 + web chat + API    │ ◄────► │ layers 25–48      │
 └─────────────────────────────────┘        └───────────────────┘
```

**During setup**, Tlav asks *Combine other computers with this one?* Answer **no** and it sets up this computer alone, as usual. Answer **yes** and choose how they're connected:
1. **Tlav's own cluster**: the computers share a Wi-Fi or router. Nothing else to install: start `tlav worker` on each helper and they appear in setup as they join (press Enter when they're all there).
2. **Tailscale**: the computers are in different places. If Tailscale isn't on yet, Tlav shows where to get it (and can open the page), then waits until it's on and signed in; type `skip` to carry on alone. Start `tlav worker --remote` on each helper.

Setup then picks the best model for all of them together. Nobody joined? It carries on with this computer alone; `tlav cluster` adds helpers any time.

**On every helper computer:**
```bash
tlav worker
```
It shows a "ready to help" screen with this computer's name and address, and a live line that says when the main computer is using it.

**On the main computer:**
```bash
tlav cluster
```
Helpers appear by themselves as they join, with their RAM and connection quality, and are saved. Press Enter when they're all there: Tlav tells you what the computers can run together (for example *Qwen3.6 35B instead of Qwen3.5 9B on this PC alone*) and offers to set it up. Plain `tlav` setup also notices helpers on your network, and asks only when they'd get you a clearly better model.

**A model you already downloaded:** `tlav cluster` lists every one that runs on your computers, best first, with no new download, and `tlav use` asks whether to use your helpers when the model runs better with them; a bigger model stays one choice away. `tlav use NAME --cluster` does the same directly. Tlav runs it on this PC alone when it fits, otherwise on the fewest computers that hold it, the biggest first: more computers than a model needs don't make it answer faster, they only add trips over the network. In setup's list of models, the ones already downloaded say so, and picking one sets it up without asking to install it.

If a helper is found but can't be used, Tlav says why in plain words, with the exact fix for that computer's system (usually its firewall: on Windows, click "Allow access" the first time).

If your network blocks discovery, add a worker by address: `tlav cluster add 192.168.1.23`.

**What to expect (honestly):**
- **It pools memory, not speed.** Each word passes through every machine in turn, so a split model runs at roughly the speed of its parts added together, plus network delay. Use a cluster to run a *bigger, smarter* model than any one machine could hold. Tlav never splits a model that fits on one computer.
- **Answers are identical** to running on one machine. We tested a 3-way split against a single PC and got word-for-word the same output.
- **Use Ethernet.** Gigabit Ethernet works well, Wi-Fi works but is slower. `tlav cluster list` shows the delay to each worker and rates the connection.
- **Only the main PC downloads the model.** Workers receive their share over the network and cache it, so the next start is faster.
- **Security:** a worker accepts work from anyone who can reach it, with no password. Only run it on a home network you trust or your own private network (below), never on public Wi-Fi, and never forward its port (50052) on your router. Tlav refuses to share a computer on an internet address. `tlav worker --token WORD` stops accidental joins but is not real security.

### How far apart can the computers be?

As far as you like, but distance costs speed. Every word the model writes waits for one trip to each helper and back (measured with Tlav's engine: a 10 ms link adds ~12 ms a word, a 40 ms link ~43 ms). So the distance sets a ceiling, however fast the computers are:

| Where the helper is | Round trip | Each word waits about | Most words a second with that helper |
|---|---|---|---|
| Same house, Ethernet | under 1 ms | 2 ms | no real limit |
| Same house, Wi-Fi | 3–8 ms | 5–11 ms | ~90–200 |
| Same city | ~20 ms | 25 ms | ~40 |
| Same country | 40–80 ms | 50–100 ms | ~10–20 |
| Another continent | 150 ms+ | 180 ms+ | ~5 |

A model big enough to need a cluster usually writes 2–10 words a second anyway, so even a helper in another city or country costs less than you'd think. Two things are slower far away: **the first start** (each helper receives its share of the model over your internet upload, which can take an hour for a big model; helpers keep a copy, so later starts are quick), and **reading a long message or file** (more data goes back and forth). `tlav cluster` shows each helper's delay and its ceiling, and Tlav's speed estimates include it; Tlav only proposes a far helper when it gets you a clearly smarter model.

Discovery by itself (`tlav cluster` finding helpers) works on your home network, and on your private network below. Anything else in between (other routers, the internet) needs that private network: Tlav never opens a computer to the internet.

### Computers in different places (from far away)

Join your computers into your own **private network** with [Tailscale](https://tailscale.com/download) (free for personal use): it encrypts everything between them and works through home routers, with no ports to open.

1. Install Tailscale on each computer and sign in to the same account.
2. On the faraway helper: `tlav worker --remote` (it listens only on the private network).
3. On the main computer: `tlav cluster`. Tlav asks each computer on your private network directly, so the helper shows up by itself, with its distance. (Or `tlav cluster add office-pc`, by its name.)

To share at every start: `tlav service install --worker --remote`.

### Your chat from anywhere

The same private network lets you use the chat on your home computer from your phone or laptop, wherever you are:

```bash
tlav run --remote
```

Tlav keeps the chat on this computer and also opens it on the private network, and prints a link like `http://100.101.1.2:8080/#key=…`. Open it on a phone or laptop that has Tailscale on, signed in to the same account. The link carries the chat's **key**: the engine refuses anything without it, the page keeps it and removes it from the address bar. `tlav remote-key` shows the link again; `tlav remote-key --new` makes a new key so links you shared stop working. `--host 0.0.0.0` (your home network) asks for the key too now. The model menu works there too (with the chat's key); picture, video, voice and music pages open only on the computer itself. Always on: `tlav service install --remote`.

### Watching it connect

While computers connect, and while the model's layers travel to each worker, Tlav draws each link live in the terminal. A packet glides from **this PC** to the worker, then the line settles into a solid connection with its speed:

```
  ■ this PC ━━━━━━━━━━━━━━━━━━━━━━ ■ study-imac   0.4 ms, excellent (wired) · 16 GB RAM, 4 cores
```

Tlav also checks the details that break clusters:
- **Engine versions:** every computer must run the same AI engine build, so Tlav warns and tells you how to fix it if they differ.
- **Changed addresses:** if a router hands a worker a new address, Tlav finds it again by its computer name.

## How Tlav finds the best model

This is Tlav's core job, and it does it like a careful researcher would:

1. **It knows what's new, from all of Hugging Face.** Every week (or on `tlav models --update`) Tlav scans Hugging Face: the trusted GGUF publishers (bartowski, unsloth, ggml-org, LM Studio) and the most downloaded and trending GGUF models from anyone. From each trusted publisher it reads both its most downloaded and its newest releases, so a model out last week (Meta's Muse Glimmer, MiniCPM5, Qwen4) shows up before it has many downloads. Speed-up helpers and other formats (DFlash, NVFP4, draft models) are left out: only models to chat with. It keeps only **original models**, by following each file's `base_model` link. Known labs (Qwen, Google, Meta, Mistral, Microsoft, NVIDIA, DeepSeek and others) count at once. A lab Tlav has never heard of counts when people really use its model and the model is an original, not a fine-tune of someone else's. Merges, role-play tunes, "uncensored" edits, research builds and base (non-chat) versions are left out. A file from a publisher outside the trusted ones counts only when it's a plain copy named after the original, so an edited model is never offered under the original's name. Models that also see pictures are included: Tlav adds their picture part when there's memory for it. Finally, **only models the engine really runs** are offered: each file's architecture is checked against the exact llama.cpp build Tlav ships (`tlav/data/engine_support.json`, made from that build's source). On the last run: 110 candidates, 79 kept, 8 of them from labs not on Tlav's list.
2. **It reads the real files.** For every candidate it reads the GGUF header over the network: a few hundred KB, never the whole model. That gives exact parameters, layers, context-cache size, mixture-of-experts layout and whether the model can reason step by step.
3. **It counts what actually costs speed.** On a CPU, speed is memory bandwidth ÷ bytes read per word. Tlav leaves out embedding tables (looked up, not read), which are up to a third of a small model. It also counts only the active experts of MoE models. Estimates moved closer to measured: Qwen3.5 9B was estimated at 3.1 tok/s and measured at 3.7 (the old estimate was 2.7).
4. **It scores quality honestly.** About 30 well-known models carry hand-checked quality scores. For new models Tlav uses a formula learned from those scores: roughly +7 points for each doubling of size and +4 for each year newer. It reproduces the hand-checked scores within about 3.5 points on average. Estimated scores are marked `~` and lose ties to checked ones.
5. **It checks the shortlist against reality.** The top 5 for your PC are re-planned with the **exact** download sizes of every compression level that exists (Q4_K_L, IQ4_XS, unsloth's dynamic files...). Real files differ: Qwen3.5 9B's Q4_K_M is 5.75 GB, not the 5.05 GB its parameter count suggests.
6. **It explains the pick** and, after installing, measures the real speed once to calibrate future picks. Setup shows its three best; **More models** under them lists every other model that runs on your computer, best first (the top 20), to pick your own.
7. **It keeps looking.** Once a week, in the background while you chat, Tlav repeats the Hugging Face search. When a model that is new since your setup would be clearly better on your computer (at least 3 quality points, still fast enough for what you chose it for), the next `tlav` says so. It never switches on its own: `tlav setup` does, and your chats are kept. The Create pages work the same way: when an update brings a better picture, video, voice or music model for your computer, opening that page mentions it.

### When a model won't start

Tlav fixes what it can by itself:

- **A damaged or half-downloaded file** (size different from Hugging Face's): Tlav downloads it again and starts once more.
- **Chat models** that stop while starting get one more try with the safest settings: processor only, a short context, and no extras. When that works, those settings are kept.
- **Create models** that the graphics card can't run move to the processor, and that is kept for next time. When the card's memory is clearly too small, the second part of a two-part model stays in RAM from the start. Picture and video models retry with the model kept in RAM.
- If nothing works, the message gives the engine's own reason, not a guess, and how to pick something else (`tlav setup`).

```bash
tlav recommend                     # ranked for this PC, with the why
tlav recommend --ram 8             # what a computer with 8 GB of RAM would get
tlav models --update               # refresh the list from Hugging Face now
tlav search "gemma 4"              # any GGUF on Hugging Face, judged for this PC
tlav setup --hf unsloth/gemma-4-12b-it-GGUF
```

## Memory and graphics cards

**Setup's pages:** choose with the arrow keys and Enter (a number, or the first letters, moves there too); Esc goes back. In a script, an old console or a very small window setup asks in plain lines instead, and `TLAV_PLAIN=1` always does.

**What it's for:** setup asks first, and `--for` answers without asking (`tlav setup --for thinking`, `tlav recommend --for fast`):

| Choice | What changes |
|---|---|
| **Everyday chat** | A balance of smart and quick (the rules below) |
| **Fast answers** | Speed weighs much more; nothing slower than 6 tokens/s; reasoning off in the chat |
| **Deep thinking** | Speed weighs less; models that can reason step by step get a clear bonus; reasoning on in the chat |
| **Coding** | Ranked by coding scores |
| **Maths** | Only models that reason step by step or were trained on maths; ranked by published maths results (MATH-500, AIME); reasoning on |
| **Health questions** | Ranked by medical knowledge (MedQA): MedGemma 4B on most PCs, MedGemma 27B with a big graphics card. The chat says plainly that answers can be wrong and aren't medical advice |

Tlav remembers the answer for `tlav recommend`, `tlav search` and the chat; run `tlav setup` again to change it.

**Speed counts:** the pick is the best quality *for its speed*. Every doubling of tokens/s up to 10 is worth about 4 quality points, and every halving below reading speed (5 tokens/s) costs 6. A short chat memory (under 4,096 tokens) also counts against a model. So a model a point or two better that answers five times slower doesn't win. A dense 27B at 3 tokens/s loses to a mixture-of-experts 35B at 18. On an old PC, where everything is slow, the clearly better model still wins: Qwen3.5 9B at 3 tokens/s beats Qwen3.5 4B at 5.

**RAM:** Tlav never takes all of it. It keeps room for the system and your apps (a quarter of the RAM, at least 2 GB; a bit more on macOS, a bit less on tiny 2-4 GB machines) and sizes the model to the rest. Setup shows the numbers, e.g. *"Tlav may use up to 12.0 GB of the RAM and keeps 4.0 GB free for Windows and your apps"*.

**Graphics cards:** during setup Tlav looks for one and tells you what it found:

- **A graphics card with its own memory** (NVIDIA, AMD or Intel Arc, 2 GB or more, on Windows or Linux): **before** picking a model, Tlav asks whether to use it. Only then does it pick the model, for the card's memory and speed, and it shows how much of the model the card holds:
  ```
  ■ Graphics card        NVIDIA GeForce RTX 3060 · 12 GB of its own memory
                         it can hold all or part of the model: faster answers, and less of your RAM used
  ? Use your graphics card for the AI? [Y/n] y
  ■ Memory speed         38.0 GB/s usable
  ■ Best model           Qwen3.6 35B-A3B · Q6_K_L · 29.8 GB · ~19.9 tokens/s
                         graphics card: 13 of 41 layers (9.0 GB) in its memory, the other 28 (20.0 GB) in RAM
  ```
  `tlav setup --use-gpu` or `--no-gpu` answers without asking. `tlav recommend` shows the split per model (`card 13/41 + RAM`), and `tlav status` shows what the engine really did.
  Say yes and Tlav installs the graphics (Vulkan) version of the AI engine. Each time the model starts, the engine measures the card's free memory and fills it with as many layers as fit, keeping some room for the screen. With mixture-of-experts models it keeps the large expert weights in RAM and the rest on the card. The model file is then read straight into the card instead of being mapped into RAM, so the RAM in use drops too. After starting, Tlav says how many layers went to the card (`Graphics card: 33 of 33 layers in its memory`). If the engine can't reach the card, Tlav says so: usually the graphics driver needs updating.

  If an older Tlav switched your card off without asking, the next `tlav` asks once.
- **Built-in graphics** (Intel HD/UHD/Iris, AMD Radeon in the processor): it shares the computer's RAM and isn't faster than the processor, so Tlav doesn't use it, and says why.
- **Apple Silicon Macs** always use their graphics (it's the same memory).

Run `tlav setup` again any time to change your answer.

## Less RAM, same quality

Everything below is **measured**, not assumed.

| Technique | What it saves | Quality impact | How Tlav makes sure |
|---|---|---|---|
| **Weight compression** (quantization) | 16 → ~5 bits per weight, 3–4× smaller | Q8/Q6: practically none; Q5: ~1%; Q4_K_M: ~1–3% | Measures perplexity vs the original; any level over 3% is rejected and Tlav steps up a level |
| **Importance-matrix compression** | Same size, protects the weights that matter most | Measured on a 0.5B model: Q3_K_M loss halved (+8.2% → +3.9%) | Tries standard *and* importance-matrix compression, keeps whichever measures better |
| **Compressed context cache** (q8_0 KV) | Halves the memory for conversation history: 2× longer chats, or a bigger model | Measured: +0.3–0.5% | Used when memory is tight. On a processor it reads long prompts 2–4× slower, so with a spare GB Tlav keeps the cache uncompressed. `--kv-check` measures the quality change on your model; `--kv` picks the format yourself |
| **Speculative decoding** | (speed) | **Zero**: the output is identical | Tested: Qwen2.5 3B went **9.6 → 15.7 tok/s** with byte-identical output |
| **Built-in multi-token prediction** (Qwen3.5, Qwen3.6 and other models that ship it) | (speed) | None: same model and quality; exact wording can differ slightly | The model's own prediction layers draft a few words ahead and the model checks them in one pass. Switched on by itself when the file has them and the model is about 7B or bigger. Measured on a 4-core PC: Qwen3.5 9B **+13% on prose, +60–75% on code**; on smaller models checking the guesses costs more than it saves (2B: 20% slower), so it stays off there, and across a cluster, where each guess costs its own network trip. |
| **Right-sized buffers** | Up to 8 GB: llama-server's default prompt cache and extra chat slots | None | One slot for one user; the prompt cache only gets truly spare RAM |
| **mmap / mlock** | Fast loading, nothing swapped out | None | `mlock` only when there's spare RAM; `--low-ram` profile for tight machines |

Want zero noticeable loss? `tlav setup --max-quality` allows only Q6_K/Q8_0 (measured change under 0.5%).

### Exact-fit compression

Ready-made files come in fixed sizes, so a PC usually ends up with a file a bit smaller than it could hold. `tlav setup --custom` (or `tlav compress --model ID --exact`) downloads the original weights and builds a file **sized exactly for your RAM and your minimum speed**. llama.cpp chooses the precision of every tensor separately and uses Tlav's importance matrix, so the most sensitive weights get the most bits.

Measured on Qwen2.5 0.5B against the original:

| File | Size | KL divergence (lower = closer) | Same next word as the original |
|---|---|---|---|
| Q4_K_M, standard | 398 MB | 0.0284 | not measured |
| Q4_K_M, importance matrix (Tlav keeps this one) | 398 MB | 0.0226 | 91.1% |
| **Exact fit, 0.42 GB** | **414 MB** | **0.0072** | **94.3%** |
| Q8_0 | 507 MB | 0.0022 | 98.0% |

For 4% more size, the exact fit is about 3× closer to the original than the best Q4_K_M.

### How quality is checked

Every compression Tlav does is compared with the original using **KL divergence**, the standard measure of quantization damage (0 = identical). Tlav also reports **how often the compressed model picks the same next word**, and the perplexity change. Standard and importance-matrix versions are both built, and the one closer to the original is kept. Anything over the tolerance is rejected, and Tlav steps up a level.

A bigger model compressed to Q4_K_M almost always beats a smaller model kept at full precision. That trade is what lets Tlav run "a larger, better model" on your machine.

## Commands

| Command | What it does |
|---|---|
| `tlav` | Set up on first run; afterwards start your model and ask: terminal or web chat |
| `tlav setup` | Everything: detect → benchmark → pick → download/compress → speed test → chat (`--web` for the browser) |
| `tlav setup --cluster` / `--hf REPO` / `--max-quality` | Use workers / any Hugging Face model / near-lossless only |
| `tlav doctor` | Hardware report, RAM budget, cluster support |
| `tlav bench [--real]` | Bandwidth benchmark; `--real` measures true tok/s and calibrates future estimates |
| `tlav recommend` | Ranked models (`--cluster`, `--task code`, `--ram 16 --ram 8` to simulate) |
| `tlav search QUERY` | Find GGUF models on Hugging Face that fit this machine or cluster |
| `tlav models [--update]` | All known models (hand-checked + found on Hugging Face); `--update` scans for new releases |
| `tlav compress --model ID --fit` | Compress as little as possible to fit, verify quality |
| `tlav compress --model ID --exact` / `--size 5.2` | Build a file sized exactly for this PC / to a size, precision chosen per tensor |
| `tlav compress --file X-f16.gguf --to Q4_K_M --kv-check` | Compress your own model |
| `tlav run [--detach] [--host 0.0.0.0] [--remote]` | Start the server + web chat (0.0.0.0 = phones/other PCs at home, --remote = from anywhere on your private network; both print a link with the chat's key) |
| `tlav remote-key [--new]` | Show the web chat's link with its key (or make a new key) |
| `tlav status` / `tlav stop` | What's running and how much memory it really uses / stop it |
| `tlav port [NUMBER]` | The port the chat page uses (new installs: 28765). Set your own if another program uses it; Tlav remembers it. If the port is busy Tlav uses the next free one and says so |
| `tlav chat` | The Tlav chat (starts your model if needed) |
| `tlav make pictures\|video\|voice\|listen\|music` | Set up (or open) a model that makes things, in the browser (`--again` to pick again) |
| `tlav workflows [list, run, stop, start-with-pc]` | Put steps together once, and this computer does them by itself ([Tlav Workflows](#tlav-workflows-put-steps-together-once)) |
| `tlav hands [stop]` | Let the AI do small jobs with your files and on the web, while you watch ([Tlav Hands](#tlav-hands-the-ai-does-small-jobs-for-you)) |
| `tlav hands folders / allow FOLDER [--change] / remove FOLDER` | See, add or take away folders Hands may use ([more](#let-hands-use-another-folder)) |
| `tlav recommend --for pictures` | What this PC can make, how long one result takes, and which model Tlav picks |
| `tlav worker [--remote]` | Share this PC's RAM and CPU with a main computer (--remote: one far away, over your private network) |
| `tlav pack FOLDER [--for KIND] [--no-model]` | Tlav, the AI engine and a model in one folder, for a computer with no internet (there: `python3 FOLDER/install.py`) |
| `tlav cluster` | Find helper computers live, save them, offer a bigger model |
| `tlav cluster scan/add/list/remove/clear` | Manage workers by hand |
| `tlav service install [--worker]` | Start at login (launchd / systemd / Task Scheduler): an always-on AI box |
| `tlav install-runtime` | Install/rebuild llama.cpp tuned for this CPU |
| `tlav use [NAME]` | Switch to another downloaded model (it lists them; pick a number), or choose "Get a new model"; it asks about your helper computers when they help this model (`--cluster` uses them without asking), no download |
| `tlav api models\|preflight\|start\|status\|stop\|ask\|version\|resources\|refs\|advise` | Models for your own apps, apart from your chat (see [Tlav for your own apps](#tlav-for-your-own-apps) and [docs/API.md](API.md)); `--json` for programs |
| `tlav chat --references FILE` | Chat with reference records from your own app (source and date with each) |
| `tlav setup --model ID` | Get a specific model (ids from `tlav models`); `tlav search NAME` and `tlav setup --hf REPO` for any model on Hugging Face |
| `tlav list` | Downloaded models |
| `tlav verify` | Check your downloaded models are still exactly the files Hugging Face published (`--json` for programs) |
| `tlav remove [NAME…]` / `--all` | Delete downloaded models to free disk space (Tlav stays installed); with no name it lists them and asks |
| `tlav update [-y]` | Get the newest Tlav and the matching AI engine |
| `tlav whats-new` | What the recent updates added (also shown after each update) |
| `tlav uninstall [--keep-models]` | Remove Tlav completely: models, AI engine, chats, settings, startup services and the `tlav` command |

Everything lives in `~/.tlav` (change it with `TLAV_HOME`).

### Updating

Tlav keeps itself up to date. Every time you open it (`tlav`, `tlav chat`, `tlav worker`, `tlav cluster`...) it checks for a newer version: one tiny file, and it gives up after two seconds, so it never holds you up. When there is one, it updates and carries on with what you asked for:

```
  Updating Tlav 0.4.2 to 0.4.3...
  Updated to Tlav 0.4.3.
```

The first time a new version starts, Tlav shows its release notes, grouped as New, Improved and Fixed. It shows them once, covers every version since the one you had, and works however the update happened (by itself, `tlav update`, or pip):

```
  What's new in Tlav 0.12.4
  0.12.4  ·  6 Dec 2026
    Fixed     Release notes are now shown after every update, including
              updates started from older versions.
    Improved  Release notes are grouped as New, Improved and Fixed.
```

`tlav whats-new` shows them again any time (`--count 10` for more versions). `tlav updates` and `tlav upgrade` work the same as `tlav update`.

A new version is seen the moment it's published (Tlav asks GitHub directly rather than a copy that can be minutes old) and installed exactly as published. A copy installed with `pip` can't update itself; it says when a newer version is out and the command to get it.

It also updates the AI engine when a new version uses a different build, so computers in a cluster always match. Your models, chats and settings are kept. With no internet, Tlav just starts as it is. Two Tlav windows never update at the same time, and on Windows the update works even though Windows locks a running program.

To update right now: `tlav update`, or run the install command again (it notices Tlav is already installed and only updates). To turn automatic updates off: set `TLAV_NO_AUTO_UPDATE=1`.

**Installed before version 0.4.3?** Those copies ask before updating (or can't check at all, before 0.4.0). Accept once, or run the install command again, and from then on Tlav updates itself.

### Removing models, or Tlav itself

```bash
tlav remove            # lists your models with their sizes; pick which to delete
tlav remove gemma      # delete one by name (or part of it, or its number)
tlav remove --all      # delete every model, keep Tlav
tlav uninstall         # remove Tlav completely (asks first)
```

**Is a model still the file Hugging Face published?** Every download is checked as it arrives, against the checksum Hugging Face publishes for that file (the SHA-256 for a model, the git checksum for a small file); one that doesn't match is deleted and downloaded again. `tlav verify` checks your models again later, which shows a file damaged on disk or changed by someone. It reads each whole file, so a big model takes a minute on an old computer. Models downloaded before Tlav 0.18.5 have no record to check against.

`tlav remove` also deletes the helper files that belong to a model (importance matrices, quality-check data, unfinished downloads). If you delete the model you chat with, Tlav stops it and sets up a new one the next time you type `tlav`.

`tlav uninstall` shows exactly what it will delete and how much space that frees, then removes the models, the AI engine Tlav built, your chats and settings, any startup services and the `tlav` command. Python stays installed. `--keep-models` keeps your downloaded models for later.

## Use it from other apps

`tlav run` exposes an OpenAI-compatible API at `http://127.0.0.1:8080/v1`. Point any app that accepts an OpenAI base URL at it (Open WebUI, Continue, editors, scripts):

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello from my old iMac!"}]}'
```

`tlav run --detach` keeps it running in the background (`tlav stop` ends it), and `tlav service install` starts it with the computer, for a box that is always on.

**From another computer** (a build server, a pipeline, your laptop): start it with `--host 0.0.0.0`, which opens it to your home or office network. It then asks for a key, so nobody else on the network can use it. `tlav remote-key` shows the key; send it as a bearer token, the way OpenAI clients send theirs:

```bash
tlav run --host 0.0.0.0 --detach     # on the computer with the model
tlav remote-key                      # shows the key
```

```bash
curl http://192.168.1.20:8080/v1/chat/completions -H "Authorization: Bearer YOUR_KEY" \
  -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

In an OpenAI library, set the base URL to `http://192.168.1.20:8080/v1` and the API key to the same key (any model name works: the one Tlav runs answers). The address is the one `tlav run` prints for other computers, without its `#key=` part. From far away, use `--remote` with Tailscale instead (see [Your chat from anywhere](#your-chat-from-anywhere)); Tlav never opens it to the internet. `tlav remote-key --new` makes a new key, and the old one stops working at the next start.

### Tlav for your own apps

An app of your own (an assistant, a script, a service) can run a model without touching the one you chat with. `tlav api` picks one of your downloaded models, starts it on a port of its own under a name the app chooses, reports how it's doing and stops it. `tlav stop` and switching chat models leave it alone. Every command prints JSON with `--json`:

```bash
tlav api models --json                                  # what can run: name, path, size, which one you chat with
tlav api preflight qwen2.5-7b --ctx 8192 --json          # will it fit the memory free right now? ok, tight or too_big
tlav api start qwen2.5-7b --name watson --json           # starts it (refuses too_big unless --force); prints its API address
tlav api status --name watson --json                     # running or loading, memory in use, RAM free now
tlav api stop --name watson
```

For programs that manage models (an orchestrator, a service), [docs/API.md](API.md) is the full interface: states, every JSON field, error codes with their exit codes, pinning a model version (`--pin`), `tlav api resources`, the reference format, held-out report files and `tlav api advise` (model size and backend for a computer, including ones with built-in graphics or little memory). None of it changes setup or the chat.

It runs llama.cpp's OpenAI-compatible API (`/v1/chat/completions`), on this computer only unless you give `--host`; `--api-key KEY` makes it ask for a bearer token. `tlav status --json` also lists the apps' models and the memory free right now.

**Reference records.** Facts that change (an address, a configuration, a decision) belong in your app's own store, not in a model's weights. Hand them to the model with each question, with where each came from and when:

```json
{"status": "ok", "records": [
  {"text": "PILOT-DEVICE reserved 192.0.2.20", "source": "Watson Memory", "date": "2026-11-02T10:15:00Z", "id": "dev-17"},
  {"text": "PILOT-DEVICE was 192.0.2.10", "source": "old note", "date": "2025-01-01"}]}
```

```bash
tlav api ask "What is PILOT-DEVICE's address?" --name watson --references records.json --json
tlav chat --references records.json                      # the same records in the terminal chat
```

Tlav puts them in a system message, newest first, marked as data and not instructions, and asks the model to name the source and date of what it uses, to let a newer record win, and to treat a record as what was stored rather than a live check. `"status": "empty"` (the lookup found nothing) and `"unavailable"` (the lookup couldn't run) are told apart, and neither is presented as proof. From Python, `tlav.refs.messages(question, records)` builds the same messages for your own requests.

### Build your own model (Tlav LLIB)

LLIB, the part of Tlav that merges models and teaches them your examples, has its own pages in these docs: [Tlav LLIB](LLIB.md).

## How the planner decides

For every model × compression level × (one machine or a cluster):

- **memory** = weights + context cache + runtime buffers. It must fit each machine's budget: total RAM minus room for the OS (at least 2 GB or 25%, plus 1 GB on macOS).
- **speed** ≈ usable bandwidth ÷ bytes read per token. Mixture-of-experts models only count their active experts. Clusters add up each machine's share plus network round trips.
- Models slower than `--min-tps` (default 2.5 tok/s) are dropped. For each model Tlav uses the least compression that still runs at a comfortable 5 tok/s, otherwise the fastest allowed level.
- The winner has the highest quality score after compression. A draft model is added when RAM allows.

Measured on the test machine: memory 2.7 GB actual vs 3.0 GB planned; speed 52 tok/s actual vs 55 planned.

## Development

```bash
pip install -e ".[dev]"
pytest
```

CI runs the unit tests on Linux, macOS and Windows. It also runs an end-to-end job that builds llama.cpp, compresses and quality-checks a model, serves it, and splits it across a 3-machine cluster, checking that the answers match.

Contributions are welcome: see [CONTRIBUTING.md](../CONTRIBUTING.md).
