# Security

Thank you for helping keep Tlav and the people who use it safe.

## Report a problem privately

Please don't open a public issue for a security problem. Report it privately on GitHub instead:

**[Report a vulnerability](https://github.com/ArhaanDev24/Tlav/security/advisories/new)**

Only you and the maintainer see the report. If that page doesn't open for you, open an ordinary issue that says only that you have a security problem to report, with no details, and you'll be given a private way to send them.

A good report says:
- what the problem is and what someone could do with it
- the Tlav version (`tlav --version`) and your system
- the steps to make it happen

You'll get a reply in the report itself, and you'll be credited in the fix unless you'd rather not be.

## Which versions get fixes

Only the newest Tlav. It updates itself when you open it, and `tlav update` gets the newest one now.

## What counts

Anything in this repository, for example:
- the install scripts (`install.sh`, `install.ps1`) and the npm package `tlav-ai`
- downloads of models and AI engines, and the checks on them
- `/read` and `/search`: getting past the limits on what they open or send
- Tlav Workflows: a file, page or message that makes it do something the person didn't set up, or a key that gets out
- the web chat and the app interface (`tlav api`), which listen on your own computer
- the remote key that lets phones and other computers use the web chat
- clusters (`tlav worker`, `tlav cluster`) and LLIB
- the website, tlav.online

A model saying something wrong or harmful is a problem with that model, not a security problem in Tlav. Please report it to the model's makers.

## What Tlav checks for you

- **Models:** every file Tlav downloads from Hugging Face is checked against the checksum Hugging Face publishes for it (the SHA-256 for a model, the git checksum for a small file). A file that doesn't match is deleted and never used. `tlav verify` checks your downloaded models again at any time.
- **AI engines:** each download is checked against the SHA-256 GitHub lists for it.
- **Install scripts:** their checksums are in [SHA256SUMS](SHA256SUMS), on GitHub, a different server from the website. The [README](README.md#install) shows how to check a script before you run it.

What these checks don't cover: the install scripts install the newest Tlav from this repository over HTTPS, and models are only as trustworthy as the people who published them. Pick models from publishers you trust.
