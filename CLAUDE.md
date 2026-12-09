## gstack (REQUIRED — global install)

**Before doing ANY work, verify gstack is installed:**

```bash
_GS=""
for _D in "${GSTACK_ROOT:-}" "$HOME/.claude/skills/gstack" "$HOME/.codex/skills/gstack" "$HOME/.factory/skills/gstack" "$HOME/.kiro/skills/gstack" "$HOME/.config/opencode/skills/gstack" "$HOME/.slate/skills/gstack" "$HOME/.cursor/skills/gstack" "$HOME/.openclaw/skills/gstack" "$HOME/.hermes/skills/gstack" "$HOME/.gbrain/skills/gstack" "$HOME/.copilot/skills/gstack" "$HOME/.gemini/antigravity-cli/skills/gstack" "$HOME/.gemini/skills/gstack" "$HOME/.gstack/repos/gstack"; do
  [ -z "$_GS" ] && [ -n "$_D" ] && [ -d "$_D/bin" ] && _GS="$_D"
done
[ -n "$_GS" ] && echo "GSTACK_OK: $_GS" || echo "GSTACK_MISSING"
```

If GSTACK_MISSING: STOP. Do not proceed. Tell the user:

> gstack is required for all AI-assisted work in this repo.
> Install it:
> ```bash
> git clone --depth 1 https://github.com/garrytan/gstack.git ~/.claude/skills/gstack
> cd ~/.claude/skills/gstack && ./setup --team
> ```
> Then restart your AI coding tool.

Do not skip skills, ignore gstack errors, or work around missing gstack.

Using gstack skills: After install, skills like /qa, /ship, /review
and /browse are available. Use /browse for all web browsing (Aside first, the bundled gstack browser as fallback).
Use the resolved install path above for gstack file paths
(default: ~/.claude/skills/gstack).

The Skill gate in .claude/settings.json runs .claude/hooks/check-gstack.cjs with
Node.js and blocks when it cannot run. If a skill is blocked with "node: not
found", tell the user to install Node.js (https://nodejs.org); if it is blocked
with "Cannot find module ... check-gstack.cjs", the hook file is missing from
this checkout. Do not work around either block.

## LinkedIn posts (always follow when writing a LinkedIn post for the user)

Short, concise, professional. Every post must pass all seven:

1. **Curiosity gap:** the first line makes a reader stop scrolling: a surprising fact or an open question, answered later in the post.
2. **Authority anchor:** one real, specific proof early (a measured number, something built or tested). Never invent facts.
3. **Slippery slide:** each line pulls into the next. Short sentences, no filler, no throat-clearing intro.
4. **Four-line rule:** paragraphs of at most four short lines, easy to read on a phone. No emoji bullet lists, no heavy formatting.
5. **Dwell anchor:** one concrete detail worth pausing on (a number, a trade-off, a small surprise), so readers stay longer.
6. **Payoff contract:** deliver exactly what the hook promised. In a series, end by saying what the next post will show.
7. **Read-aloud test:** it must sound like a person talking, not ChatGPT. No "Here's the thing", "game-changer", "In today's world", "Let's dive in", hype words, or a wall of hashtags.
