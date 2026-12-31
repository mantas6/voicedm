# voicedm

Hands-free voice chat with a local LLM over WebRTC: FastAPI and Pipecat on the server,
a plain-JS page in `src/voicedm/static/` (no build step), SQLite for storage, and a Nix
package, NixOS module and VM test in `nix/`.

## Commands

```sh
nix develop -c uv run pytest
nix develop -c uv run ruff check
nix develop -c uv run ruff format --check
git add -A && nix flake check    # the gate; the flake only sees tracked files
```

## Rules

- Never put personal data, host names, addresses, keys or names of locally installed
  models in code, tests, docs or commit messages.
- Tests never talk to a real Ollama or Chatterbox: use `tests/fakes.py` and
  `nix/upstream_stub.py`.
- For checking by hand, a real Ollama or Chatterbox may be used only when the user asks
  for it; the dots repo shows which hosts run them.
- `MIGRATIONS` in `storage.py` is append-only: add a new entry, never edit an old one.
- Keep the start of a conversation's prompt byte-identical between turns, or Ollama
  re-reads the whole chat. Stored messages are sent as stored; system prompt, tool
  definitions, `think` and context size must not change mid-conversation unless the
  user changes a setting.
- A new setting needs all of: `config.py`, `nix/module.nix`, `README.md`,
  `docs/plan.md` and a test.
- Behaviour that can go wrong in real use is a setting, off by default.
- One commit per change; the subject says what the user can now do.
- When a change request is finished and pushed, open a PR in the dots repo that bumps
  its `voicedm` flake input (`nix flake update voicedm`, then `nix flake check`).
