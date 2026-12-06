# Contributing

Thank you for your interest in mbdr.

**Issues are welcome; pull requests aren't accepted for now.** Please
[open an issue](https://github.com/siftech/mbdr/issues) for a bug, a question,
or an idea. For a bug, say what you did, what you expected, what happened
instead, and which versions of mbdr, Python, torch, and sentence-transformers
you're using, with the model profile and device (`/info` reports all of
these from a running server); a few lines reproducing it help most.

Security problems go to private reporting instead: see
[SECURITY.md](https://github.com/siftech/mbdr/blob/main/SECURITY.md).

## Working on mbdr

To run mbdr's checks on your own copy (to try a fix you then describe in an
issue, say):

```bash
poetry install -E server --with dev
poetry run poe check
```

The [README](https://github.com/siftech/mbdr#development) describes the tests
and tools.
