# Contributing

Thanks for helping. Bug reports, ideas and pull requests are all welcome.

## Reporting a bug or asking for something

Open an [issue](https://github.com/Goodie-Goody/crypto-lob-stream/issues/new/choose) using the bug or idea form.
For a bug, say which version, exchange and asset, what you expected and what happened. You'll get a reply within 7 days.

Security problems go privately instead: see [SECURITY.md](SECURITY.md).

## Making a change

1. Fork the repo and make a branch from `main`.
2. Install it with the tests: `pip install -e ".[all]" pytest ruff`
3. Make the change, with tests. A bug fix needs a test that fails without it.
4. Run `ruff check .` and `pytest tests/`, and make sure both pass.
5. Open a pull request and fill in the checklist in the template.

Every pull request is checked by the linter (ruff), the tests (every supported Python, 3.11 to 3.15, and Windows), CodeQL and a review before it is merged.

## How reviews work

Development is fast at the moment, so reviews lean on an automated reviewer for every pull request and a second
one for every release. The rule is set in advance:

1. **Every check passes**: the linter (on Linux), the tests on every supported Python on Linux and on
   Windows, CodeQL, the description check (it follows the pull request template and closes an issue) and
   CodeRabbit's. The rules on `main` refuse the merge until they all have, and until every review thread
   is resolved.
2. **Every pull request** is reviewed by CodeRabbit, which runs on each one. Every point it raises is sorted
   before the merge: fixed, or answered with a reason it accepts (a misreading of the code, say). Each fix comes
   with a test that fails without it.
3. **Once every point is sorted**, the pull request's latest commit gets a full review again (ask for one with
   `@coderabbitai review` if it doesn't start by itself). The pull request is ready when a full review raises
   nothing new.
4. **A person reviews it and merges it**: for now the maintainer. Once there are regular contributors, each pull
   request also gets a review from one of them.
5. **Every release** gets a second pass over the whole change since the last tag, by Gemini through the
   Antigravity CLI (or a person, when it isn't available), and the real-data checks (checkpoints, memory
   and run time on every exchange, issue #98) are run again. Every bug it finds is fixed, with a test, and it reviews again until a pass finds nothing. Then the
   release is tagged.
6. **Later**, when development slows and the package is more settled, a contributor will also review each release
   before it is tagged.

## What a change needs

- Tests pass, and new behaviour has tests.
- `crypto_lob_stream/features/_maic/` stays unchanged: it is a published study's code, copied as is.
- Output columns, units and file names stay the same, or the changelog says how they changed.
- The README, [`docs/`](docs/) and [the changelog](docs/CHANGELOG.md) say what users will notice.
- No tokens, keys or private data.

Adding an exchange means writing one adapter class against the `Exchange` interface in
`crypto_lob_stream/exchanges.py`, with tests. The existing adapters are worked examples.

## Releases

Versions follow [Semantic Versioning](https://semver.org). Each release gets a git tag, a changelog entry, and is
published to PyPI by GitHub Actions.

A release PR bumps the version in `pyproject.toml` and `CITATION.cff`, which also runs the tests on macOS. Pushing
the tag (`v0.15.0`) then builds the files, signs them with Sigstore, publishes them to PyPI, and creates the GitHub
release with the files and their signatures. If the release workflow stops after PyPI has the files, use "Re-run
failed jobs", never "Re-run all jobs": PyPI refuses files it already has, so a full re-run would fail before the
release. Once it is done, run Scorecard (`gh workflow run scorecard.yml`), so the score counts the new signed release.
