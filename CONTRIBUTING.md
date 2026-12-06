# Contributing to RallyIQ

RallyIQ is maintained on a best-effort basis by one person. Small, focused pull requests get reviewed first.

## Before you start

- Read `GLOSSARY.md`. Use its terms in code, UI, and discussions.
- Read the decisions in `docs/adr/`. A pull request that goes against one of them, for example by adding a server, needs a new ADR first.
- Open an issue before a large change, so the approach can be agreed before you write it.

## Sign your commits (DCO)

Every commit must carry a `Signed-off-by` line. The line certifies that you wrote the change, or otherwise have the right to submit it under the project license, as described in the [Developer Certificate of Origin](https://developercertificate.org/).

```sh
git commit -s -m "fix(court): reject a homography that flips the court"
```

There is no contributor license agreement. Your contribution is licensed under Apache-2.0, the same license as the project.

## Check your change

Run both checks before you open a pull request:

```sh
scripts/test-ios              # builds the app and runs the unit tests on a simulator
scripts/check-publishable     # rejects media, model weights, private paths, and secrets
```

`scripts/check-publishable` reads an optional list of private terms from `~/.config/rallyiq/publish-denylist.txt`. Create an empty file there if you do not need one.

## Footage and data

Do not commit video, audio, images of people, or model weights. They do not belong in git.

Footage can be used to train models only if it is one of these:

- Footage you recorded yourself, where everyone in it agreed in writing.
- Footage under a Creative Commons Attribution license.
- Footage whose owner gave explicit permission.

Public videos without such permission may be used only to evaluate models locally, and they are never redistributed. The full policy is in `docs/adr/0006-data-sourcing.md`.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/), for example `feat(capture): ...` or `fix(sessions): ...`.
