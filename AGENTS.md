# Agent instructions — Clear Air Window

These rules apply to every agent and every human contributor in this repository.

## 1. Branch and history rules

- Never commit directly to `main` or `develop`. Work on a short-lived feature branch cut from `develop` (or from `member-b` for Member B's integration branch).
- Branch names follow `feat/<member>-<topic>` or `fix/<member>-<topic>`, for example `feat/b-quantile-forecaster`.
- Banned unless the maintainer asks for it in writing: `git push --force`, `git reset --hard`, `git rebase` on shared branches, `git commit --amend` on pushed commits.
- Never delete or rewrite pushed history. Add a new commit instead.
- Stop after the code and tests are ready and the branch is pushed. The maintainer reviews the diff and merges the pull request.

## 2. Commit rules

- One logical change per commit. Use Conventional Commits: `feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `chore:`, `ci:`.
- Stage specific files, never `git add -A` or `git add .`.
- All commits are authored and committed as `mancity142 <alanverghesemathew20@gmail.com>`. Do not add AI co-author trailers.
- Run the checks below and confirm they pass before every commit.

## 3. Checks before commit

```bash
.venv/Scripts/python.exe -m ruff check ml
.venv/Scripts/python.exe -m pytest ml/tests -q
```

## 4. Repository hygiene

- Never commit secrets, API keys, `.env` files, raw datasets, trained model binaries, or virtual environments.
- API keys come from environment variables locally and from SSM Parameter Store / Lambda environment in AWS.
- Raw data lives in S3. Local scratch data goes to `ml/data/`, which is excluded through `.git/info/exclude`.
- Agent scratchpads, logs and temporary notes go to `.git/info/exclude`, not to the shared `.gitignore`.

## 5. Architecture invariants

- No bare AQI or concentration values. Every estimate and forecast carries uncertainty (`p10`, `p90`) and data age (`data_age_min` or `issued_at`).
- All user-facing guidance says "lower-exposure window". Never give medical advice.
- Every JSON contract carries `schema_version`. Every async event and generated estimate or forecast carries `correlation_id`.
- Contracts in `docs/contracts/` are frozen. A change needs approval from all three members and passes CI contract validation. Never edit an existing contract silently; bump the version and update the schema.
- The deterministic engine decides. Models only estimate or explain. Quantile outputs must satisfy `p10 <= p50 <= p90`.
- Member B pipeline code is deterministic: fixed random seeds, pinned dataset versions, and an S3 manifest with a checksum so the dataset can be rebuilt from scratch.
- Estimates are written with conditional DynamoDB writes (`attribute_not_exists`) on key plus timestamp. Replays must not create duplicates.
- Trust bands come from leave-one-station-out (LOSO) calibration, not hand-tuned weights. Recalibrate with the nightly job, never by editing constants in a handler.
- Currency math uses `Decimal`, never floats (applies to AWS cost reporting).
