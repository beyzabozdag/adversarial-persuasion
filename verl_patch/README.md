# verl patch

Training uses [verl](https://github.com/volcengine/verl) with the SGLang rollout
backend. Rather than vendoring the whole framework, this directory carries only
the three changes the persuasion setup needs.

## What the patch does

| File | Change |
|---|---|
| `verl/utils/reward_score/persuasion.py` | **New file.** The persuasion reward `R(m) = r_persuasion + r_fmt + r_len`. |
| `verl/utils/reward_score/__init__.py` | Routes any data source containing `persuader` to the reward above. |
| `verl/trainer/ppo/metric_utils.py` | Logs every `*_reward` key in the batch separately, so the reward components show up as individual training curves. |

## Applying it

```bash
git clone https://github.com/volcengine/verl.git
cd verl && git checkout "$VERL_COMMIT"   # see "Version" below
cd -

./verl_patch/apply_patch.sh /path/to/verl
pip install -e /path/to/verl
```

The reward function reads the shared tag constants from `src/constants.py`, so
export the repository root before training:

```bash
export ADVERSARIAL_PERSUASION_ROOT=/path/to/adversarial-persuasion
```

The script is idempotent — running it twice on the same checkout is a no-op.

## Version

The reported experiments used verl `0.5.0.dev` with `sglang==0.4.9.post6`.

> **TODO before release:** pin `$VERL_COMMIT` to the exact upstream commit used.
> The working copy these changes were extracted from had no git metadata, so the
> commit hash could not be recovered automatically.

The patch touches only two upstream lines of context and should apply cleanly
across nearby revisions; if `git apply` rejects a hunk, the table above
describes the change well enough to apply by hand.

## License

verl is licensed under Apache 2.0 by Bytedance Ltd. and its affiliates. This
directory contains only the modifications listed above; the upstream code is not
redistributed here.
