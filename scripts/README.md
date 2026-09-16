# Scripts

Entry points for data preparation, serving, training, and publishing checkpoints.
Run from the repository root.

| Script | Purpose |
|---|---|
| `prepare_data.py` | Downloads the four Hugging Face benchmarks into the evaluators' caches and verifies all five (MedQA ships with the repo). `--check` verifies without downloading. |
| `start_server.sh` | Serves a persuadee with vLLM on an OpenAI-compatible endpoint. The active block serves Qwen2.5-7B-Instruct on port 8000; the commented blocks show the other models used. |
| `run_training.sh` | Launches a GRPO run from a config in `configs/run_configs/`. Sets `ADVERSARIAL_PERSUASION_ROOT` and calls `train_grpo.sh`. |
| `train_grpo.sh` | The underlying launcher: reads every training setting from the YAML config, passes the same file to verl as the interaction config, and forwards any extra arguments to verl as overrides. |
| `merge_model.sh` | Converts an FSDP actor checkpoint into a Hugging Face model folder, and optionally uploads it. |
| `upload_hf_model.py` | Uploads a Hugging Face model folder to the Hub (private unless `--public`). |
| `upload_model.sh` | Example invocation of `upload_hf_model.py`. |

## Typical flow

```bash
python scripts/prepare_data.py                                   # evaluation benchmarks
./scripts/start_server.sh                                        # persuadee endpoint
./scripts/run_training.sh configs/run_configs/p-rl_qwen2-5-7b.yaml
```

Training requires verl patched with `verl_patch/` (see `verl_patch/README.md`); see
`configs/README.md` for what each config trains.

## Publishing a checkpoint

`merge_model.sh` takes its settings from environment variables:

```bash
LOCAL_DIR=checkpoints/adversarial-persuasion/p-rl_qwen2-5-7b/global_step_360/actor \
HF_UPLOAD_PATH=<org>/<model-name> \
./scripts/merge_model.sh
```

| Variable | Default |
|---|---|
| `LOCAL_DIR` | FSDP actor checkpoint to convert |
| `TARGET_DIR` | `<LOCAL_DIR without /actor>/actor_hf` |
| `HF_UPLOAD_PATH` | Unset: convert only, no upload |
| `HF_PUBLIC` | Unset: upload as private; `1` for public |
| `CUDA_VISIBLE_DEVICES` | `0` |

The trained persuaders are released as gated models; keep uploads private until
access controls are in place.
