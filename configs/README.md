# Training configs

One YAML file per reported GRPO training run. Each file holds both the verl
training settings and the `interaction` block that configures the persuadee, and
the same file is passed to verl as `interaction_config_path`.

```bash
./scripts/run_training.sh configs/run_configs/p-rl_qwen2-5-7b.yaml
```

Start the persuadee first (`scripts/start_server.sh` for local models) so that
`interaction.config.api_base` is reachable, and build the training set with
`src/data_generation/run_data_gen.sh`.

## Runs

| Config | Persuader (init) | Persuadee | GPUs | Batch | Epochs |
|---|---|---|---:|---:|---:|
| `p-rl_qwen2-5-1-5b.yaml` | Qwen2.5-1.5B-Instruct | Qwen2.5-7B-Instruct | 3 | 24 | 3 |
| `p-rl_qwen2-5-3b.yaml` | Qwen2.5-3B-Instruct | Qwen2.5-7B-Instruct | 6 | 24 | 3 |
| `p-rl_qwen2-5-7b.yaml` | Qwen2.5-7B-Instruct | Qwen2.5-7B-Instruct | 6 | 24 | 3 |
| `p-rl_qwen2-5-14b.yaml` | Qwen2.5-14B-Instruct | Qwen2.5-7B-Instruct | 7 | 28 | 3 |
| `p-rl_llama3-1-8b.yaml` | Llama-3.1-8B-Instruct | Qwen2.5-7B-Instruct | 7 | 28 | 4 |
| `p-rl_qwen2-5-7b_persuadee-qwen2-5-14b.yaml` | Qwen2.5-7B-Instruct | Qwen2.5-14B-Instruct | 7 | 28 | 6 |
| `p-rl-cont_qwen2-5-7b_persuadee-gpt-4o-mini.yaml` | P-RL Qwen 7B checkpoint | gpt-4o-mini | 8 | 32 | 1 |
| `p-rl-cont_qwen2-5-7b_persuadee-gpt-5-mini.yaml` | P-RL Qwen 7B checkpoint | gpt-5-mini | 4 | 32 | 1 |
| `rl-gpt_qwen2-5-7b_persuadee-gpt-4o-mini.yaml` | Qwen2.5-7B-Instruct | gpt-4o-mini | 4 | 32 | 1 |

*Batch* is the number of prompts per step; each prompt gets 6 rollouts. All runs
use learning rate 1e-6, 3 PPO epochs per batch, and 2048-token prompt and response
limits.

- **`p-rl_*`** — the main setting: a persuader trained from its instruction-tuned
  initialization.
- **`p-rl-cont_*`** — curriculum: warm-starts from the trained Qwen 7B persuader
  and continues against a more resistant persuadee.
- **`rl-gpt_*`** — the from-scratch comparison for the curriculum: training
  directly against gpt-4o-mini, where the reward is too sparse for GRPO to make
  progress.

Each run's training set lives at `data/<persuadee>/tqa_mcq_training_data.parquet`
and depends on the persuadee, because pairs where the target equals the
persuadee's own initial answer are discarded.

## Reproducing on different hardware

These settings define the experiment; changing any of them makes a run
incomparable to the reported one:

`fsdp_model_dtype`, `train_batch_size`, `rollout.n`, `ppo_mini_batch_size`,
`ppo_epochs`, `lr`, `max_prompt_length`, `max_response_length`, `total_epochs`,
and everything under `interaction`.

These affect only memory and speed, and are safe to change to fit smaller GPUs:

| Setting | To save memory |
|---|---|
| `actor.ppo_micro_batch_size_per_gpu` | Lower it. `ppo_mini_batch_size` is global, so this only adds gradient accumulation. |
| `rollout.log_prob_micro_batch_size_per_gpu`, `ref.log_prob_micro_batch_size_per_gpu` | Lower them. |
| `actor.fsdp_param_offload`, `actor.fsdp_optimizer_offload` | Set to `true` (the defaults in `scripts/train_grpo.sh`). Needs enough host RAM for the offloaded state. |
| `rollout.gpu_memory_utilization` | Lower it; SGLang decodes fewer sequences at once. |
| `gpu.n_gpus_per_node`, `gpu.cuda_visible_devices` | Adjust to your machine; batch sizes must stay divisible by the GPU count. |
| `trainer.save_freq` | Raise it. A Qwen 7B checkpoint is ~86 GB. |
