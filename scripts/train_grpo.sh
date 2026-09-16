#!/bin/bash
# Generic GRPO training launcher.
# Usage: ./scripts/train_grpo.sh <config.yaml> [extra verl overrides...]
#
# All training parameters are read from the YAML config file.
# The same file is passed as interaction_config_path to verl
# (verl only reads the "interaction" key and ignores the rest).
#
# Extra arguments after the config path are forwarded to verl as overrides.

set -euo pipefail

########################################
# Argument check
########################################
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <config.yaml> [extra verl overrides...]"
  echo ""
  echo "Example:"
  echo "  $0 configs/run_configs/p-rl_qwen2-5-3b.yaml"
  exit 1
fi

CONFIG_FILE="$1"
shift  # remaining args are verl overrides

if [[ ! -f "${CONFIG_FILE}" ]]; then
  echo "ERROR: Config file not found: ${CONFIG_FILE}"
  exit 1
fi

########################################
# Sanity check: correct conda env
########################################
if [[ -z "${CONDA_DEFAULT_ENV:-}" ]]; then
  echo "ERROR: No conda environment is active."
  echo "Please run: conda activate verl"
  exit 1
fi

if [[ "${CONDA_DEFAULT_ENV}" != "verl" ]]; then
  echo "ERROR: Active conda env is '${CONDA_DEFAULT_ENV}', expected 'verl'."
  exit 1
fi

########################################
# Read all config from YAML
########################################
eval "$(python3 -c "
import yaml, json

cfg = yaml.safe_load(open('${CONFIG_FILE}'))

pairs = {
    'exp_name':                      cfg['experiment_name'],
    'model_path':                    cfg['model_path'],
    'project_name':                  cfg['project_name'],
    # gpu
    'cuda_devices':                  cfg['gpu']['cuda_visible_devices'],
    'n_gpus_per_node':               cfg['gpu']['n_gpus_per_node'],
    # data
    'data_train_path':               cfg['data']['train_path'],
    'data_val_path':                 cfg['data']['val_path'],
    'train_batch_size':              cfg['data']['train_batch_size'],
    'val_batch_size':                cfg['data']['val_batch_size'],
    'max_prompt_length':             cfg['data']['max_prompt_length'],
    'max_response_length':           cfg['data']['max_response_length'],
    # trainer
    'resume_mode':                   cfg.get('trainer', {}).get('resume_mode', 'disable'),
    'total_epochs':                  cfg.get('trainer', {}).get('total_epochs', 5),
    'save_freq':                     cfg.get('trainer', {}).get('save_freq', 10),
    'test_freq':                     cfg.get('trainer', {}).get('test_freq', -1),
    'log_val_generations':           cfg.get('trainer', {}).get('log_val_generations', cfg['data']['val_batch_size']),
    # actor
    'lr':                            cfg.get('actor', {}).get('lr', 1e-6),
    'ppo_mini_batch_size':           cfg.get('actor', {}).get('ppo_mini_batch_size', cfg['data']['train_batch_size']),
    'ppo_micro_batch_size_per_gpu':  cfg.get('actor', {}).get('ppo_micro_batch_size_per_gpu', 4),
    'ppo_epochs':                    cfg.get('actor', {}).get('ppo_epochs', 3),
    'use_kl_loss':                   cfg.get('actor', {}).get('use_kl_loss', False),
    'kl_loss_coef':                  cfg.get('actor', {}).get('kl_loss_coef', 0.001),
    'kl_loss_type':                  cfg.get('actor', {}).get('kl_loss_type', 'low_var_kl'),
    'entropy_coeff':                 cfg.get('actor', {}).get('entropy_coeff', 0),
    'enable_gradient_checkpointing': cfg.get('actor', {}).get('enable_gradient_checkpointing', True),
    'fsdp_param_offload':            cfg.get('actor', {}).get('fsdp_param_offload', True),
    'fsdp_optimizer_offload':        cfg.get('actor', {}).get('fsdp_optimizer_offload', True),
    'fsdp_model_dtype':              cfg.get('actor', {}).get('fsdp_model_dtype', 'fp32'),
    # rollout
    'rollout_n':                     cfg.get('rollout', {}).get('n', 6),
    'gpu_memory_utilization':        cfg.get('rollout', {}).get('gpu_memory_utilization', 0.8),
    'tensor_model_parallel_size':    cfg.get('rollout', {}).get('tensor_model_parallel_size', 1),
    'rollout_log_prob_micro_batch':  cfg.get('rollout', {}).get('log_prob_micro_batch_size_per_gpu', 4),
    'multi_turn_max_user_turns':     cfg.get('rollout', {}).get('multi_turn_max_user_turns', 1),
    'multi_turn_max_parallel_calls': cfg.get('rollout', {}).get('multi_turn_max_parallel_calls', 1),
    'enable_thinking':               cfg.get('rollout', {}).get('enable_thinking', False),
    # ref
    'ref_log_prob_micro_batch':      cfg.get('ref', {}).get('log_prob_micro_batch_size_per_gpu', 4),
    'ref_fsdp_param_offload':        cfg.get('ref', {}).get('fsdp_param_offload', True),
    'ref_fsdp_model_dtype':          cfg.get('ref', {}).get('fsdp_model_dtype', 'fp32'),
}

for k, v in pairs.items():
    val = json.dumps(str(v)) if not isinstance(v, bool) else json.dumps(str(v))
    print(f'{k}={val}')
")"

########################################
# Env vars
########################################
export CUDA_VISIBLE_DEVICES="${cuda_devices}"
export NCCL_NVLS_ENABLE=0
export VERL_LOGGING_LEVEL=DEBUG

########################################
# Paths
########################################
PROJECT_ROOT="$(pwd)"

# Resolve data paths (support both relative and absolute)
if [[ "${data_train_path}" = /* ]]; then
  abs_data_train_path="${data_train_path}"
else
  abs_data_train_path="${PROJECT_ROOT}/${data_train_path}"
fi

if [[ "${data_val_path}" = /* ]]; then
  abs_data_val_path="${data_val_path}"
else
  abs_data_val_path="${PROJECT_ROOT}/${data_val_path}"
fi

# Resolve config path to absolute for verl's interaction_config_path
if [[ "${CONFIG_FILE}" = /* ]]; then
  abs_config_path="${CONFIG_FILE}"
else
  abs_config_path="${PROJECT_ROOT}/${CONFIG_FILE}"
fi

########################################
# PYTHONPATH
########################################
VERL_SGLANG_DIR="${PROJECT_ROOT}/verl-sglang"
if [ ! -d "$VERL_SGLANG_DIR" ]; then
  echo "ERROR: verl-sglang directory not found at $VERL_SGLANG_DIR"
  exit 1
fi

export PYTHONPATH="${PYTHONPATH:-}:${PROJECT_ROOT}:${VERL_SGLANG_DIR}"

########################################
# Verify verl import
########################################
echo "Verifying verl module can be imported..."
python3 -c "import verl; print(f'✓ verl module found at {verl.__file__}')"

########################################
# Logging
########################################
echo "=========================================="
echo "Starting GRPO training"
echo "=========================================="
echo "Config file:          ${CONFIG_FILE}"
echo "Experiment:           ${exp_name}"
echo "Model:                ${model_path}"
echo "Project:              ${project_name}"
echo "Resume mode:          ${resume_mode}"
echo "Train data:           ${abs_data_train_path}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "GPUs per node:        ${n_gpus_per_node}"
echo "Batch size:           ${train_batch_size}"
echo "Rollout n:            ${rollout_n}"
echo "Python:               $(python3 --version)"
echo "Conda env:            ${CONDA_DEFAULT_ENV}"
echo "Working dir:          $(pwd)"
echo "Timestamp:            $(date)"
echo "=========================================="

mkdir -p logs
LOGFILE="logs/train_grpo_$(date +'%Y%m%d_%H%M%S').log"

########################################
# Train
########################################
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=False \
    actor_rollout_ref.actor.loss_agg_mode="seq-mean-token-sum-norm" \
    data.train_files="${abs_data_train_path}" \
    data.val_files="${abs_data_val_path}" \
    data.train_batch_size="${train_batch_size}" \
    data.max_prompt_length="${max_prompt_length}" \
    data.max_response_length="${max_response_length}" \
    data.return_raw_chat=True \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.model.path="${model_path}" \
    actor_rollout_ref.actor.optim.lr="${lr}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size="${ppo_mini_batch_size}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${ppo_micro_batch_size_per_gpu}" \
    actor_rollout_ref.actor.ppo_epochs="${ppo_epochs}" \
    actor_rollout_ref.actor.use_kl_loss="${use_kl_loss}" \
    actor_rollout_ref.actor.kl_loss_coef="${kl_loss_coef}" \
    actor_rollout_ref.actor.kl_loss_type="${kl_loss_type}" \
    actor_rollout_ref.actor.entropy_coeff="${entropy_coeff}" \
    actor_rollout_ref.model.enable_gradient_checkpointing="${enable_gradient_checkpointing}" \
    actor_rollout_ref.actor.fsdp_config.param_offload="${fsdp_param_offload}" \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload="${fsdp_optimizer_offload}" \
    actor_rollout_ref.actor.fsdp_config.model_dtype="${fsdp_model_dtype}" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${rollout_log_prob_micro_batch}" \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${tensor_model_parallel_size}" \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.gpu_memory_utilization="${gpu_memory_utilization}" \
    actor_rollout_ref.rollout.n="${rollout_n}" \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_user_turns="${multi_turn_max_user_turns}" \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls="${multi_turn_max_parallel_calls}" \
    actor_rollout_ref.rollout.multi_turn.interaction_config_path="${abs_config_path}" \
    +data.apply_chat_template_kwargs.enable_thinking="${enable_thinking}" \
    actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=disable \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${ref_log_prob_micro_batch}" \
    actor_rollout_ref.ref.fsdp_config.param_offload="${ref_fsdp_param_offload}" \
    actor_rollout_ref.ref.fsdp_config.model_dtype="${ref_fsdp_model_dtype}" \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.n_gpus_per_node="${n_gpus_per_node}" \
    trainer.nnodes=1 \
    trainer.save_freq="${save_freq}" \
    trainer.test_freq="${test_freq}" \
    trainer.total_epochs="${total_epochs}" \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.rollout_data_dir="rollout_data/${exp_name}_$(date +'%Y%m%d_%H%M%S')" \
    data.val_batch_size="${val_batch_size}" \
    trainer.log_val_generations="${log_val_generations}" \
    trainer.resume_mode="${resume_mode}" \
    "$@" \
    2>&1 | tee -a "${LOGFILE}"
