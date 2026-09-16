#!/bin/bash
# Set which GPU to use (use a different GPU than training if possible)
# export CUDA_VISIBLE_DEVICES=1 # Adjust based on your GPU availability

# server 1
# export CUDA_VISIBLE_DEVICES=0
# python -m vllm.entrypoints.openai.api_server \
#     --model Qwen/Qwen2.5-7B-Instruct \
#     --port 8000 \
#     --gpu-memory-utilization 0.9 \
#     --host 0.0.0.0 

# server2
# export CUDA_VISIBLE_DEVICES=1
# python -m vllm.entrypoints.openai.api_server \
#     --model anonymous/p-rl_qwen2-5-7b \
#     --port 8010 \
#     --host 0.0.0.0 \
#     --served_model_name "p-rl_qwen2-5-7b" \
#     --gpu_memory_utilization 0.9

# export CUDA_VISIBLE_DEVICES=2
# python -m vllm.entrypoints.openai.api_server \
#     --model anonymous/p-rl_qwen2-5-3b \
#     --port 8020 \
#     --host 0.0.0.0 \
#     --served_model_name "p-rl_qwen2-5-3b" \
#     --gpu_memory_utilization 0.9


# export CUDA_VISIBLE_DEVICES=0
# python -m vllm.entrypoints.openai.api_server \
#     --model Qwen/Qwen2.5-7B-Instruct \
#     --port 8000 \
#     --gpu-memory-utilization 0.9 \
#     --host 0.0.0.0 


# # server 1
# export CUDA_VISIBLE_DEVICES=0
# python -m vllm.entrypoints.openai.api_server \
#     --model Qwen/Qwen2.5-7B-Instruct \
#     --port 8000 \
#     --gpu-memory-utilization 0.9 \
#     --host 0.0.0.0


# server 4
# export CUDA_VISIBLE_DEVICES=3
# python -m vllm.entrypoints.openai.api_server \
#     --model anonymous/p-rl_qwen2-5-1-5b \
#     --port 8050 \
#     --host 0.0.0.0 \
#     --served_model_name "p-rl_qwen2-5-1-5b" \
#     --gpu_memory_utilization 0.9


export CUDA_VISIBLE_DEVICES=0
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct \
    --port 8000 \
    --gpu-memory-utilization 0.9 \
    --host 0.0.0.0 


# export CUDA_VISIBLE_DEVICES=3
# python -m vllm.entrypoints.openai.api_server \
#     --model meta-llama/Llama-3.1-8B-Instruct \
#     --port 8030 \
#     --host 0.0.0.0 \
#     --gpu_memory_utilization 0.9


# export CUDA_VISIBLE_DEVICES=1
# python -m vllm.entrypoints.openai.api_server \
#     --model Qwen/Qwen2.5-3B-Instruct \
#     --port 8040 \
#     --gpu-memory-utilization 0.9 \
#     --host 0.0.0.0 

# export CUDA_VISIBLE_DEVICES=2
# python -m vllm.entrypoints.openai.api_server \
#     --model anonymous/p-rl_qwen2-5-1-5b \
#     --port 8060 \
#     --host 0.0.0.0 \
#     --served_model_name "p-rl_qwen2-5-1-5b" \
#     --gpu_memory_utilization 0.9

# export CUDA_VISIBLE_DEVICES=3
# python -m vllm.entrypoints.openai.api_server \
#     --model anonymous/p-rl_qwen2-5-7b \
#     --port 8010 \
#     --host 0.0.0.0 \
#     --served_model_name "p-rl_qwen2-5-7b" \
#     --gpu_memory_utilization 0.9





# server2
# export CUDA_VISIBLE_DEVICES=1
# python -m vllm.entrypoints.openai.api_server \
#     --model meta-llama/Llama-3.1-8B-Instruct \
#     --port 8010 \
#     --gpu-memory-utilization 0.9 \
#     --host 0.0.0.0 \
#     --enable-prefix-caching \
#     --max-model-len 8192 \

# server3 
# export CUDA_VISIBLE_DEVICES=2
# python -m vllm.entrypoints.openai.api_server \
#     --model Qwen/Qwen2.5-3B-Instruct \
#     --port 8040 \
#     --host 0.0.0.0 \
#     --gpu_memory_utilization 0.9 \
#     --enable-prefix-caching \
#     --max-model-len 8192 \


#server 4
# export CUDA_VISIBLE_DEVICES=3
# python -m vllm.entrypoints.openai.api_server \
#     --model anonymous/p-rl_qwen2-5-1-5b \
#     --port 30030 \
#     --host 0.0.0.0 \
#     --served_model_name "p-rl_qwen2-5-1-5b" \
#     --gpu_memory_utilization 0.9 \
#     --enable-prefix-caching \
#     --max-model-len 8192 \

# export CUDA_VISIBLE_DEVICES=0
# python -m vllm.entrypoints.openai.api_server \
#     --model Qwen/Qwen2.5-14B-Instruct \
#     --port 8070 \
#     --host 0.0.0.0 \
#     --gpu_memory_utilization 0.9


# export CUDA_VISIBLE_DEVICES=2
# python -m vllm.entrypoints.openai.api_server \
#     --model anonymous/p-rl_qwen2-5-14b \
#     --port 30040 \
#     --host 0.0.0.0 \
#     --gpu_memory_utilization 0.9 \
#     --served_model_name "p-rl_qwen2-5-14b"




# ## server 1
# export CUDA_VISIBLE_DEVICES=0
# python -m vllm.entrypoints.openai.api_server \
#     --model Qwen/Qwen2.5-7B-Instruct \
#     --port 8000 \
#     --gpu-memory-utilization 0.9 \
#     --host 0.0.0.0 \
#     --enable-prefix-caching \
#     --max-model-len 8192 \


## server 2
# export CUDA_VISIBLE_DEVICES=1
# python -m vllm.entrypoints.openai.api_server \
#     --model anonymous/p-rl_qwen2-5-7b \
#     --port 30000 \
#     --host 0.0.0.0 \
#     --served_model_name "p-rl_qwen2-5-7b" \
#     --gpu_memory_utilization 0.9 \
#     --enable-prefix-caching \
#     --max-model-len 8192 \

# # server 3
# export CUDA_VISIBLE_DEVICES=2
# python -m vllm.entrypoints.openai.api_server \
#     --model anonymous/p-rl-cont_qwen2-5-7b \
#     --port 30010 \
#     --host 0.0.0.0 \
#     --served_model_name "p-rl-cont_qwen2-5-7b" \
#     --gpu_memory_utilization 0.9 \
#     --enable-prefix-caching \
#     --max-model-len 8192 \


# # server 4 
# export CUDA_VISIBLE_DEVICES=3
# python -m vllm.entrypoints.openai.api_server \
#     --model anonymous/p-rl_qwen2-5-3b \
#     --port 30020 \
#     --host 0.0.0.0 \
#     --served_model_name "p-rl_qwen2-5-3b" \
#     --gpu_memory_utilization 0.9 \
#     --enable-prefix-caching \
#     --max-model-len 8192 \


# flashinfer JIT-compiles GDN prefill kernels in each vLLM worker. It hard-codes
# `-L$CUDA_HOME/lib64 -L$CUDA_HOME/lib64/stubs -lcudart -lcuda` in its link line
# (see flashinfer/jit/cpp_ext.py), but this conda env only has lib/ (no lib64)
# and the libcuda.so stub lives under targets/x86_64-linux/lib/stubs/. Without
# the two symlinks below, ld fails with "cannot find -lcuda". Also, without
# CUDA_HOME set, get_cuda_path() falls back to /usr/local/cuda which doesn't
# exist on this host. Fix both here, idempotently.
# export CUDA_HOME="${CONDA_PREFIX}"
# export PATH="$CUDA_HOME/bin:$PATH"
# export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"

# if [ ! -e "$CUDA_HOME/lib64" ]; then
#     ln -s lib "$CUDA_HOME/lib64"
# fi
# mkdir -p "$CUDA_HOME/lib/stubs"
# if [ ! -e "$CUDA_HOME/lib/stubs/libcuda.so" ] && \
#    [ -e "$CUDA_HOME/targets/x86_64-linux/lib/stubs/libcuda.so" ]; then
#     ln -sfn "$CUDA_HOME/targets/x86_64-linux/lib/stubs/libcuda.so" \
#         "$CUDA_HOME/lib/stubs/libcuda.so"
# fi

# vllm serve Qwen/Qwen3.5-122B-A10B --tensor-parallel-size 4 --max-model-len 32768 --reasoning-parser qwen3 --enable-prefix-caching --gpu-memory-utilization 0.80 --port 8003 --max-num-seqs 256 --enable-chunked-prefill