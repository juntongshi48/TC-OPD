set -x
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1


export WANDB_API_KEY=""
export WANDB_MODE=online
export USED_MODEL="no_api"

GPU_IDS=0,1,2,3
NGPU=$(echo $GPU_IDS | awk -F',' '{print NF}')
export CUDA_VISIBLE_DEVICES=$GPU_IDS

TRAINING_BS=1024
ROLLOUT_N=1
PROJECT_NAME="G-OPD"
TEACHER_MODEL="Keven16/Qwen3-4B-Non-Thinking-RL-Math-Step500"
EXP_NAME="${PROJECT_NAME}-is5-BSZ${TRAINING_BS}-n${ROLLOUT_N}-Qwen3-1.7b-Non-Thinking-Teacher-Qwen3-4b-Non-Thinking-Step500"


aime24_test_path=../G-OPD-Training-Data/AIME2024/test.parquet
aime25_test_path=../G-OPD-Training-Data/AIME2025/test.parquet

test_files="['$aime24_test_path', '$aime25_test_path']"


# # Standard OPD 
# python3 -m verl.trainer.main_ppo \
#         algorithm.adv_estimator=grpo \
#         algorithm.rollout_correction.rollout_is=token \
#         algorithm.rollout_correction.rollout_is_threshold=5.0 \
#         algorithm.rollout_correction.rollout_rs=null \
#         algorithm.rollout_correction.bypass_mode=false \
#         actor_rollout_ref.rollout.calculate_log_probs=true \
#         data.train_files=../G-OPD-Training-Data/DeepMath-103K/train_filtered_level6.parquet \
#         data.val_files="$test_files" \
#         data.train_batch_size=1024 \
#         data.max_prompt_length=2048 \
#         data.max_response_length=16384 \
#         data.filter_overlong_prompts=True \
#         data.truncation='error' \
#         data.shuffle=True \
#         data.seed=42 \
#         data.return_raw_chat=True \
#         +data.apply_chat_template_kwargs.enable_thinking=False \
#         actor_rollout_ref.model.path=Qwen/Qwen3-1.7B \
#         +actor_rollout_ref.ref.model.path=Qwen/Qwen3-4B-Non-Thinking-RL-Math \
#         actor_rollout_ref.actor.optim.lr=1e-6 \
#         actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0 \
#         actor_rollout_ref.model.use_remove_padding=True \
#         actor_rollout_ref.actor.policy_loss.only_reverse_kl_advantages=True \
#         actor_rollout_ref.actor.ppo_mini_batch_size=1024 \
#         actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
#         actor_rollout_ref.actor.use_kl_loss=True \
#         actor_rollout_ref.actor.kl_loss_coef=0 \
#         actor_rollout_ref.actor.kl_loss_type=low_var_kl \
#         actor_rollout_ref.actor.entropy_coeff=0 \
#         actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
#         actor_rollout_ref.model.enable_gradient_checkpointing=True \
#         actor_rollout_ref.actor.fsdp_config.param_offload=False \
#         actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
#         actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
#         actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
#         actor_rollout_ref.rollout.name=vllm \
#         actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
#         actor_rollout_ref.rollout.n=1 \
#         actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
#         actor_rollout_ref.rollout.temperature=1.0 \
#         actor_rollout_ref.rollout.top_p=1.0 \
#         actor_rollout_ref.rollout.val_kwargs.do_sample=True \
#         actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
#         actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
#         actor_rollout_ref.rollout.val_kwargs.n=32 \
#         actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
#         actor_rollout_ref.ref.fsdp_config.param_offload=True \
#         algorithm.use_kl_in_reward=False \
#         reward_model.reward_manager=naive \
#         trainer.critic_warmup=0 \
#         trainer.val_before_train=True \
#         trainer.logger='["console","wandb"]' \
#         trainer.log_val_generations=10 \
#         trainer.project_name='on-policy-distillation' \
#         trainer.experiment_name='qwen3_1.7b_non_thinking_teacher_qwen3_4b_non_thinking_rl_math_opd_deepmath' \
#         trainer.n_gpus_per_node=8 \
#         trainer.nnodes=1 \
#         trainer.save_freq=50 \
#         trainer.default_local_dir=/G-OPD-checkpoints/Qwen3-1.7B-Non-Thinking-Teacher-Qwen3-4B-Non-Thinking-RL-Math-OPD-DeepMath \
#         trainer.test_freq=10 \
#         trainer.total_epochs=3 $@


# G-OPD and ExOPD
python3 -m verl.trainer.main_ppo \
       algorithm.adv_estimator=grpo \
        algorithm.rollout_correction.rollout_is=token \
        algorithm.rollout_correction.rollout_is_threshold=5.0 \
        algorithm.rollout_correction.rollout_rs=null \
        algorithm.rollout_correction.bypass_mode=false \
        actor_rollout_ref.rollout.calculate_log_probs=true \
        data.train_files=../G-OPD-Training-Data/DeepMath-103K/train_filtered_level6.parquet \
        data.val_files="$test_files" \
        data.train_batch_size=${TRAINING_BS} \
        data.max_prompt_length=2048 \
        data.max_response_length=16384 \
        data.filter_overlong_prompts=True \
        data.truncation='error' \
        data.shuffle=True \
        data.seed=42 \
        data.return_raw_chat=True \
        +data.apply_chat_template_kwargs.enable_thinking=False \
        actor_rollout_ref.model.path=Qwen/Qwen3-1.7B \
        +actor_rollout_ref.model.base_model_path=Qwen/Qwen3-1.7B \
        +actor_rollout_ref.ref.model.path=${TEACHER_MODEL} \
        +actor_rollout_ref.ref.model.base_model_path=Qwen/Qwen3-1.7B \
        actor_rollout_ref.actor.optim.lr=1e-5 \
        actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0 \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.policy_loss.only_reverse_kl_advantages=True \
        actor_rollout_ref.actor.policy_loss.lambda_vals=1.25 \
        actor_rollout_ref.actor.ppo_mini_batch_size=1024 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.actor.entropy_coeff=0 \
        actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
        actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
        actor_rollout_ref.rollout.n=${ROLLOUT_N} \
        actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
        actor_rollout_ref.rollout.temperature=1.0 \
        actor_rollout_ref.rollout.top_p=1.0 \
        actor_rollout_ref.rollout.val_kwargs.do_sample=True \
        actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
        actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
        actor_rollout_ref.rollout.val_kwargs.n=32 \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        algorithm.use_kl_in_reward=False \
        reward_model.reward_manager=naive \
        trainer.critic_warmup=0 \
        trainer.val_before_train=True \
        trainer.logger='["console","wandb"]' \
        trainer.log_val_generations=10 \
        trainer.project_name=${PROJECT_NAME} \
        trainer.experiment_name=${EXP_NAME} \
        trainer.n_gpus_per_node=${NGPU} \
        trainer.nnodes=1 \
        trainer.save_freq=25 \
        trainer.default_local_dir=G-OPD-checkpoints/${EXP_NAME} \
        trainer.test_freq=10 \
        trainer.total_epochs=3 $@

