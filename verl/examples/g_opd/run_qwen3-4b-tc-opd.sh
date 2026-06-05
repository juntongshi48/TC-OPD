set -x
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1


export WANDB_API_KEY=""
export WANDB_MODE=online
export USED_MODEL="no_api"

GPU_IDS=0,1,2,3
NGPU=$(echo $GPU_IDS | awk -F',' '{print NF}')
export CUDA_VISIBLE_DEVICES=$GPU_IDS

TRAINING_BS=128
ROLLOUT_N=2
PROJECT_NAME="GT-Distill"
EXP_NAME="Qwen3-4B-Non-Thinking-DeepMath-filtered-level6-TC-OPD-is5-BSZ${TRAINING_BS}-n${ROLLOUT_N}"

MATH_TEACHER=Keven16/Qwen3-4B-Non-Thinking-RL-Math-Step500
ANCHOR_MODEL=Qwen/Qwen3-4B
CODE_TEACHER=Keven16/Qwen3-4B-Non-Thinking-RL-Code-Step300
LAMBDA_MATH=1.0
LAMBDA_CODE=-0.5
# ==============================================================================

aime25_test_path=../G-OPD-Training-Data/AIME2025/test.parquet
aime24_test_path=../G-OPD-Training-Data/AIME2024/test.parquet

test_files="['$aime24_test_path', '$aime25_test_path']"


# on-policy teacher-contrastive distillation (TC-OPD)
python3 -m verl.trainer.main_ppo \
       algorithm.adv_estimator=grpo \
        algorithm.rollout_correction.rollout_is=token \
        algorithm.rollout_correction.rollout_is_threshold=5.0 \
        algorithm.rollout_correction.rollout_rs=null \
        algorithm.rollout_correction.bypass_mode=false \
        actor_rollout_ref.rollout.calculate_log_probs=true \
        data.train_files=../G-OPD-Training-Data/DeepMath-103K/train_filtered_level6_with_Qwen3_30B_A3B_Instruct_2507_one_correct_solution.parquet \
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
        actor_rollout_ref.model.path=Qwen/Qwen3-4B \
        +actor_rollout_ref.model.base_model_path=${ANCHOR_MODEL} \
        +actor_rollout_ref.ref.model.path=${MATH_TEACHER} \
        +actor_rollout_ref.ref.model.base_model_path=${CODE_TEACHER} \
        actor_rollout_ref.actor.optim.lr=1e-5 \
        actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0 \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.policy_loss.only_reverse_kl_advantages=True \
        actor_rollout_ref.actor.policy_loss.teacher_contrastive=True \
        actor_rollout_ref.actor.policy_loss.lambda_math=${LAMBDA_MATH} \
        actor_rollout_ref.actor.policy_loss.lambda_code=${LAMBDA_CODE} \
        actor_rollout_ref.actor.policy_loss.lambda_vals=1.0 \
        actor_rollout_ref.actor.ppo_mini_batch_size=128 \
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
        +algorithm.use_ref_solution_distillation=True \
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
        trainer.total_epochs=1 $@
