# SenseNova-U1 8B (dense + MoT image-gen branch) — SFT config.
#
# Consumed by `train_sensenovau1.py --config`. Runtime-tuned knobs come from
# environment variables (set by `train.py`); the rest are constants.
import os


# Change into Base Config

# -----------------------------------------------------------------------------
# Job / cluster
# -----------------------------------------------------------------------------
JOB_NAME = os.environ['JOB_NAME']
print(f'JOB_NAME {JOB_NAME}')


# -----------------------------------------------------------------------------
# Pretrained weights / data paths
# -----------------------------------------------------------------------------
VOCAB_FILE = os.environ.get("VOCAB_FILE", "/path/to/qwen3/tokenizer")
TOKENIZER_PATH = os.environ.get("TOKENIZER_PATH", "/path/to/qwen3/tokenizer")

MODEL_NAME_OR_PATH = os.environ.get('MODEL_NAME_OR_PATH', None)
LLM_PATH = os.environ.get('LLM_PATH', None)
VIT_PATH = os.environ.get('VIT_PATH', None)
MLP_PATH = os.environ.get('MLP_PATH', None)
MODEL_ONLY_FOLDER = os.environ.get('MODEL_ONLY_FOLDER', None)
mm_data_path = os.environ["ROUTING_DATA_META_PATH"]

# -----------------------------------------------------------------------------
# Parallelism
# -----------------------------------------------------------------------------
zero1_size = -1
wp_size = int(os.environ['wp_size'])
tp_size = int(os.environ['tp_size'])
pp_size = int(os.environ['pp_size'])


# -----------------------------------------------------------------------------
# Optimization
# -----------------------------------------------------------------------------
lr = float(os.environ["TRAIN_LR"])
weight_decay = 0.0
grad_accm = 1
total_steps = int(os.environ["TRAIN_STEPS"])
init_steps = 2000
min_lr_ratio = 0.5
mlp_lr_scale = 1.0
fm_modules_lr_scale = 1.0
mot_gen_lr_scale = 1.0
lr_scheduler_type = "constant"
lr_scheduler_offset = 0
load_optimizer = "model"
ce_loss_weight = 0.0


# -----------------------------------------------------------------------------
# Data / sequence
# -----------------------------------------------------------------------------
num_imgs = 144
seq_length = int(os.environ.get("max_sample_tokens", 28672))
SEQ_LEN = seq_length

conv_style = "sensenovalm2-chat-v3"
print(f'will use conv_style {conv_style}')

min_num_frame = 1
max_num_frame = 128

max_pixels = 2048 * 2048
min_pixels = 256 * 256
max_pixels_gen = 2048 * 2048
min_pixels_gen = 1024 * 1024
dynamic_image_version = "native_resolution"
down_sample_ratio = 0.5
print(f'down_sample_ratio is {down_sample_ratio}')

dataset_replacement = True

# LLM-text mixing (kept as a hook; both `train_u1/*.sh` set the weights to 0).
llm_data_config = None
llm_data_weights = 0.0
mm_cc_data_weights = 0.0
print(f'llm_data_weights will be {llm_data_weights}')
print(f'mm_cc_data_weights will be {mm_cc_data_weights}')

# Chat-template / thinking knobs (read out of `gpc.config` by `data/dataset.py`).
add_think_tag = False
image_token_position_random = "none"
thinking_method = "tag"
st_prompt_ratio = 0.0
rm_all_think_token = False


# -----------------------------------------------------------------------------
# Freeze / trainable modules
# -----------------------------------------------------------------------------
# freeze_llm = False
# freeze_mlp = False
# freeze_backbone = False
# train_buffer = False
# unfreeze_post_buffer = False
# unfreeze_mot_gen = True
# mot_random_init = True
# post_layer_num = 0
# Everything starts frozen. Only train_* options below can enable gradients.
train_llm = False
train_mlp = False
train_backbone = False
train_mot_gen = True
train_fm_modules = True

train_pre_buffer = False
train_post_buffer = False
train_lm_head = False
train_vit_last_n = 0

mot_random_init = True
post_layer_num = 0


# -----------------------------------------------------------------------------
# Generation / flow-matching diffusion
# -----------------------------------------------------------------------------
P_mean = -0.8
P_std = 0.8
time_schedule = "standard"
time_shift_type = "exponential"
base_shift = 0.5
max_shift = 1.15
base_image_seq_len = 64
max_image_seq_len = 4096
noise_scale_mode = "resolution"
noise_scale = 1.0
noise_scale_base_image_seq_len = 64
noise_scale_max_value = 8.0
add_noise_scale_embedding = True

# Classifier-free guidance unconditional-drop probabilities (applied per sample).
cfg_txt_uncond_drop_prob = 0.1
cfg_img_uncond_drop_prob = 0.0
cfg_txtimg_uncond_drop_prob = 0.1
cfg_is_uncond_drop_independent = False

# EMA of the unified model.
ema_decay = 0.9999


# -----------------------------------------------------------------------------
# Understanding (CE on text tokens)
# -----------------------------------------------------------------------------
add_gen_tokens_for_und = False
pad_dummy_image_gen = False
enable_und_loss = False
# if not freeze_backbone or not freeze_llm:
#     assert enable_und_loss


# -----------------------------------------------------------------------------
# Resume
# -----------------------------------------------------------------------------
auto_resume = os.environ.get("RESUME") == "1"
resume_ds = auto_resume


# -----------------------------------------------------------------------------
# Model size (LLM backbone)
# -----------------------------------------------------------------------------
VOCAB_SIZE = 151936

# 8B dense
HIDDEN_SIZE = 4096
HEAD_DIM = 128
NUM_ATTENTION_HEAD = 32
NUM_KV_ATTENTION_HEAD = 8
MLP_RATIO = 12288 / 4096
EXTRA_NUM_LAYER = 6
EXTRA_NUM_LAYER_POST = post_layer_num
NUM_LAYER = 36 + EXTRA_NUM_LAYER + EXTRA_NUM_LAYER_POST

model_type = "QWEN3_MoEMoT"

if llm_data_config is not None:
    llm_data_config['vocab_file'] = VOCAB_FILE


# -----------------------------------------------------------------------------
# Checkpoint
# -----------------------------------------------------------------------------
SAVE_CKPT_FOLDER = os.environ["SAVE_CKPT_FOLDER"]
CHECKPOINT_EVERY = int(os.environ["SAVE_STEPS"])


ckpt = dict(
    enable_save_ckpt=True,
    save_ckpt_folder=SAVE_CKPT_FOLDER,
    load_ckpt_folder=MODEL_ONLY_FOLDER,
    # load_ckpt_info: path = ckpt dir; content = restored states
    # ("model" / "sampler" / "optimizer" / "scheduler" / "all");
    # ckpt_type = format ("internevo" / "llama" / "hf_llama").
    load_ckpt_info=dict(
        path=MODEL_ONLY_FOLDER,
        content=(load_optimizer,),
        ckpt_type="internevo",
    ),
    # When auto_resume=True the trainer reloads the latest snapshot from
    # save_ckpt_folder on restart (so the run survives hardware blips); set
    # resume_ds=True to also restore the data sampler.
    auto_resume=auto_resume,
    resume_ds=resume_ds,
    checkpoint_every=CHECKPOINT_EVERY,
    oss_snapshot_freq=CHECKPOINT_EVERY,
    async_upload=False,
    async_upload_tmp_folder="/dev/shm/sensenovalm_tmp_ckpt/",
)


# -----------------------------------------------------------------------------
# Data loader
# -----------------------------------------------------------------------------
data = dict(
    type="multimodal_streaming",
    use_packed_ds=True,
    seq_len=SEQ_LEN,
    micro_num=grad_accm,
    micro_bsz=1,
    pack_sample_into_one=False,
    total_steps=total_steps,
    total_epochs=1,
    skip_batches="",
    min_length=50,
    train_folder=None,  # SenseNovaVL drives this via data.meta_path
    empty_cache_and_diag_interval=200,
    diag_outlier_ratio=1.1,
    num_workers=int(os.environ.get("TRAIN_WORKERS", 8)),
    rampup_batch_size="",
    # vision / multimodal
    conv_style=conv_style,
    meta_path=mm_data_path,
    enable_routing=True,
    allow_overflow=False,
    tokenizer_path=TOKENIZER_PATH,
    hf_image_size=512,
    image_size=512,
    force_image_size=512,
    patch_size=16,
    down_sample_ratio=down_sample_ratio,
    pad2square=False,
    use_thumbnail=False,
    group_by_length=False,
    dynamic_image_size=True,
    dynamic_image_version=dynamic_image_version,
    max_pixels=max_pixels,
    min_pixels=min_pixels,
    max_pixels_gen=max_pixels_gen,
    min_pixels_gen=min_pixels_gen,
    min_num_frame=min_num_frame,
    max_num_frame=max_num_frame,
    min_dynamic_patch=1,
    max_dynamic_patch=12,
    # packing
    num_images_expected=num_imgs,
    max_packed_tokens=SEQ_LEN,
    max_buffer_size=10,
    log_freq=1000,
    strict_mode=False,
    split_data_chunk=True,
    data_augment=False,
    replacement=dataset_replacement,
    # LLM-text mixing
    llm_data_config=llm_data_config,
    llm_data_weights=llm_data_weights,
    mm_cc_data_weights=mm_cc_data_weights,
    nlp_mm_sampling_fixed_token=True,
    # loss reduction
    loss_reduction='square',
    loss_reduction_all_gather=True,
    use_bos=False,
    use_eos=True,
    # generation
    candidate_resolutions_for_gen=[(256, 256)],
    cfg_txt_uncond_drop_prob=cfg_txt_uncond_drop_prob,
    cfg_img_uncond_drop_prob=cfg_img_uncond_drop_prob,
    cfg_txtimg_uncond_drop_prob=cfg_txtimg_uncond_drop_prob,
    cfg_is_uncond_drop_independent=cfg_is_uncond_drop_independent,
    enabel_und_loss=enable_und_loss,
)


# -----------------------------------------------------------------------------
# Model (LLM backbone + MoT image-gen branch + ViT adapter)
# -----------------------------------------------------------------------------
model = dict(
    # backbone shape
    head_dim=HEAD_DIM,
    num_attention_heads=NUM_ATTENTION_HEAD,
    num_kv_attention_heads=NUM_KV_ATTENTION_HEAD,
    hidden_size=HIDDEN_SIZE,
    mlp_ratio=MLP_RATIO,
    vocab_size=VOCAB_SIZE,
    num_layers=NUM_LAYER,
    extra_num_layers=EXTRA_NUM_LAYER,
    extra_num_layers_post=EXTRA_NUM_LAYER_POST,
    max_position_embeddings=262144,
    norm_type="rmsnorm",
    layer_norm_epsilon=1e-6,
    qkv_bias=False,
    rope_base=5000000.0,
    rope_scaling_factor=1.0,
    use_sliding_window=False,
    multiple_of=1,
    qk_interleaved=False,
    attention_type="SWA",
    apply_post_layer_norm=False,
    embed_grad_scale=1,
    embed_split_hidden=True,
    parallel_output=True,
    mlp_layer_fusion=False,
    attention_selective_checkpoint=False,
    num_chunks=1,
    # activation checkpointing fraction: True/False/[0-1]
    checkpoint=1,
    use_flash_attn=True,
    use_cache=False,
    pure_llm=False,
    dtype="torch.bfloat16",
    # pretrained
    model_name_or_path=MODEL_NAME_OR_PATH,
    vision_path=VIT_PATH,
    llm_path=LLM_PATH,
    mlp_path=MLP_PATH,
    # freeze / trainable
    # freeze_llm=freeze_llm,
    # freeze_mlp=freeze_mlp,
    # freeze_backbone=freeze_backbone,
    # train_buffer=train_buffer,
    # unfreeze_post_buffer=unfreeze_post_buffer,
    # unfreeze_mot_gen=unfreeze_mot_gen,
    # unfreeze_vit_layers=0,
    # unfreeze_lm_head=False,
    routing_flex_64=True,
    routing_boundary_rope=True,
    train_llm=train_llm,
    train_mot_gen=train_mot_gen,
    train_fm_modules=train_fm_modules,
    train_backbone=train_backbone,
    train_mlp=train_mlp,
    train_pre_buffer=train_pre_buffer,
    train_post_buffer=train_post_buffer,
    train_lm_head=train_lm_head,
    train_vit_last_n=train_vit_last_n,
    # MoT branch + vision adapter
    mot_model=True,
    mot_random_init=mot_random_init,
    vision_select_layer=-1,
    image_fold=None,
    ps_version='v2',
    down_sample_ratio=down_sample_ratio,
    # flow-matching image generation
    timestep_shift=1,
    time_schedule=time_schedule,
    time_shift_type=time_shift_type,
    base_shift=base_shift,
    max_shift=max_shift,
    base_image_seq_len=base_image_seq_len,
    max_image_seq_len=max_image_seq_len,
    noise_scale_mode=noise_scale_mode,
    noise_scale_base_image_seq_len=noise_scale_base_image_seq_len,
    add_noise_scale_embedding=add_noise_scale_embedding,
    noise_scale_max_value=noise_scale_max_value,
    noise_scale=noise_scale,
    P_mean=P_mean,
    P_std=P_std,
    t_eps=0.05,
    fm_head_dim=1536,
    fm_head_layers=2,
    fm_head_mlp_ratio=1,
    # ViT adapter (zero local layers; pretrained ViT weights come from HF).
    vit_cfg=dict(
        num_hidden_layers=0,
        hidden_size=1024,
        intermediate_size=4096,
        num_attention_heads=16,
        hidden_act='gelu',
        norm_type="layer_norm",
        qkv_bias=True,
        proj_bias=True,
        qk_normalization=False,
        dropout=0,
        drop_path_rate=0.0,
        use_flash_attn=True,
        gradient_checkpointing=True,
        encode_checkpointing=True,
        use_moe=False,
        llm_hidden_size=HIDDEN_SIZE,
        moe_cfg=dict(
            moe_type="GShard_VL",
            num_experts=8,
            num_routed_experts=4,
            use_residual=True,
            num_shared_experts=4,
            shared_expert_intermediate_size=int(768 * 4),
            use_weighted_residual=False,
            routed_expert_jitter=True,
            jitter_epsilon=0.05,
            coef_loss_after_mean=True,
            coef_linear_bias=False,
            capacity_factor=1.2,
            eval_capacity_factor=1.4,
            min_capacity=4,
            noisy_gate_policy="RSample_before",
            moe_intermediate_size=768,
            drop_tokens=True,
            use_rts=False,
            laux_allreduce="all_nodes",
            moe_output_scale=4.0,
            moe_coeff_ratio=0.5,
            split_size=4,
            multiple_of=128,
        ),
    ),
)


# -----------------------------------------------------------------------------
# EMA copy of the model
# -----------------------------------------------------------------------------
averaged_model = dict(
    enable=True,
    decay=ema_decay,
    multi_avg_fn="ema",
    use_buffers=False,
)


# -----------------------------------------------------------------------------
# Optimizer / scheduler / loss
# -----------------------------------------------------------------------------
adam = dict(
    lr=lr,
    adam_beta1=0.9,
    adam_beta2=0.95,
    adam_eps=1e-08,
    adam_beta2_c=0,
    weight_decay=weight_decay,
)

lr_scale = dict(
    vit_layer_decay_rate=1.0,
    moe_layer_decay_rate=1.0,
    vit_woinit_layer_decay_rate=1.0,
    mlp_lr_scale=mlp_lr_scale,
    mot_gen_lr_scale=mot_gen_lr_scale,
    fm_modules_lr_scale=fm_modules_lr_scale,
    moe_wg_lr_scale=1.0,
    moe_coeff_lr_scale=1.0,
)

lr_scheduler = dict(
    total_steps=total_steps,
    init_steps=init_steps,
    warmup_ratio=0.0,
    last_epoch=-1,
    eta_min=min_lr_ratio,
)

beta2_scheduler = dict(
    init_beta2=adam["adam_beta2"],
    c=adam["adam_beta2_c"],
    cur_iter=-1,
)

# FP16 loss-scaling. Hard-pinned to scale=1 since we train in bf16.
grad_scaler = dict(
    fp16=dict(initial_scale=1, min_scale=1, growth_interval=1000),
    growth_factor=1,
    backoff_factor=1,
    max_scale=1,
    hysteresis=2,
)

hybrid_zero_optimizer = dict(
    cpu_offload=os.environ.get("CPU_OFFLOAD") == "1",
    overlap_sync_grad=True,
    overlap_sync_param=False,
    reduce_bucket_size=256 * 1024 * 1024,
    clip_grad_norm=1.0,
)

loss = dict(
    label_smoothing=0,
    image_gen_loss_coef=1.0,
    mtp_loss_coeff=0.1,
)


# -----------------------------------------------------------------------------
# Parallelism
# -----------------------------------------------------------------------------
# zero1   : ZeRO-1 sharding. size<=0 → match DP size; size==1 → disable.
# tensor  : TP mode in {"mtp","msp","fsp","isp"}. We use ISP (intern sequence
#           parallel, decouples TP from SP, composes with weight parallel).
# pipeline: ``interleaved_overlap`` overlaps comm with interleaved PP scheduler.
# weight  : weight parallel; ``overlap=True`` hides allgather/reduce-scatter.
# expert / expert_weight / expert_zero1: same options for MoE experts.
parallel = dict(
    zero1=dict(size=zero1_size, fsdp=False),
    tensor=dict(size=tp_size, mode="isp"),
    pipeline=dict(size=pp_size, interleaved_overlap=True),
    weight=dict(size=wp_size, overlap=True, memory_pool=False),
    expert=dict(size=1),
    expert_zero1=dict(size=1),
    expert_weight=dict(size=1, overlap=True, launch_allgather_before="wo", forward_overlap_per="layer"),
)


# -----------------------------------------------------------------------------
# Monitoring / system flags
# -----------------------------------------------------------------------------
monitor = dict(
    alert=dict(
        enable_feishu_alert=False,
        feishu_alert_address=None,   # feishu webhook URL
        light_monitor_address=None,  # light_monitor heartbeat target
        alert_file_path=f"llm_alter/{JOB_NAME}_alert.log",
    ),
    tensorboard=dict(queue_max_length=10, interval_step=5),
)
tensorboard = dict(queue_max_length=100)

cudnn_benchmark = False
cudnn_deterministic = False
use_fp32_norm = False
MP_SPAWN = False
