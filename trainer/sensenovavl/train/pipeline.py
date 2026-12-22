# Copyright (c) SenseNovaLM contributors. Licensed under Apache-2.0.
import torch

from sensenovalm.core.context import Config
from sensenovalm.core.context import global_context as gpc
from sensenovalm.utils.logger import get_logger
from sensenovavl.model.sensenovavl_moe_chat import (
    SenseNovaVLChatConfig,
    build_pipeline_partition_mot_model,
)

from sensenovavl.utils.checkpoint import (
    load_pretrained_llm,
    load_pretrained_mlp,
    load_pretrained_model,
    load_pretrained_vit,
)

from sensenovalm.model.modules.mha import (
    configure_routing_flex_64,
    configure_routing_boundary_rope,
)

# global llm logger
logger = get_logger(__file__)


def get_model(model_args, data_args):
    if gpc.is_rank_for_log():
        logger.info("Building SenseNovaVLChatConfig...")

    # add for routing
    configure_routing_flex_64(
        enabled=bool(model_args.get("routing_flex_64", False)),
        dynamic_compile=bool(
            model_args.get("routing_flex_dynamic_compile", False)
        ),
        recompile_limit=int(
            model_args.get("routing_flex_recompile_limit", 8)
        ),
    )

    configure_routing_boundary_rope(
        bool(model_args.get("routing_boundary_rope", False)),
    )

    load_hf_vit = False
    load_hf_llm = False
    load_hf_mlp = False
    load_hf_model = False
    if model_args.get("vision_path", None) is not None:
        load_hf_vit = True
    if model_args.get("llm_path", None) is not None:
        load_hf_llm = True
    if model_args.get("mlp_path", None) is not None:
        load_hf_mlp = True
    if model_args.get("model_name_or_path", None) is not None:
        load_hf_model = True

    if load_hf_model is True:
        if gpc.is_rank_for_log():
            logger.info(
                "When the model_path is not empty, the model_path will be loaded in priority. \
                Please set the model_path to None if want to load model from seperate path."
            )

    vit_cfg = model_args.vit_cfg
    vit_cfg.downsample_ratio = data_args.down_sample_ratio
    
    if load_hf_vit or load_hf_model:
        vit_cfg.image_size = data_args.hf_image_size
    else:
        vit_cfg.image_size = data_args.image_size

    vision_select_layer = model_args.get("vision_select_layer", -1)
    image_fold = model_args.get("image_fold", None)
    ps_version = model_args.get("ps_version", "V2")
    moe_location = model_args.get("moe_location", "")
    llm_config = model_args

    if "use_moe" not in vit_cfg:
        vit_cfg.use_moe = False
    moe_kwargs = model_args.moe_kwargs
    if model_args.use_moe:
        assert moe_location in ["vision", "llm"], (
            "moe_location is not specified. if you want to use moe, "
            "please set moe_location to 'vision' or 'llm', else set num_experts to 1."
        )
        if moe_location == "vision":
            vit_cfg.use_moe = True
            vit_cfg.moe_cfg = moe_kwargs
            vit_cfg.moe_layer_kwargs = model_args.get("moe_layer_kwargs", {})
            vit_cfg.moe_cfg["num_routed_experts"] = moe_kwargs.top_k

    if gpc.is_rank_for_log():
        logger.info(f"llm_config: {llm_config}")
        logger.info(f"vit_config: {vit_cfg}")

    llm_config = Config(llm_config)

    sensenovavl_chat_config = SenseNovaVLChatConfig(
        vision_config=vit_cfg,
        llm_config=llm_config,
        downsample_ratio=data_args.down_sample_ratio,
        select_layer=vision_select_layer,
        image_fold=image_fold,
        ps_version=ps_version,
        img_context_token_id=data_args.get("img_context_token_id", None),
        img_start_token_id=data_args.get("img_start_token_id", None),
        force_image_size=data_args.force_image_size,
        image_gen_loss_weight=gpc.config.loss.get("image_gen_loss_coef", 0.0),
        timestep_shift=model_args.timestep_shift,
        time_schedule=model_args.time_schedule,
        time_shift_type=model_args.time_shift_type,
        base_shift=model_args.base_shift,
        max_shift=model_args.max_shift,
        base_image_seq_len=model_args.base_image_seq_len,
        max_image_seq_len=model_args.max_image_seq_len,
        noise_scale_mode=model_args.noise_scale_mode,
        noise_scale_base_image_seq_len=model_args.noise_scale_base_image_seq_len,
        add_noise_scale_embedding=model_args.add_noise_scale_embedding,
        noise_scale_max_value=model_args.noise_scale_max_value,
        noise_scale=model_args.noise_scale,
        P_mean=model_args.P_mean,
        P_std=model_args.P_std,
        t_eps=model_args.t_eps,
        fm_head_dim=model_args.fm_head_dim,
        fm_head_layers=model_args.fm_head_layers,
        fm_head_mlp_ratio=model_args.fm_head_mlp_ratio,
        extra_num_layers_post=model_args.extra_num_layers_post,
    )

    if gpc.is_rank_for_log():
        logger.info("Building SenseNovaVLChatMoTModel...")
    model = build_pipeline_partition_mot_model(config=sensenovavl_chat_config, vision_model=None, language_model=None)

    # wait model building completed for all ranks
    torch.distributed.barrier()

    if load_hf_model:
        if gpc.is_rank_for_log():
            logger.info("Loading pretrained whole model...")

        load_pretrained_model(model, vit_cfg, llm_config, model_args.model_name_or_path)

    if load_hf_vit and hasattr(model, "vision_model"):
        if gpc.is_rank_for_log():
            logger.info("Loading pretrained ViT...")
        message = load_pretrained_vit(model.vision_model, model_args=vit_cfg, model_path=model_args.vision_path)
        if gpc.is_rank_for_log():
            logger.info(message)

    if load_hf_llm and hasattr(model, "language_model"):
        if gpc.is_rank_for_log():
            logger.info("Loading pretrained LLM...")

        message = load_pretrained_llm(model.language_model, llm_config, model_args.llm_path)
        if gpc.is_rank_for_log():
            logger.info(message)

    if load_hf_mlp and hasattr(model, "mlp1"):
        if gpc.is_rank_for_log():
            logger.info("Loading pretrained MLP...")
        message = load_pretrained_mlp(model.mlp1, model_args.mlp_path)
        if gpc.is_rank_for_log():
            logger.info(message)

    model.config.force_image_size = data_args.force_image_size
    model.config.vision_config.image_size = data_args.force_image_size
    model.num_image_token = int(
        (data_args.force_image_size // data_args.patch_size) ** 2 * (data_args.down_sample_ratio**2)
    )

    if hasattr(model, "vision_model"):
        model.vision_model.gradient_checkpointing = vit_cfg.gradient_checkpointing
        model.vision_model.encoder.gradient_checkpointing = vit_cfg.encode_checkpointing

    # # NOTE: postlayer ---- #
    # if model_args.train_buffer:
    #     logger.info(f"Only train buffer with extra {gpc.config.model.extra_num_layers} layers")
    #     for name, param in model.named_parameters():
    #         parts = name.split('.')
    #         if (
    #             "_h" in name
    #             or "_w" in name
    #             or "_hw" in name
    #             or "vision_model" in name
    #             or (len(parts) > 2 and parts[2].isdigit() and int(parts[2]) < gpc.config.model.extra_num_layers)
    #         ):
    #             param.requires_grad = True
    #         else:
    #             param.requires_grad = False
    # else:
    #      logger.info(f"Train the whole model with {gpc.config.model.num_layers} layers")


    # def _freeze_params(module):
    #     for param in module.parameters():
    #         param.requires_grad = False

    # if model_args.freeze_backbone:
    #     if hasattr(model, "vision_model"):
    #         model.vision_model = model.vision_model.eval()
    #         _freeze_params(model.vision_model)

    # if model_args.freeze_llm:
    #     if hasattr(model, "language_model"):
    #         model.language_model = model.language_model.eval()
    #         _freeze_params(model.language_model)

    # if model_args.unfreeze_lm_head:
    #     if hasattr(model, "language_model"):
    #         model.language_model.output.requires_grad = True

    # if model_args.freeze_mlp:
    #     if hasattr(model, "mlp1"):
    #         _freeze_params(model.mlp1)

    # if model_args.unfreeze_vit_layers != 0:
    #     if hasattr(model, "vision_model"):
    #         layers = model.vision_model.encoder.layers[model_args.unfreeze_vit_layers :]
    #         for k, v in layers.named_parameters():
    #             logger.info(f"Unfreezing ViT layer: {k}")
    #             v.requires_grad = True

    #     logger.info("Finished Initializing Model.")

    # if getattr(model_args, "unfreeze_post_buffer", False):
    #     assert model_args.extra_num_layers_post > 0
    #     for name, param in model.named_parameters():
    #         parts = name.split('.')
    #         if (
    #             (len(parts) > 2 and parts[2].isdigit() and int(parts[2]) >= model_args.num_layers-model_args.extra_num_layers_post)
    #         ):
    #             param.requires_grad = True

    # if getattr(model_args, "unfreeze_mot_gen", False):
    #     logger.info(f"Unfreeze generation branch in mot model")
    #     for name, param in model.named_parameters():
    #         if (
    #             "mot_gen" in name
    #         ):
    #             param.requires_grad = True
    # -------------------------------------------------------------------------
    # Select trainable modules
    #
    # Start with every parameter frozen, then enable modules selected by
    # positive train_* options.
    # -------------------------------------------------------------------------
    train_llm = bool(model_args.get("train_llm", False))
    train_mot_gen = bool(model_args.get("train_mot_gen", False))
    train_fm_modules = bool(
        model_args.get("train_fm_modules", False)
    )
    train_backbone = bool(
        model_args.get("train_backbone", False)
    )
    train_mlp = bool(model_args.get("train_mlp", False))

    train_buffer = bool(model_args.get("train_buffer", False))
    train_pre_buffer = bool(
        model_args.get("train_pre_buffer", False)
    )
    train_post_buffer = bool(
        model_args.get("train_post_buffer", False)
    )
    train_lm_head = bool(
        model_args.get("train_lm_head", False)
    )
    train_vit_last_n = int(
        model_args.get("train_vit_last_n", 0)
    )

    if train_vit_last_n < 0:
        raise ValueError("train_vit_last_n must be >= 0")

    selected_train_options = {
        "train_llm": train_llm,
        "train_mot_gen": train_mot_gen,
        "train_fm_modules": train_fm_modules,
        "train_backbone": train_backbone,
        "train_mlp": train_mlp,
        "train_buffer": train_buffer,
        "train_pre_buffer": train_pre_buffer,
        "train_post_buffer": train_post_buffer,
        "train_lm_head": train_lm_head,
        "train_vit_last_n": train_vit_last_n,
    }

    if not any(
        value
        for value in selected_train_options.values()
    ):
        raise ValueError(
            "No trainable modules selected. "
            "Enable at least one train_* option."
        )

    logger.info(
        "Selected train options: %s",
        selected_train_options,
    )

    # Freeze the complete model first.
    for param in model.parameters():
        param.requires_grad_(False)

    def _enable_module(module):
        """Enable gradients for every parameter in a module."""
        for param in module.parameters():
            param.requires_grad_(True)

    language_model = getattr(model, "language_model", None)

    # -------------------------------------------------------------------------
    # Entire language model
    #
    # This includes:
    # - token embedding
    # - normal LLM branch
    # - MoT generation branch
    # - pre/post buffer layers
    # - final norm
    # - LM head
    # -------------------------------------------------------------------------
    if train_llm and language_model is not None:
        for name, param in language_model.named_parameters():
            if "mot_gen" not in name:
                param.requires_grad_(True)

    # -------------------------------------------------------------------------
    # MoT generation branch inside language_model only
    #
    # This is useful when train_llm=False.
    # It enables parameters such as:
    # - attention.wq_mot_gen
    # - attention.wk_mot_gen
    # - attention.wv_mot_gen
    # - attention.wo_mot_gen
    # - feed_forward_mot_gen
    # - attention_norm_mot_gen
    # - ffn_norm_mot_gen
    # -------------------------------------------------------------------------
    if train_mot_gen and language_model is not None:
        for name, param in language_model.named_parameters():
            if "mot_gen" in name:
                param.requires_grad_(True)

    # -------------------------------------------------------------------------
    # Flow-matching image-generation modules
    #
    # This includes:
    # - fm_modules.vision_model_mot_gen
    # - fm_modules.timestep_embedder
    # - fm_modules.noise_scale_embedder
    # - fm_modules.fm_head
    # -------------------------------------------------------------------------
    if train_fm_modules and hasattr(model, "fm_modules"):
        _enable_module(model.fm_modules)

    # Understanding-side vision backbone.
    if train_backbone and hasattr(model, "vision_model"):
        _enable_module(model.vision_model)

    # Vision-to-LLM projector.
    if train_mlp and hasattr(model, "mlp1"):
        _enable_module(model.mlp1)

    # -------------------------------------------------------------------------
    # Buffer layers
    #
    # train_buffer=True is a shortcut that enables both pre-buffer and
    # post-buffer layers. If the model has no post-buffer, only pre-buffer
    # layers are enabled.
    # -------------------------------------------------------------------------
    enable_pre_buffer = train_buffer or train_pre_buffer
    enable_post_buffer = train_buffer or train_post_buffer

    # First extra_num_layers complete language-model layers.
    if enable_pre_buffer and language_model is not None:
        pre_buffer_count = int(model_args.extra_num_layers)

        if pre_buffer_count <= 0:
            raise ValueError(
                "Training pre-buffer requires "
                "extra_num_layers > 0"
            )

        if not hasattr(language_model, "layers"):
            raise ValueError(
                "language_model has no layers attribute"
            )

        for local_index, layer in enumerate(
            language_model.layers
        ):
            # layer_idx is the global layer index. local_index is used
            # only as a fallback.
            layer_index = int(
                getattr(layer, "layer_idx", local_index)
            )

            if layer_index < pre_buffer_count:
                _enable_module(layer)

    # Last extra_num_layers_post complete language-model layers.
    if enable_post_buffer and language_model is not None:
        post_buffer_count = int(
            model_args.extra_num_layers_post
        )

        if post_buffer_count <= 0:
            # train_buffer=True is valid when the architecture only has
            # pre-buffer layers. But explicitly requesting post-buffer is
            # considered an invalid configuration.
            if train_post_buffer:
                raise ValueError(
                    "train_post_buffer=True requires "
                    "extra_num_layers_post > 0"
                )
        else:
            if not hasattr(language_model, "layers"):
                raise ValueError(
                    "language_model has no layers attribute"
                )

            first_post_layer = (
                int(model_args.num_layers)
                - post_buffer_count
            )

            for local_index, layer in enumerate(
                language_model.layers
            ):
                layer_index = int(
                    getattr(layer, "layer_idx", local_index)
                )

                if layer_index >= first_post_layer:
                    _enable_module(layer)

    # LM output head only.
    if (
        train_lm_head
        and language_model is not None
        and hasattr(language_model, "output")
    ):
        _enable_module(language_model.output)

    # Last N layers of the understanding-side ViT.
    if (
        train_vit_last_n > 0
        and hasattr(model, "vision_model")
    ):
        vision_layers = model.vision_model.encoder.layers

        if train_vit_last_n > len(vision_layers):
            raise ValueError(
                f"train_vit_last_n={train_vit_last_n}, "
                f"but ViT has only {len(vision_layers)} layers"
            )

        for layer in vision_layers[-train_vit_last_n:]:
            _enable_module(layer)

    # -------------------------------------------------------------------------
    # Log the final trainability of every parameter.
    # -------------------------------------------------------------------------
    if gpc.is_rank_for_log():
        logger.info(
            "========== FINAL PARAMETER TRAINABILITY =========="
        )

        trainable_tensor_count = 0
        frozen_tensor_count = 0
        trainable_parameter_count = 0
        frozen_parameter_count = 0

        for name, param in model.named_parameters():
            if param.requires_grad:
                status = "TRAINABLE"
                trainable_tensor_count += 1
                trainable_parameter_count += param.numel()
            else:
                status = "FROZEN"
                frozen_tensor_count += 1
                frozen_parameter_count += param.numel()

            logger.info(
                "[PARAM_STATUS] %-9s | %-80s | "
                "shape=%s | numel=%d | dtype=%s",
                status,
                name,
                tuple(param.shape),
                param.numel(),
                str(param.dtype),
            )

        total_tensor_count = (
            trainable_tensor_count + frozen_tensor_count
        )
        total_parameter_count = (
            trainable_parameter_count + frozen_parameter_count
        )

        logger.info(
            "========== PARAMETER TRAINABILITY SUMMARY =========="
        )
        logger.info(
            "Trainable tensors: %d / %d",
            trainable_tensor_count,
            total_tensor_count,
        )
        logger.info(
            "Frozen tensors: %d / %d",
            frozen_tensor_count,
            total_tensor_count,
        )
        logger.info(
            "Trainable parameters: %d / %d (%.6f%%)",
            trainable_parameter_count,
            total_parameter_count,
            100.0
            * trainable_parameter_count
            / max(total_parameter_count, 1),
        )
        logger.info(
            "Frozen parameters: %d / %d (%.6f%%)",
            frozen_parameter_count,
            total_parameter_count,
            100.0
            * frozen_parameter_count
            / max(total_parameter_count, 1),
        )
        logger.info(
            "===================================================="
        )

    return model
