# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch

from functools import partial

from .modeling import ImageEncoderViT, MaskDecoder, PromptEncoder, Sam, TwoWayTransformer


# 修改 build_sam.py

def build_sam_vit_h(checkpoint=None, use_pdc=False, pdc_kernel_size=3, pdc_every=2):
    return _build_sam(
        encoder_embed_dim=1280,
        encoder_depth=32,
        encoder_num_heads=16,
        encoder_global_attn_indexes=[7, 15, 23, 31],
        checkpoint=checkpoint,
        use_pdc=use_pdc,
        pdc_kernel_size=pdc_kernel_size,
        pdc_every=pdc_every,
    )


build_sam = build_sam_vit_h


def build_sam_vit_l(checkpoint=None, use_pdc=False, pdc_kernel_size=3, pdc_every=2):
    return _build_sam(
        encoder_embed_dim=1024,
        encoder_depth=24,
        encoder_num_heads=16,
        encoder_global_attn_indexes=[5, 11, 17, 23],
        checkpoint=checkpoint,
        use_pdc=use_pdc,
        pdc_kernel_size=pdc_kernel_size,
        pdc_every=pdc_every,
    )


def build_sam_vit_b(checkpoint=None, use_pdc=False, pdc_kernel_size=3, pdc_every=2):
    return _build_sam(
        encoder_embed_dim=768,
        encoder_depth=12,
        encoder_num_heads=12,
        encoder_global_attn_indexes=[2, 5, 8, 11],
        checkpoint=checkpoint,
        use_pdc=use_pdc,
        pdc_kernel_size=pdc_kernel_size,
        pdc_every=pdc_every,
    )


sam_model_registry = {
    "default": build_sam_vit_h,
    "vit_h": build_sam_vit_h,
    "vit_l": build_sam_vit_l,
    "vit_b": build_sam_vit_b,
}


# 修改 build_sam.py

def _build_sam(
        encoder_embed_dim,
        encoder_depth,
        encoder_num_heads,
        encoder_global_attn_indexes,
        checkpoint=None,
        use_pdc=False,  # 新增参数
        pdc_kernel_size=3,  # 新增参数
        pdc_every=2,  # 新增参数
):
    prompt_embed_dim = 256
    image_size = 1024
    vit_patch_size = 16
    image_embedding_size = image_size // vit_patch_size
    sam = Sam(
        image_encoder=ImageEncoderViT(
            depth=encoder_depth,
            embed_dim=encoder_embed_dim,
            img_size=image_size,
            mlp_ratio=4,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            num_heads=encoder_num_heads,
            patch_size=vit_patch_size,
            qkv_bias=True,
            use_rel_pos=True,
            global_attn_indexes=encoder_global_attn_indexes,
            window_size=14,
            out_chans=prompt_embed_dim,
            use_pdc=use_pdc,  # 新增参数
            pdc_kernel_size=pdc_kernel_size,  # 新增参数
            pdc_every=pdc_every,  # 新增参数
        ),
        prompt_encoder=PromptEncoder(
            embed_dim=prompt_embed_dim,
            image_embedding_size=(image_embedding_size, image_embedding_size),
            input_image_size=(image_size, image_size),
            mask_in_chans=16,
        ),
        mask_decoder=MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(
                depth=2,
                embedding_dim=prompt_embed_dim,
                mlp_dim=2048,
                num_heads=8,
            ),
            transformer_dim=prompt_embed_dim,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
        ),
        pixel_mean=[123.675, 116.28, 103.53],
        pixel_std=[58.395, 57.12, 57.375],
    )
    sam.eval()
    if checkpoint is not None:
        with open(checkpoint, "rb") as f:
            state_dict = torch.load(f)

        # 处理权重加载
        # 过滤掉不匹配的键
        model_dict = sam.state_dict()
        pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and model_dict[k].shape == v.shape}

        # 显示加载信息
        missing_keys = set(model_dict.keys()) - set(pretrained_dict.keys())
        unexpected_keys = set(state_dict.keys()) - set(model_dict.keys())

        print(f"成功加载 {len(pretrained_dict)}/{len(model_dict)} 层参数")
        print(f"缺失的键数量: {len(missing_keys)}")
        print(f"未预期的键数量: {len(unexpected_keys)}")

        # 加载匹配的权重
        model_dict.update(pretrained_dict)
        sam.load_state_dict(model_dict)

    return sam
