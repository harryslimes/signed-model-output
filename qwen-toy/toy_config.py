"""The toy Qwen3.5 text configuration (see README.md, "The toy and its deviations").

Qwen3.5-0.8B text model, for comparison: hidden 1,024; 24 layers (18 Gated DeltaNet + 6 gated
attention, 3:1); DeltaNet 16 QK heads and 16 V heads of dim 128; attention 8 q / 2 KV heads of dim
256; partial rotary 0.25, theta 1e7; FFN 3,584; vocab 248,320; tied embeddings; rms_norm_eps 1e-6.
"""

from transformers import Qwen3_5TextConfig

TOY = dict(
    vocab_size=4096,
    hidden_size=256,
    intermediate_size=896,          # 3.5 x hidden, as in the 0.8B (3,584 / 1,024)
    num_hidden_layers=4,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    # gated full attention
    num_attention_heads=4,
    num_key_value_heads=1,          # GQA ratio 4, as in the 0.8B (8 / 2)
    head_dim=64,
    attention_bias=False,
    rope_parameters=dict(rope_type="default", rope_theta=10_000_000, partial_rotary_factor=0.25,
                         mrope_section=[3, 3, 2], mrope_interleaved=True),
    # Gated DeltaNet
    linear_num_key_heads=2,
    linear_num_value_heads=4,       # 2 V heads per QK head (the 0.8B has 1; the 4B and up have 2)
    linear_key_head_dim=32,
    linear_value_head_dim=32,
    linear_conv_kernel_dim=4,
    hidden_act="silu",
    rms_norm_eps=1e-6,
    tie_word_embeddings=True,
    max_position_embeddings=4096,
    initializer_range=0.02,
    bos_token_id=0,
    eos_token_id=0,
    pad_token_id=0,
)


def toy_config() -> Qwen3_5TextConfig:
    return Qwen3_5TextConfig(**TOY)
