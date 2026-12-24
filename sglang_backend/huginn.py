"""Huginn's actual four-norm sandwich blocks in the native SGLang runtime.

Preserve Q/K bias before interleaved RoPE, all four block norms, and the tied
pre-coda/final norm. The two-norm retrofitted Raven block is not interchangeable.
The initial version retains the reference two-round BF16 RMSNorm semantics;
fused optimization requires separate numerical verification.
"""

import torch
from torch import nn
from sglang.srt.layers.linear import ColumnParallelLinear
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.models.llama import LlamaAttention, LlamaMLP
from sglang.srt.models.utils import WeightsMapper
from sglang.srt.utils import add_prefix
from .components import PreExecutor, PostExecutor
from .raven import RavenRecurrentExecutor


class ReferenceRMSNorm(nn.Module):
    def __init__(self, hidden, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden))

    def forward(self, x):
        xf = x.float()
        normalized = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(
            x.dtype
        )
        return normalized * self.weight


class HuginnAttention(LlamaAttention):
    def __init__(self, config, layer_id, quant_config, prefix):
        super().__init__(
            config=config,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            layer_id=layer_id,
            rope_theta=config.rope_theta,
            rope_scaling=None,
            rope_is_neox_style=False,
            max_position_embeddings=config.max_position_embeddings,
            quant_config=quant_config,
            prefix=prefix,
            bias=False,
        )
        assert (
            self.num_heads == self.total_num_heads
            and self.num_kv_heads == self.total_num_kv_heads
        )
        self.qk_bias = nn.Parameter(torch.zeros(2, 1, self.num_heads, self.head_dim))
        self.register_buffer(
            "reference_freqs",
            torch.empty(
                config.max_position_embeddings,
                1,
                self.head_dim // 2,
                2,
                dtype=torch.float32,
            ),
            persistent=False,
        )

    def forward_prepare_native(self, positions, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q + self.qk_bias[0].reshape(1, -1)
        k = k + self.qk_bias[1].reshape(1, -1)
        # Use the actual serialized Huginn frequency buffer. Its reference
        # operation casts Q/K to FP32, rotates interleaved pairs, then casts
        # back; a generic Llama cache conversion need not preserve this path.
        shape = q.shape
        q = q.reshape(-1, self.num_heads, self.head_dim)
        k = k.reshape(-1, self.num_kv_heads, self.head_dim)
        combined = torch.cat([q, k], dim=1).unflatten(-1, (-1, 2)).float()
        freqs = self.reference_freqs[positions]
        rotated = (
            torch.stack(
                [
                    combined[..., 0] * freqs[..., 0] - combined[..., 1] * freqs[..., 1],
                    combined[..., 1] * freqs[..., 0] + combined[..., 0] * freqs[..., 1],
                ],
                dim=-1,
            )
            .flatten(-2)
            .to(q.dtype)
        )
        q, k = rotated.split([self.num_heads, self.num_kv_heads], dim=1)
        q = q.reshape(shape)
        k = k.reshape(shape[0], self.kv_size)
        return q, k, v


class HuginnBlock(nn.Module):
    def __init__(self, config, layer_id, quant_config, prefix):
        super().__init__()
        for i in range(1, 5):
            setattr(
                self, f"norm_{i}", ReferenceRMSNorm(config.hidden_size, config.norm_eps)
            )
        self.self_attn = HuginnAttention(
            config, layer_id, quant_config, add_prefix("self_attn", prefix)
        )
        self.mlp = ReferenceMLP(
            config.hidden_size,
            config.intermediate_size,
            "silu",
            quant_config,
            add_prefix("mlp", prefix),
        )

    def forward(self, positions, x, forward_batch):
        x = self.norm_2(self.self_attn(positions, self.norm_1(x), forward_batch) + x)
        return self.norm_4(self.mlp(self.norm_3(x), forward_batch) + x)


class ReferenceMLP(LlamaMLP):
    def forward(self, x, forward_batch=None, use_reduce_scatter=False):
        del forward_batch
        gate_up, _ = self.gate_up_proj(x)
        gate, up = gate_up.chunk(2, dim=-1)
        # The checkpoint materializes BF16 SiLU before the BF16 product.
        activated = torch.nn.functional.silu(gate) * up
        output, _ = self.down_proj(activated, skip_all_reduce=use_reduce_scatter)
        return output


class HuginnPostExecutor(PostExecutor):
    def __init__(self, blocks, final_norm, lm_head, config):
        super().__init__(blocks, final_norm, lm_head, config)
        self.input_norm = final_norm

    def forward(self, state, input_ids, forward_batch):
        from .contracts import RecurrentState

        normalized = RecurrentState(
            hidden=self.input_norm(state.hidden),
            positions=state.positions,
            injected=state.injected,
        )
        return super().forward(normalized, input_ids, forward_batch)


def build_huginn(config, quant_config, prefix):
    assert config.hidden_size == 5280 and config.head_dim == 96 and config.qk_bias
    assert not getattr(config, "test_time_noise", 0)

    def blocks(count, name, offset=0):
        return nn.ModuleList(
            HuginnBlock(
                config, offset + i, quant_config, add_prefix(f"{name}.{i}", prefix)
            )
            for i in range(count)
        )

    embedding = VocabParallelEmbedding(
        config.vocab_size,
        config.hidden_size,
        quant_config=quant_config,
        prefix=add_prefix("embed_tokens", prefix),
    )
    pre = PreExecutor(
        embedding,
        blocks(config.n_layers_in_prelude, "pre"),
        embed_scale=float(config.init_values["embed_scale"]),
        init_std=float(config.init_values["std"]),
    )
    recurrent = RavenRecurrentExecutor(
        ColumnParallelLinear(
            config.hidden_size * 2,
            config.hidden_size,
            bias=False,
            gather_output=True,
            quant_config=quant_config,
            prefix=add_prefix("adapter", prefix),
        ),
        blocks(
            config.n_layers_in_recurrent_block, "recurrent", config.n_layers_in_prelude
        ),
    )
    head = ParallelLMHead(
        config.vocab_size,
        config.hidden_size,
        quant_config=quant_config,
        prefix=add_prefix("lm_head", prefix),
    )
    assert config.tie_embeddings
    head.tie_weights(embedding)
    final_norm = ReferenceRMSNorm(config.hidden_size, config.norm_eps)
    post = HuginnPostExecutor(
        blocks(
            config.n_layers_in_coda,
            "post",
            config.n_layers_in_prelude + config.n_layers_in_recurrent_block,
        ),
        final_norm,
        head,
        config,
    )
    return pre, recurrent, post


_MAPPER = WeightsMapper(
    orig_to_new_substr={
        ".attn.Wqkv.": ".self_attn.qkv_proj.",
        ".attn.proj.": ".self_attn.o_proj.",
        ".attn.qk_bias": ".self_attn.qk_bias",
        ".mlp.fc.": ".mlp.gate_up_proj.",
        ".mlp.proj.": ".mlp.down_proj.",
    }
)


def map_huginn_component(name):
    return _MAPPER.apply_list([name])[0]


def load_huginn_freqs(model, weight):
    assert (
        weight.ndim == 5
        and weight.shape[0] == weight.shape[2] == 1
        and weight.shape[-1] == 2
    )
    count = 0
    for module in model.modules():
        if isinstance(module, HuginnAttention):
            target = module.reference_freqs
            assert (
                target.shape[0] <= weight.shape[1]
                and target.shape[1:] == weight.shape[2:]
            )
            target.copy_(
                weight[0, : target.shape[0]].to(
                    device=target.device, dtype=target.dtype
                )
            )
            count += 1
    assert (
        count
        == model.config.n_layers_in_prelude
        + model.config.n_layers_in_recurrent_block
        + model.config.n_layers_in_coda
    )
