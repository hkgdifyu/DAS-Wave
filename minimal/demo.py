"""A readable, single-checkpoint DAS-Wave example. No imports from das-wave."""
import argparse
from importlib import import_module
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def make_cache(model):
    """Use the checkpoint's dictionary cache. Change reads only during drafting."""
    base = import_module(type(model).__module__).HuginnDynamicCache
    cfg = model.config
    start = cfg.n_layers_in_prelude
    layers = cfg.n_layers_in_recurrent_block
    final = start + (cfg.mean_recurrence - 1) * layers

    class DraftCache(base):
        drafting = False

        def update(self, key_states, value_states, step_idx_tensor, lookup_strategy=None):
            k, v = super().update(key_states, value_states, step_idx_tensor, lookup_strategy)
            slot = int(step_idx_tensor)
            if not self.drafting or slot < start:
                return k, v
            source = final + (slot - start) % layers
            prefix = k.shape[-2] - key_states.shape[-2]

            def read(table, current):
                past = torch.stack([table[source][i] for i in range(prefix)], dim=-2)
                return torch.cat([past, current], dim=-2)

            return read(self.key_cache, key_states), read(self.value_cache, value_states)

    return DraftCache()


@torch.inference_mode()
def decode(model, ids, eos, limit, wave):
    depth = model.config.mean_recurrence
    cache = make_cache(model)
    generated = []

    def forward(x, steps, state=None):
        pos = torch.arange(x.size(1), device=ids.device) + cache.get_seq_length()
        return model(input_ids=x, input_states=state, cache_position=pos, num_steps=steps,
                     past_key_values=cache, use_cache=True, init_scale=0.0)

    # The newest accepted token is the anchor, not yet in the cache.
    generated.append(int(forward(ids, depth).logits[0, -1].argmax()))
    while len(generated) < limit and generated[-1] != eos:
        anchor = ids.new_tensor([[generated[-1]]])
        if not wave:
            generated.append(int(forward(anchor, depth).logits[0, -1].argmax()))
            continue

        width = 4
        guesses = anchor.expand(1, width).clone()
        state = None
        cache.drafting = True
        for r in range(4):
            w = min(width, 2 + r)
            block = torch.cat([anchor, guesses[:, :w-1]], dim=1)
            result = forward(block, 2, state)
            cache.clear_last_k_entries(w)  # discard provisional KV
            guesses[:, :w] = result.logits.argmax(-1)
            state = result.latent_states  # raw recurrent states on this checkpoint
            if w < width:
                state = torch.nn.functional.pad(state, (0, 0, 0, 1))

        # Recompute with the original aligned attention and no carried state.
        cache.drafting = False
        block = torch.cat([anchor, guesses[:, :-1]], dim=1)
        target = forward(block, depth).logits.argmax(-1)[0].tolist()
        for i, (proposal, correct) in enumerate(zip(guesses[0].tolist(), target)):
            generated.append(correct)
            if proposal != correct or correct == eos or len(generated) == limit:
                cache.clear_last_k_entries(width - i - 1)
                break
    return generated


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--prompt", default="What is 12 plus 7?")
    p.add_argument("--mode", choices=["vanilla", "wave", "both"], default="both")
    p.add_argument("--max-new-tokens", type=int, default=12)
    args = p.parse_args()
    if args.max_new_tokens < 1 or not args.checkpoint.is_dir() or not args.prompt.strip():
        p.error("Expected a local checkpoint, a prompt and a positive token budget")
    tok = AutoTokenizer.from_pretrained(str(args.checkpoint))
    model = AutoModelForCausalLM.from_pretrained(
        str(args.checkpoint), trust_remote_code=True, dtype=torch.bfloat16
    ).to("cuda").eval()
    if model.config.mean_recurrence != 32:
        p.error("Use Recurrent-TinyLlama-3T-r32")
    ids = tok(f"Question: {args.prompt.strip()}\nAnswer:", return_tensors="pt").input_ids.cuda()
    outputs = {}
    for name in ("vanilla", "wave"):
        if args.mode in (name, "both"):
            result = decode(model, ids, tok.eos_token_id, args.max_new_tokens, name == "wave")
            print(name, result, tok.decode(result))
            outputs[name] = result
    if args.mode == "both":
        if outputs["vanilla"] != outputs["wave"]:
            raise SystemExit("Mismatch: inspect token IDs above")
        print("Token IDs match.")


if __name__ == "__main__":
    main()
