import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import time
from inference import decode, make_bidir_mask
from cache import PrefixCache, DualCache
from generate import freche_decoding, threshold_decoding, factor_decoding

def run_standard(model, tokenizer, prompt, temperature, max_new_tokens, decoding_func, decoding_arg):
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    mask_id = tokenizer.mask_token_id
    input_ids = F.pad(
        inputs.input_ids,
        (0, max_new_tokens),
        value=mask_id
    )
    mask_index = input_ids == mask_id
    banned_tokens = torch.tensor(
        [
            tid for tid in tokenizer.all_special_ids
            if tid != tokenizer.eos_token_id
        ],
        dtype=torch.long,
        device=input_ids.device
    )
    with torch.inference_mode():
        mask_index = input_ids == mask_id
        x, nfe = decode(
            inplace=True,
            _x=input_ids,
            model=model,
            mode="low_confidences",
            decoding_method=decoding_func,
            temperature=temperature,
            decoding_arg=decoding_arg,
            _mask_index=mask_index,
            banned_tokens=banned_tokens
        )
    generated = input_ids[0, inputs.input_ids.shape[1]:]
    text = tokenizer.decode(generated, skip_special_tokens=False)
    return text, nfe, x

def run_blocks(model, tokenizer, prompt, temperature, block_size, block_number, decoding_func, decoding_arg, shift_logits=True, mask_id=None):
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    prompt_len = inputs.input_ids.shape[1]
    mask_id = mask_id if mask_id is not None else tokenizer.mask_token_id
    input_ids = F.pad(
        inputs.input_ids,
        (0, block_size * block_number),
        value=mask_id
    )
    banned_tokens = torch.tensor(
        [
            tid for tid in tokenizer.all_special_ids
            if tid != tokenizer.eos_token_id
        ],
        dtype=torch.long,
        device=input_ids.device
    )
    total_nfe = 0
    with torch.inference_mode():
        for b in range(block_number):
            start = prompt_len + b * block_size
            end = prompt_len + (b + 1) * block_size
            cur_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            cur_mask[:, start:end] = (input_ids[:, start:end] == mask_id)
            _, nfe = decode(
                inplace=True,
                _x=input_ids,
                model=model,
                mode="low_confidences",
                decoding_method=decoding_func,
                temperature=temperature,
                decoding_arg=decoding_arg,
                _mask_index=cur_mask,
                banned_tokens=banned_tokens,
                shift_logits=shift_logits
            )
            total_nfe += nfe
            block_text = tokenizer.decode(input_ids[0, start:end], skip_special_tokens=False)
            if "[/Answer]" in block_text or (input_ids[:, start:end] == tokenizer.eos_token_id).any():
                break
    generated = input_ids[0, prompt_len:end]
    text = tokenizer.decode(generated, skip_special_tokens=False)
    return text, total_nfe, input_ids

def run_blocks_prefix(model, tokenizer, prompt, temperature, block_size, block_number, decoding_func, decoding_arg, shift_logits=True, mask_id=None):
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    prompt_len = inputs.input_ids.shape[1]
    mask_id = mask_id if mask_id is not None else tokenizer.mask_token_id
    input_ids = F.pad(
        inputs.input_ids,
        (0, block_size * block_number),
        value=mask_id
    )
    total_len = input_ids.shape[1]
    banned_tokens = torch.tensor(
        [
            tid for tid in tokenizer.all_special_ids
            if tid != tokenizer.eos_token_id
        ],
        dtype=torch.long,
        device=input_ids.device
    )
    total_nfe = 0
    cache = PrefixCache(False)
    with torch.inference_mode():
        full_pos = torch.arange(total_len, device=input_ids.device).unsqueeze(0)
        full_mask = make_bidir_mask(model, 1, total_len, total_len, input_ids.device)
        for b in range(block_number):
            start = prompt_len + b * block_size
            end = prompt_len + (b + 1) * block_size
            cache.set_read_mode(False)
            cache.set_prefix_len(start)
            raw_logits = model(
                input_ids,
                attention_mask=full_mask,
                position_ids=full_pos,
                cache=cache,
                use_cache=True,
            ).logits
            total_nfe += 1
            prev_logit = raw_logits[:, start - 1 : start, :] if shift_logits else None
            x_suffix = input_ids[:, start:].clone()
            cur_mask = torch.zeros_like(x_suffix, dtype=torch.bool)
            cur_mask[:, :block_size] = (x_suffix[:, :block_size] == mask_id)
            s_off = 1 if shift_logits else 0
            step1_logits = raw_logits[:, start - s_off : total_len - s_off, :].clone()
            step1_logits[..., banned_tokens] = -torch.inf
            index, pos = decoding_func(step1_logits, "low_confidences", temperature, decoding_arg, cur_mask)
            x_suffix[index] = pos[index]
            cur_mask &= ~index
            if cur_mask.any():
                cache.set_read_mode(True)
                suffix_pos = torch.arange(start, total_len, device=input_ids.device).unsqueeze(0)
                x_suffix, nfe = decode(
                    inplace=True,
                    _x=x_suffix,
                    model=model,
                    mode="low_confidences",
                    decoding_method=decoding_func,
                    temperature=temperature,
                    decoding_arg=decoding_arg,
                    _mask_index=cur_mask,
                    banned_tokens=banned_tokens,
                    position_ids=suffix_pos,
                    cache=cache,
                    use_cache=True,
                    prev_logit=prev_logit,
                    shift_logits=shift_logits,
                )
                total_nfe += nfe
            input_ids[:, start:end] = x_suffix[:, :block_size]
            block_text = tokenizer.decode(input_ids[0, start:end], skip_special_tokens=False)
            if "[/Answer]" in block_text or (input_ids[:, start:end] == tokenizer.eos_token_id).any():
                break
    generated = input_ids[0, prompt_len:end]
    text = tokenizer.decode(generated, skip_special_tokens=False)
    return text, total_nfe, input_ids

def run_blocks_dual(model, tokenizer, prompt, temperature, block_size, block_number, decoding_func, decoding_arg, shift_logits=True, mask_id=None):
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    prompt_len = inputs.input_ids.shape[1]
    mask_id = mask_id if mask_id is not None else tokenizer.mask_token_id
    input_ids = F.pad(
        inputs.input_ids,
        (0, block_size * block_number),
        value=mask_id
    )
    total_len = input_ids.shape[1]
    banned_tokens = torch.tensor(
        [
            tid for tid in tokenizer.all_special_ids
            if tid != tokenizer.eos_token_id
        ],
        dtype=torch.long,
        device=input_ids.device
    )
    total_nfe = 0
    cache = DualCache(False)
    with torch.inference_mode():
        full_pos = torch.arange(total_len, device=input_ids.device).unsqueeze(0)
        full_mask = make_bidir_mask(model, 1, total_len, total_len, input_ids.device)
        for b in range(block_number):
            start = prompt_len + b * block_size
            end = prompt_len + (b + 1) * block_size
            cache.set_read_mode(False)
            cache.set_bounds(start, end)
            raw_logits = model(
                input_ids,
                attention_mask=full_mask,
                position_ids=full_pos,
                cache=cache,
                use_cache=True,
            ).logits
            total_nfe += 1
            prev_logit = raw_logits[:, start - 1 : start, :] if shift_logits else None
            x_block = input_ids[:, start:end].clone()
            cur_mask = (x_block == mask_id)
            s_off = 1 if shift_logits else 0
            step1_logits = raw_logits[:, start - s_off : end - s_off, :].clone()
            step1_logits[..., banned_tokens] = -torch.inf
            index, pos = decoding_func(step1_logits, "low_confidences", temperature, decoding_arg, cur_mask)
            x_block[index] = pos[index]
            cur_mask &= ~index
            if cur_mask.any():
                cache.set_read_mode(True)
                block_pos = torch.arange(start, end, device=input_ids.device).unsqueeze(0)
                x_block, nfe = decode(
                    inplace=True,
                    _x=x_block,
                    model=model,
                    mode="low_confidences",
                    decoding_method=decoding_func,
                    temperature=temperature,
                    decoding_arg=decoding_arg,
                    _mask_index=cur_mask,
                    banned_tokens=banned_tokens,
                    position_ids=block_pos,
                    cache=cache,
                    use_cache=True,
                    prev_logit=prev_logit,
                    shift_logits=shift_logits,
                )
                total_nfe += nfe
            input_ids[:, start:end] = x_block
            block_text = tokenizer.decode(input_ids[0, start:end], skip_special_tokens=False)
            if "[/Answer]" in block_text or (input_ids[:, start:end] == tokenizer.eos_token_id).any():
                break
    generated = input_ids[0, prompt_len:end]
    text = tokenizer.decode(generated, skip_special_tokens=False)
    return text, total_nfe, input_ids

MODELS = {
    "open-dcoder": {"model_id": "fredzzp/open-dcoder-0.5B", "mask_id": None, "shift_logits": True},
    "llada":       {"model_id": "GSAI-ML/LLaDA-8B-Instruct", "mask_id": 126336, "shift_logits": False},
}

cfg = MODELS["open-dcoder"]
tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()

prompt = "Write a quick sort algorithm in Python.\n"
block_size, block_number = 32, 32

methods = [
    ("Threshold (0.9)", threshold_decoding, 0.9),
    ("Factor (1.0)",    factor_decoding,    1.0),
    ("Freche (0.25)",    freche_decoding,    0.25),
]
runners = [
    ("Uncached",    run_blocks),
    ("PrefixCache", run_blocks_prefix),
    ("DualCache",   run_blocks_dual),
]

for _, runner in runners:
    runner(model, tokenizer, prompt, 0, block_size, 2, threshold_decoding, 0.9, shift_logits=cfg["shift_logits"], mask_id=cfg["mask_id"])

print(f"| Method | Cache | NFE | Time (s) | ms/NFE | Speedup |")
print(f"| :--- | :--- | ---: | ---: | ---: | ---: |")
for m_name, fn, arg in methods:
    base_t = None
    for r_name, runner in runners:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        text, nfe, _ = runner(
            model=model, tokenizer=tokenizer, prompt=prompt,
            temperature=0, block_size=block_size, block_number=block_number,
            decoding_func=fn, decoding_arg=arg,
            shift_logits=cfg["shift_logits"], mask_id=cfg["mask_id"],
        )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if base_t is None:
            base_t = dt
        print(f"| {m_name} | {r_name} | {nfe} | {dt:.3f} | {1000 * dt / nfe:.1f} | {base_t / dt:.2f}x |")
