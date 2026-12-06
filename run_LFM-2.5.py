import torch
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoTokenizer
from inference import decode
from generate import freche_decoding, threshold_decoding, factor_decoding

def run_standart(model, tokenizer, messages, temperature, max_new_tokens, decoding_func, decoding_arg):
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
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

def run_blocks(model, tokenizer, messages, temperature, block_size, block_number, decoding_func, decoding_arg):
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    prompt_len = inputs.input_ids.shape[1]
    mask_id = tokenizer.mask_token_id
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
                banned_tokens=banned_tokens
            )
            total_nfe += nfe
            block_text = tokenizer.decode(input_ids[0, start:end], skip_special_tokens=False)
            if "[/Answer]" in block_text or (input_ids[:, start:end] == tokenizer.eos_token_id).any():
                break
    generated = input_ids[0, prompt_len:end]
    text = tokenizer.decode(generated, skip_special_tokens=False)
    return text, total_nfe, input_ids

model_id = "LiquidAI/LFM2.5-Encoder-350M-Diffusion"
tokenizer = AutoTokenizer.from_pretrained(
    model_id, trust_remote_code=True
)
model = AutoModelForMaskedLM.from_pretrained(
    model_id, trust_remote_code=True
).to("cuda").eval()
messages = [{"role": "user", "content": "find the limit of x / sin x if x tends to 0"}]
torch.set_default_device("cuda")

# Threshold:
thr_text_std, thr_nfe_std, thr_x_std = run_standart(
    model = model,
    tokenizer = tokenizer,
    messages = messages,
    decoding_func = threshold_decoding,
    decoding_arg = 0.7,
    max_new_tokens = 256,
    temperature=0,
)

thr_text_block, thr_nfe_block, thr_x_block = run_blocks(
    model = model,
    tokenizer = tokenizer,
    messages = messages,
    decoding_func = threshold_decoding,
    decoding_arg = 0.7,
    block_number=4,
    block_size=64,
    temperature=0,
)

print("=====Comparison [Threshold]=====")
print(f"NFE: std={thr_nfe_std:.2f} block={thr_nfe_block:.2f}")
print(f"Text std: " + thr_text_std)
print(f"Text block: " + thr_text_block)

# Factor:
fct_text_std, fct_nfe_std, fct_x_std = run_standart(
    model = model,
    tokenizer = tokenizer,
    messages = messages,
    decoding_func = factor_decoding,
    decoding_arg = 0.75,
    max_new_tokens = 256,
    temperature=0,
)

fct_text_block, fct_nfe_block, fct_x_block  = run_blocks(
    model = model,
    tokenizer = tokenizer,
    messages = messages,
    decoding_func = factor_decoding,
    decoding_arg = 0.75,
    block_number=4,
    block_size=64,
    temperature=0,
)

print("=====Comparison [Factor]=====")
print(f"NFE: std={fct_nfe_std:.2f} block={fct_nfe_block:.2f}")
print(f"Text std: " + fct_text_std)
print(f"Text block: " + fct_text_block)

# Frechet
frc_text_std, frc_nfe_std, frc_x_std = run_standart(
    model = model,
    tokenizer = tokenizer,
    messages = messages,
    decoding_func = freche_decoding,
    decoding_arg = 0.25,
    max_new_tokens = 256,
    temperature=0,
)
frc_text_block, frc_nfe_block, frc_x_block = run_blocks(
    model = model,
    tokenizer = tokenizer,
    messages = messages,
    decoding_func = freche_decoding,
    decoding_arg = 0.25,
    block_number=4,
    block_size=64,
    temperature=0,
)

print("=====Comparison [Frechet]=====")
print(f"NFE: std={frc_nfe_std:.2f} block={frc_nfe_block:.2f}")
print(f"Text std: " + frc_text_std)
print(f"Text block: " + frc_text_block)
