import torch
import torch.nn.functional as F
from tqdm import trange
from transformers import AutoModelForMaskedLM, AutoTokenizer
from inference import decode
from generate import freche_decoding


model_id = "LiquidAI/LFM2.5-Encoder-350M-Diffusion"

tokenizer = AutoTokenizer.from_pretrained(
    model_id, trust_remote_code=True
)
model = AutoModelForMaskedLM.from_pretrained(
    model_id, trust_remote_code=True
).to("cuda").eval()

torch.set_default_device("cuda")

messages = [{"role": "user", "content": "write a story about Moscow"}]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

max_new_tokens = 128
prompt_len = inputs.input_ids.shape[-1]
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
        decoding_method=freche_decoding,
        temperature=0,
        decoding_arg=0.25,
        _mask_index=mask_index,
        banned_tokens=banned_tokens
    )

generated = input_ids[0, inputs.input_ids.shape[1]:]
text= tokenizer.decode(generated, skip_special_tokens=False)
print(text.split("[/Answer]")[0].strip())
print(f"NFE: {nfe}")
print(f"Tokens per forward: {max_new_tokens / nfe:.2f}")
