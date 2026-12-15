import torch

def make_bidir_mask(
      model,
      batch_size: int,
      q_len: int,
      k_len: int,
      device: torch.device
      ) -> dict:
    mask = torch.zeros((batch_size, 1, q_len, k_len), dtype=model.dtype, device=device)
    mask_dict = {"full_attention": mask}
    if getattr(model.model, "has_sliding_layers", False):
        mask_dict["sliding_attention"] = mask
    return mask_dict

@torch.inference_mode()
def decode(
    inplace: bool,
    _x: torch.Tensor,
    model,
    decoding_method,
    mode: str,
    temperature: float,
    decoding_arg: float,
    _mask_index: torch.Tensor,
    banned_tokens: torch.Tensor,
    cache = None,
    position_ids = None,
    use_cache = False,
    prev_logit: torch.Tensor | None = None,
    shift_logits: bool = True,
    ) -> tuple[torch.Tensor, int]:
  if inplace:
    x = _x
    mask_index = _mask_index
  else:
    x = _x.clone()
    mask_index = _mask_index.clone()
  B, q_len = x.shape
  past_len = cache.get_seq_length() if cache is not None else 0
  attn_mask = make_bidir_mask(model, B, q_len, past_len + q_len, x.device)
  nfe = 0
  while mask_index.max() == 1:
    nfe += 1
    raw_logits = model(
        x,
        attention_mask=attn_mask,
        position_ids=position_ids,
        cache=cache,
        use_cache=use_cache,
    ).logits
    if shift_logits:
      first_logit = prev_logit if prev_logit is not None else raw_logits[:, :1, :]
      logits = torch.cat([first_logit, raw_logits[:, :-1, :]], dim=1)
    else:
      logits = raw_logits
    logits[..., banned_tokens] = -torch.inf
    index, pos = decoding_method(logits, mode, temperature, decoding_arg, mask_index)
    x[index] = pos[index]
    mask_index &= ~index
  return x, nfe
