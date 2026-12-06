import torch
from torch import nn
from generate import threshold_decoding, factor_decoding, freche_decoding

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
    ) -> tuple[torch.Tensor, int]:
  if inplace:
    x = _x
    mask_index = _mask_index
  else:
    x = _x.clone()
    mask_index = _mask_index.clone()
  nfe = 0
  while mask_index.max() == 1:
    nfe += 1
    logits = model(x).logits
    logits[..., banned_tokens] = -torch.inf
    index, pos = decoding_method(logits, mode, temperature, decoding_arg, mask_index)
    x[index] = pos[index]
    mask_index &= ~index
  return x, nfe
