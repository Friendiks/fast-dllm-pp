import torch

def set_random(seed: int) -> None:
  torch.manual_seed(seed)

def add_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
  if temperature == 0:
    return logits
  logits = logits.to(torch.float64)
  rand_values = torch.rand_like(logits)
  noised_logits = logits - temperature * torch.log(-torch.log(rand_values))
  return noised_logits

def get_confidences(logits: torch.Tensor, mode: str, temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
  noised_logits = add_noise(logits=logits, temperature=temperature)
  B, L, V = noised_logits.shape
  positions = torch.argmax(input=noised_logits, dim=-1).unsqueeze(-1)
  if mode == "low_confidences":
    confidences = torch.gather(input=torch.softmax(logits, dim=-1, dtype=torch.float64), dim=-1, index=positions).squeeze(-1)
    return confidences, positions.squeeze(-1)
  if mode == "random":
    confidences = torch.rand([B, L], device=logits.device)
    return confidences, positions.squeeze(-1)
  raise NotImplementedError(mode)
