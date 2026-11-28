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

def get_confidences(
    logits: torch.Tensor, mode: str, temperature: float
) -> tuple[torch.Tensor, torch.Tensor]:
    noised_logits = add_noise(logits=logits, temperature=temperature)
    positions = torch.argmax(input=noised_logits, dim=-1).unsqueeze(-1)
    if mode == "low_confidences":
        confidences = torch.gather(
            input=torch.softmax(logits, dim=-1, dtype=torch.float64),
            dim=-1,
            index=positions,
        ).squeeze(-1)
        return confidences, positions.squeeze(-1)
    if mode == "random":
        confidences = torch.rand(positions.shape, device=logits.device)
        return confidences.squeeze(-1), positions.squeeze(-1)
    raise NotImplementedError(mode)

def threshold_decoding(
    logits: torch.Tensor,
    mode: str,
    temperature: float,
    threshold: float,
    mask_index: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    confidences, positions = get_confidences(
        logits=logits, mode=mode, temperature=temperature
    )
    conf_index = confidences >= threshold
    masked_conf = confidences.masked_fill(~mask_index, -torch.inf)
    argmaxes = masked_conf.argmax(dim=-1, keepdim=True)
    argmax_index = torch.zeros_like(mask_index).scatter_(
        dim=1, index=argmaxes, value=True
    )
    index = mask_index & (conf_index | argmax_index)
    return index, positions

def factor_decoding(
    logits: torch.Tensor,
    mode: str,
    temperature: float,
    factor: float,
    mask_index: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    confidences, positions = get_confidences(
        logits=logits, mode=mode, temperature=temperature
    )
    B, L = confidences.shape
    masked_conf = confidences.masked_fill(~mask_index, -torch.inf)
    argmaxes = masked_conf.argmax(dim=-1, keepdim=True)
    argmax_index = torch.zeros_like(mask_index).scatter_(
        dim=1, index=argmaxes, value=True
    )
    sort_confs, indices = torch.sort(masked_conf, dim=-1, descending=True)
    order = torch.arange(2, L + 2, device=logits.device)
    anticonf = 1 - sort_confs
    conf_index_rearranged = (anticonf * order < factor).cumprod(dim=-1).bool()
    conf_index = torch.zeros_like(conf_index_rearranged)
    conf_index.scatter_(dim=1, index=indices, src=conf_index_rearranged)
    index = mask_index & conf_index
    index = torch.where(
        index.max(dim=-1, keepdim=True).values == 0, argmax_index, index
    )
    index = mask_index & index
    return index, positions

def freche_decoding(
        logits: torch.Tensor,
        mode: str,
        temperature: float,
        margin: float,
        mask_index: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    confidences, positions = get_confidences(
        logits=logits, mode=mode, temperature=temperature
    )
    B, L = confidences.shape
    masked_conf = confidences.masked_fill(~mask_index, -torch.inf)
    argmaxes = masked_conf.argmax(dim=-1, keepdim=True)
    argmax_index = torch.zeros_like(mask_index).scatter_(
        dim=1, index=argmaxes, value=True
    )
    sort_confs, indices = torch.sort(masked_conf, dim=-1, descending=True)
    freche_upper = 1 - sort_confs
    freche_lower = 1 - freche_upper.cumsum(dim=-1)
    freche_lower_negative_mask = (freche_lower < 0)
    freche_lower[freche_lower_negative_mask] = 0
    freche_score = freche_lower - freche_upper
    conf_index_rearranged = (freche_score > margin).cumprod(dim=-1).bool()
    conf_index = torch.zeros_like(conf_index_rearranged)
    conf_index.scatter_(dim=1, index=indices, src=conf_index_rearranged)
    index = mask_index & conf_index
    index = torch.where(
        index.max(dim=-1, keepdim=True).values == 0, argmax_index, index
    )
    index = mask_index & index
    return index, positions
