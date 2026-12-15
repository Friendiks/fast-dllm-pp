import torch
from typing import Dict
from transformers.cache_utils import DynamicCache

class PrefixCache(DynamicCache):
    def __init__(self, read_mode):
        super().__init__()
        self.keys: Dict[int, torch.Tensor] = {}
        self.values: Dict[int, torch.Tensor] = {}
        self.read_mode: bool = read_mode
        self.prefix_len: int = 0

    def set_read_mode(self, status):
        self.read_mode = status

    def set_prefix_len(self, prefix_len: int):
        self.prefix_len = prefix_len

    def update(self, K, V, layer_idx, kwargs = None):
        if not self.read_mode:
            self.keys[layer_idx] = K[:, :, :self.prefix_len, :].contiguous()
            self.values[layer_idx] = V[:, :, :self.prefix_len, :].contiguous()
            return K, V
        if layer_idx not in self.keys:
            return K, V
        return torch.cat([self.keys[layer_idx], K], dim = -2), torch.cat([self.values[layer_idx], V], dim=-2)

    def get_seq_length(self, layer_idx=0):
        if not self.read_mode and layer_idx not in self.keys:
            return 0
        return self.keys[layer_idx].shape[-2]

class DualCache(DynamicCache):
    def __init__(self, read_mode: bool = False):
        super().__init__()
        self.prefix_keys: Dict[int, torch.Tensor] = {}
        self.prefix_values: Dict[int, torch.Tensor] = {}
        self.suffix_keys: Dict[int, torch.Tensor] = {}
        self.suffix_values: Dict[int, torch.Tensor] = {}
        self.read_mode: bool = read_mode
        self.start: int = 0
        self.end: int = 0

    def set_read_mode(self, status: bool):
        self.read_mode = status

    def set_bounds(self, start: int, end: int):
        self.start = start
        self.end = end

    def update(self, K, V, layer_idx, cache_kwargs=None, **kwargs):
        if not self.read_mode:
            self.prefix_keys[layer_idx] = K[:, :, :self.start, :].contiguous()
            self.prefix_values[layer_idx] = V[:, :, :self.start, :].contiguous()
            self.suffix_keys[layer_idx] = K[:, :, self.end:, :].contiguous()
            self.suffix_values[layer_idx] = V[:, :, self.end:, :].contiguous()
            return K, V
        if layer_idx not in self.prefix_keys:
            return K, V
        return (
            torch.cat([self.prefix_keys[layer_idx], K, self.suffix_keys[layer_idx]], dim=-2),
            torch.cat([self.prefix_values[layer_idx], V, self.suffix_values[layer_idx]], dim=-2),
        )

    def get_seq_length(self, layer_idx=0):
        if not self.read_mode or layer_idx not in self.prefix_keys:
            return 0
        return self.prefix_keys[layer_idx].shape[-2] + self.suffix_keys[layer_idx].shape[-2]
