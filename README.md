## Results on open-dcoder-0.5B

256 tokens:
| Method | Cache | NFE | Time (s) | ms/NFE | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Threshold (0.9) | Uncached | 88 | 1.876 | 21.3 | 1.00x |
| Threshold (0.9) | PrefixCache | 103 | 1.813 | 17.6 | 1.03 |
| Threshold (0.9) | DualCache | 124 | 1.836 | 14.8 | 1.02x |
| Factor (1.0) | Uncached | 67 | 1.338 | 20.0 | 1.00x |
| Factor (1.0) | PrefixCache | 72 | 1.205 | 16.7 | 1.11x |
| Factor (1.0) | DualCache | 89 | 1.199 | 13.5 | 1.12x |
| Freche (0.25) | Uncached | 41 | 0.743 | 18.1 | 1.00x |
| Freche (0.25) | PrefixCache | 75 | 1.164 | 15.5 | 0.64x |
| Freche (0.25) | DualCache | 77 | 1.010 | 13.1 | 0.74x |

512 tokens:
| Method | Cache | NFE | Time (s) | ms/NFE | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Threshold (0.9) | Uncached | 221 | 5.707 | 25.8 | 1.00x |
| Threshold (0.9) | PrefixCache | 235 | 4.215 | 17.9 | 1.35x |
| Threshold (0.9) | DualCache | 236 | 3.492 | 14.8 | 1.63x |
| Factor (1.0) | Uncached | 172 | 4.224 | 24.6 | 1.00x |
| Factor (1.0) | PrefixCache | 196 | 3.631 | 18.5 | 1.16x |
| Factor (1.0) | DualCache | 188 | 2.539 | 13.5 | 1.66x |
| Freche (0.25) | Uncached | 155 | 4.229 | 27.3 | 1.00x |
| Freche (0.25) | PrefixCache | 155 | 3.460 | 22.3 | 1.22x |
| Freche (0.25) | DualCache | 195 | 2.913 | 14.9 | 1.45x |

1024 tokens:

| Method | Cache | NFE | Time (s) | ms/NFE | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Threshold (0.9) | Uncached | 529 | 20.916 | 39.5 | 1.00x |
| Threshold (0.9) | PrefixCache | 576 | 14.679 | 25.5 | 1.42x |
| Threshold (0.9) | DualCache | 497 | 7.530 | 15.2 | 2.78x |
| Factor (1.0) | Uncached | 336 | 13.333 | 39.7 | 1.00x |
| Factor (1.0) | PrefixCache | 428 | 10.410 | 24.3 | 1.28x |
| Factor (1.0) | DualCache | 448 | 6.233 | 13.9 | 2.14x |
| Freche (0.25) | Uncached | 262 | 10.435 | 39.8 | 1.00x |
| Freche (0.25) | PrefixCache | 348 | 8.843 | 25.4 | 1.18x |
| Freche (0.25) | DualCache | 396 | 5.662 | 14.3 | 1.84x |
