import torch
import generate
import pytest

def test_add_noise_zero_temp() -> None:
  B, L, V = 5, 10, 50
  logits = torch.rand(B, L, V)
  noised_logits = generate.add_noise(logits=logits, temperature=0)
  assert (logits == noised_logits).min() == 1

def test_add_noise_non_zero_temp() -> None:
  B, L, V = 5, 10, 50
  logits = torch.rand(B, L, V)
  noised_logits_0_5 = generate.add_noise(logits=logits, temperature=0.5)
  noised_logits_1 = generate.add_noise(logits=logits, temperature=1)
  assert (logits == noised_logits_0_5).min() != 1
  assert(logits == noised_logits_1).min() != 1

def test_add_noise_shape() -> None:
  B, L, V = 5, 10, 50
  logits = torch.rand(B, L, V)
  noised_logits = generate.add_noise(logits=logits, temperature=1)
  assert noised_logits.shape == (B, L, V)

def test_get_confidences_shape() -> None:
  B, L, V, = 5, 10, 50
  logits = torch.rand(B, L, V)
  confs_lowconf, poss_lowconf = generate.get_confidences(logits=logits, mode="low_confidences", temperature=1)
  assert confs_lowconf.shape == (B, L) and poss_lowconf.shape == (B, L)
  confs_rand, poss_rand = generate.get_confidences(logits=logits, mode="random", temperature=1)
  assert confs_rand.shape == (B, L) and poss_rand.shape == (B, L)
  with pytest.raises(NotImplementedError):
    generate.get_confidences(logits=logits, mode="fake", temperature=0.3)

def test_get_confidences() -> None:
  probs = torch.Tensor([[[0.3, 0.7], [0.8, 0.2]]])
  logits = torch.log(probs)
  conf, pos = generate.get_confidences(logits=logits, mode="low_confidences", temperature=0)
  assert torch.allclose(conf, torch.tensor([[0.7, 0.8]], dtype=torch.float64)) and torch.equal(pos, torch.Tensor([[1, 0]]))

def test_get_confidences_random() -> None:
  B, L, V = 5, 10, 50
  logits = torch.rand(B, L, V)
  confs, poss = generate.get_confidences(logits=logits, mode="random", temperature=1)
  assert 0 <= confs.min() and confs.max() <= 1

def test_add_noise_seed() -> None:
  seed = 42
  B, L, V, = 5, 10, 50
  logits = torch.rand(B, L, V)
  generate.set_random(seed)
  noised_a = generate.add_noise(logits=logits, temperature=1)
  generate.set_random(seed)
  noised_b = generate.add_noise(logits=logits, temperature=1)
  assert (noised_a == noised_b).min() == 1

def test_get_confidences_seed() -> None:
  seed = 42
  B, L, V, = 5, 10, 50
  logits = torch.rand(B, L, V)
  generate.set_random(seed)
  conf_a, pos_a = generate.get_confidences(logits=logits, temperature=1, mode="random")
  generate.set_random(seed)
  conf_b, pos_b = generate.get_confidences(logits=logits, temperature=1, mode="random")
  assert (conf_a == conf_b).min() == 1 and (pos_a == pos_b).min() == 1

def test_threshold_decoding_few() -> None:
  probs = torch.tensor([[
    [0.95, 0.05],
    [0.30, 0.70],
    [0.04, 0.96],
    [0.60, 0.40]
  ]], dtype=torch.float64)
  logits = torch.log(probs)
  index, position = generate.threshold_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    threshold=0.9,
    mask_index=torch.tensor([[1, 1, 1, 1]], dtype=torch.bool, device=logits.device)
  )
  assert torch.equal(index, torch.tensor([[1, 0, 1, 0]], dtype=torch.bool))

def test_threshold_decoding_none() -> None:
  probs = torch.tensor([[
    [0.95, 0.05],
    [0.30, 0.70],
    [0.04, 0.96],
    [0.60, 0.40]
  ]], dtype=torch.float64)
  logits = torch.log(probs)
  index, position = generate.threshold_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    threshold=0.99,
    mask_index=torch.tensor([[1, 1, 1, 1]], dtype=torch.bool, device=logits.device)
  )
  assert torch.equal(index, torch.tensor([[0, 0, 1, 0]], dtype=torch.bool))

def test_threshold_decoding_masking() -> None:
  probs = torch.tensor([[
    [0.95, 0.05],
    [0.30, 0.70],
    [0.04, 0.96],
    [0.60, 0.40]
  ]], dtype=torch.float64)
  logits = torch.log(probs)
  index, position = generate.threshold_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    threshold=0.9,
    mask_index=torch.tensor([[1, 1, 0, 1]], dtype=torch.bool, device=logits.device)
  )
  assert torch.equal(index, torch.tensor([[1, 0, 0, 0]], dtype=torch.bool))

def test_threshold_decoding_all_unmasked() -> None:
  B, L, V = 5, 10, 50
  logits = torch.rand(B, L, V)
  index, position = generate.threshold_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    threshold=0.4,
    mask_index=torch.zeros((B, L), dtype=torch.bool, device=logits.device)
  )
  assert index.max() != 1

def test_factor_decoding_few() -> None:
  probs = torch.tensor([[
    [0.99, 0.01],
    [0.95, 0.05],
    [0.80, 0.20],
    [0.70, 0.30]
  ]], dtype=torch.float64)
  logits = torch.log(probs)
  index, position = generate.factor_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    factor=1.0,
    mask_index=torch.tensor([[1, 1, 1, 1]], dtype=torch.bool, device=logits.device)
  )
  assert torch.equal(index, torch.tensor([[1, 1, 1, 0]], dtype=torch.bool))

def test_factor_decoding_sorting() -> None:
  probs = torch.tensor([[
    [0.30, 0.70],
    [0.99, 0.01],
    [0.20, 0.80],
    [0.95, 0.05]
  ]], dtype=torch.float64)
  logits = torch.log(probs)
  index, position = generate.factor_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    factor=1.0,
    mask_index=torch.tensor([[1, 1, 1, 1]], dtype=torch.bool, device=logits.device)
  )
  assert torch.equal(index, torch.tensor([[0, 1, 1, 1]], dtype=torch.bool))
  assert torch.equal(position, torch.tensor([[1, 0, 1, 0]]))

def test_factor_decoding_masking() -> None:
  probs = torch.tensor([[
    [0.99, 0.01],
    [0.72, 0.28],
    [0.75, 0.25],
    [0.65, 0.35]
  ]], dtype=torch.float64)
  logits = torch.log(probs)
  index, position = generate.factor_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    factor=1.0,
    mask_index=torch.tensor([[0, 1, 1, 1]], dtype=torch.bool, device=logits.device)
  )
  assert torch.equal(index, torch.tensor([[0, 1, 1, 0]], dtype=torch.bool))

def test_factor_decoding_none() -> None:
  probs = torch.tensor([[
    [0.95, 0.05],
    [0.80, 0.20],
    [0.70, 0.30],
    [0.60, 0.40]
  ]], dtype=torch.float64)
  logits = torch.log(probs)
  index, position = generate.factor_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    factor=0.2,
    mask_index=torch.tensor([[0, 1, 1, 1]], dtype=torch.bool, device=logits.device)
  )
  assert torch.equal(index, torch.tensor([[0, 1, 0, 0]], dtype=torch.bool))


def test_factor_decoding_equal_confidences() -> None:
  B, L, V = 1, 32, 2
  probs = torch.full((B, L, V), 0.5, dtype=torch.float64)
  logits = torch.log(probs)
  index, position = generate.factor_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    factor=1.5,
    mask_index=torch.ones((B, L), dtype=torch.bool, device=logits.device)
  )
  assert index.sum() == 1

def test_factor_decoding_batch() -> None:
  probs = torch.tensor([
    [
      [0.99, 0.01],
      [0.95, 0.05],
      [0.85, 0.15],
      [0.70, 0.30]
    ],
    [
      [0.55, 0.45],
      [0.58, 0.42],
      [0.52, 0.48],
      [0.56, 0.44]
    ]
  ], dtype=torch.float64)
  logits = torch.log(probs)
  index, position = generate.factor_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    factor=0.8,
    mask_index=torch.ones((2, 4), dtype=torch.bool, device=logits.device)
  )
  assert torch.equal(index, torch.tensor([
    [1, 1, 1, 0],
    [0, 1, 0, 0]
  ], dtype=torch.bool))

def test_factor_decoding_all_unmasked() -> None:
  B, L, V = 5, 10, 50
  logits = torch.rand(B, L, V)
  index, position = generate.factor_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    factor=1.0,
    mask_index=torch.zeros((B, L), dtype=torch.bool, device=logits.device)
  )
  assert index.max() != 1

def test_freche_decoding_few() -> None:
  probs = torch.tensor([[
    [0.98, 0.02],
    [0.90, 0.10],
    [0.80, 0.20],
    [0.70, 0.30]
  ]], dtype=torch.float64)
  logits = torch.log(probs)
  index, position = generate.freche_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    margin=0.25,
    mask_index=torch.tensor([[1, 1, 1, 1]], dtype=torch.bool, device=logits.device)
  )
  assert torch.equal(index, torch.tensor([[1, 1, 1, 0]], dtype=torch.bool))


def test_freche_decoding_sorting() -> None:
  probs = torch.tensor([[
    [0.30, 0.70],
    [0.98, 0.02],
    [0.20, 0.80],
    [0.90, 0.10]
  ]], dtype=torch.float64)
  logits = torch.log(probs)
  index, position = generate.freche_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    margin=0.25,
    mask_index=torch.tensor([[1, 1, 1, 1]], dtype=torch.bool, device=logits.device)
  )
  assert torch.equal(index, torch.tensor([[0, 1, 1, 1]], dtype=torch.bool))
  assert torch.equal(position, torch.tensor([[1, 0, 1, 0]]))


def test_freche_decoding_masking() -> None:
  probs = torch.tensor([[
    [0.99, 0.01],
    [0.72, 0.28],
    [0.75, 0.25],
    [0.65, 0.35]
  ]], dtype=torch.float64)
  logits = torch.log(probs)
  index, position = generate.freche_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    margin=0,
    mask_index=torch.tensor([[0, 1, 1, 1]], dtype=torch.bool, device=logits.device)
  )
  assert torch.equal(index, torch.tensor([[0, 1, 1, 0]], dtype=torch.bool))


def test_freche_decoding_none() -> None:
  probs = torch.tensor([[
    [0.95, 0.05],
    [0.80, 0.20],
    [0.70, 0.30],
    [0.60, 0.40]
  ]], dtype=torch.float64)
  logits = torch.log(probs)
  index, position = generate.freche_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    margin=0.7,
    mask_index=torch.tensor([[0, 1, 1, 1]], dtype=torch.bool, device=logits.device)
  )
  assert torch.equal(index, torch.tensor([[0, 1, 0, 0]], dtype=torch.bool))


def test_freche_decoding_batch() -> None:
  probs = torch.tensor([
    [
      [0.99, 0.01],
      [0.98, 0.02],
      [0.70, 0.30],
      [0.55, 0.45]
    ],
    [
      [0.55, 0.45],
      [0.58, 0.42],
      [0.52, 0.48],
      [0.56, 0.44]
    ]
  ], dtype=torch.float64)
  logits = torch.log(probs)
  index, position = generate.freche_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    margin=0.25,
    mask_index=torch.ones((2, 4), dtype=torch.bool, device=logits.device)
  )
  assert torch.equal(index, torch.tensor([
    [1, 1, 1, 0],
    [0, 1, 0, 0]
  ], dtype=torch.bool))


def test_freche_decoding_all_unmasked() -> None:
  B, L, V = 5, 10, 50
  logits = torch.rand(B, L, V)
  index, position = generate.freche_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    margin=0.25,
    mask_index=torch.zeros((B, L), dtype=torch.bool, device=logits.device)
  )
  assert index.max() != 1

def test_freche_decoding_equal_confidences() -> None:
  B, L, V = 1, 32, 2
  probs = torch.tensor([0.9, 0.1], dtype=torch.float64).repeat(B, L, 1)
  logits = torch.log(probs)
  mask_index = torch.ones((B, L), dtype=torch.bool, device=logits.device)
  margin = 0.25

  factor_index, factor_pos = generate.factor_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    factor=1-margin, mask_index=mask_index
  )
  freche_index, freche_pos = generate.freche_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    margin=margin, mask_index=mask_index
  )

  assert factor_index.sum() == freche_index.sum()
  assert freche_index.sum() == 6

def test_freche_decoding_advantage() -> None:
  probs = torch.tensor([[
    [0.99, 0.01],
    [0.98, 0.02],
    [0.70, 0.30],
    [0.55, 0.45]
  ]], dtype=torch.float64)
  logits = torch.log(probs)
  mask_index = torch.ones((1, 4), dtype=torch.bool, device=logits.device)
  margin = 0.25

  factor_index, factor_pos = generate.factor_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    factor=1-margin, mask_index=mask_index
  )
  freche_index, freche_pos = generate.freche_decoding(
    logits=logits, mode="low_confidences", temperature=0,
    margin=margin, mask_index=mask_index
  )

  assert factor_index.sum() == 2
  assert freche_index.sum() == 3
  assert freche_index.sum() > factor_index.sum()

def test_freche_decoding_margin() -> None:
  probs = torch.tensor([[
    [0.99, 0.01],
    [0.98, 0.02],
    [0.70, 0.30],
    [0.55, 0.45]
  ]], dtype=torch.float64)
  logits = torch.log(probs)
  mask_index = torch.ones((1, 4), dtype=torch.bool, device=logits.device)

  counts = []
  for margin in [0, 0.25, 0.5, 0.97]:
    index, position = generate.freche_decoding(
      logits=logits, mode="low_confidences", temperature=0,
      margin=margin, mask_index=mask_index
    )
    counts.append(index.sum().item())

  assert counts == [3, 3, 2, 1]
  assert all(counts[i] >= counts[i+1] for i in range(len(counts)-1))
