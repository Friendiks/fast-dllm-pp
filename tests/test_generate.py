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
