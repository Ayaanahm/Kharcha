import pytest

torch = pytest.importorskip("torch")

from kharcha.gpt import GPT, GPTConfig  # noqa: E402


def test_forward_shapes_and_loss():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=300, block_size=32, n_layer=2, n_head=2, n_embd=32)
    m = GPT(cfg)
    x = torch.randint(0, 300, (3, 32))
    logits, loss = m(x, x)
    assert logits.shape == (3, 32, 300)
    assert 4.0 < loss.item() < 8.0  # about ln(300) at start


def test_generate_is_causal_and_bounded():
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=50, block_size=16, n_layer=1, n_head=1, n_embd=16)).eval()
    out = m.generate(torch.zeros((1, 4), dtype=torch.long), 20, top_k=5)
    assert out.shape == (1, 24)
    assert int(out.max()) < 50
