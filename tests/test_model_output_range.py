import pytest

torch = pytest.importorskip("torch")
from train.model import AudioAutoencoder


def test_decoder_output_is_not_capped_at_one():
    model = AudioAutoencoder()
    assert not any(isinstance(m, torch.nn.Sigmoid) for m in model.modules())