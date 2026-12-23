import torch

from config.settings import MODEL
from models.tcn_model import TCNProbabilityModel


def load():
    checkpoint = torch.load(MODEL.WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model = TCNProbabilityModel()
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), checkpoint


def test_checkpoint_loads_and_predicts_probabilities():
    model, checkpoint = load()
    assert (checkpoint["n_features"], checkpoint["window_size"]) == (MODEL.FEATURES, MODEL.TIMESTEPS)
    assert round(checkpoint["best_val_brier"], 4) == 0.1132 and checkpoint["best_epoch"] == 5
    with torch.no_grad():
        p, logit, sigma = model(torch.randn(8, 12, 64).clamp(-5, 5))
    assert p.shape == logit.shape == sigma.shape == (8, 1)
    assert ((p >= 0) & (p <= 1)).all() and (sigma > 0).all()


def test_convolutions_are_causal():
    model, _ = load()
    x = torch.randn(1, 12, 64)
    changed = x.clone()
    changed[:, :, 40:] += 1.0
    with torch.no_grad():
        a, b = (model.block2(model.block1(v)) for v in (x, changed))
    torch.testing.assert_close(a[:, :, :40], b[:, :, :40])
    assert not torch.allclose(a[:, :, 40:], b[:, :, 40:])
