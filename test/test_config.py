import torch

import config


def test_device_prefers_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert config.select_device() == "cuda"
    assert config.Config().device == "cuda"


def test_device_falls_back_to_mps_then_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert config.select_device() == "mps"

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert config.select_device() == "cpu"


def test_invalid_training_settings_are_rejected():
    try:
        config.Config(seq_len=51, max_steps=50)
    except ValueError as exc:
        assert "seq_len" in str(exc)
    else:
        raise AssertionError("Invalid sequence settings were accepted.")
