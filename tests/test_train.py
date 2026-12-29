"""End-to-end training & checkpoint-resume tests on synthetic token streams."""
import numpy as np

from organos.config import ExperimentConfig, ModelConfig, TrainConfig
from organos.train import run_training


def _make_synthetic_data(tmp_path, vocab=64, n_train=4096, n_val=512):
    rng = np.random.default_rng(123)
    # Repeating simple pattern so loss drops measurably in a few steps
    pattern = np.arange(vocab, dtype=np.uint16)
    train = np.tile(pattern, n_train // vocab + 1)[:n_train]
    val = np.tile(pattern, n_val // vocab + 1)[:n_val]
    # Add light noise
    noise_idx = rng.integers(0, n_train, size=n_train // 10)
    train[noise_idx] = rng.integers(0, vocab, size=len(noise_idx), dtype=np.uint16)
    train.tofile(tmp_path / "train.bin")
    val.tofile(tmp_path / "val.bin")


def test_train_and_exact_checkpoint_resume(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _make_synthetic_data(data_dir)

    cfg = ExperimentConfig(
        name="tiny_test",
        model=ModelConfig(vocab=64, ctx=16, d_model=32, n_layer=2, n_head=4, mlp_mult=2),
        train=TrainConfig(
            data_dir=str(data_dir),
            tokens=6 * 4 * 16,  # 6 steps
            batch=4,
            micro=2,
            optimizer="adamw",
            lr=3e-3,
            warmup_steps=2,
            eval_every=3,
            eval_tokens=128,
            ckpt_every=3,
            log_every=1,
            precision="fp32",
        ),
    )

    # Full 6-step run
    res_full = run_training(cfg, out_dir=tmp_path / "full", seed=0, device_str="cpu")
    assert res_full["steps_completed"] == 6
    assert res_full["final_val_loss"] is not None
    assert (tmp_path / "full" / "results.json").exists()

    # Split 3 + 3 resumed run must reproduce exact same final validation loss
    res_part = run_training(cfg, out_dir=tmp_path / "split", seed=0, device_str="cpu", max_steps=3)
    assert res_part["steps_completed"] == 3
    assert (tmp_path / "split" / "speed.json").exists()
    res_resumed = run_training(cfg, out_dir=tmp_path / "split", seed=0, device_str="cpu")
    assert res_resumed["steps_completed"] == 6
    assert abs(res_resumed["final_val_loss"] - res_full["final_val_loss"]) < 1e-5
