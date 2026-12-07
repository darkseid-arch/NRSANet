"""Tensor checkpoints with optimizer and iteration-boundary random-state resumption."""
from pathlib import Path
import random

import numpy as np
import torch

from .model import ModelConfig, NRSANet


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng(generator):
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), *state[2:]],
            "torch": torch.get_rng_state(), "loader": generator.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state, generator):
    random.setstate(state["python"])
    data = state["numpy"]
    np.random.set_state((data[0], np.array(data[1], dtype=np.uint32), *data[2:]))
    torch.set_rng_state(state["torch"].cpu())
    generator.set_state(state["loader"].cpu())
    if torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    torch.save(value, temp)
    temp.replace(path)


def load_model(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**state["model_config"])
    model = NRSANet(cfg)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state
