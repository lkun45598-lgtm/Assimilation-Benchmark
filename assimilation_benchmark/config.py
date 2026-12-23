"""Compose bundled options and read runs created before packaging."""

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CONF = Path(__file__).resolve().parent / "conf"


def compose_config(overrides):
    with initialize_config_dir(config_dir=str(CONF), version_base="1.3"):
        return compose(config_name="config", overrides=overrides)


def load_saved(path):
    """Upgrade only known built-in targets in memory. Keep external plugins intact."""
    cfg = OmegaConf.load(path)
    for plugin in (cfg.case, *cfg.get("method", {}).values()):
        if plugin.get("_target_") in {
            "cases.rbc.RBC",
            "methods.NoDA",
            "methods.DapperUpdate",
            "methods.DapperLETKF",
            "examples.learned.StationUpdate",
        }:
            plugin._target_ = "assimilation_benchmark." + plugin._target_
    return cfg
