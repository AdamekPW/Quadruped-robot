""" Rejestracja zadań Silver Badgera w rejestrze mjlab """

from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from robodog.algorithms.runners.distillation_runner import MjlabDistillationRunner
from robodog.environment.variants import as_play, baseline_cfg, cnn_cfg, distill_cfg, flat_cfg
from robodog.training.distillation_cfg import distillation_runner_cfg
from robodog.training.rl_cfg import (
    cnn_ppo_runner_cfg,
    flat_ppo_runner_cfg,
    ppo_runner_cfg,
)


def _spine_experiment(cfg: RslRlOnPolicyRunnerCfg) -> RslRlOnPolicyRunnerCfg:
    """Osobny katalog logów dla ruchomego kręgosłupa, aby checkpointy wariantów się nie mieszały."""
    cfg.experiment_name = f"{cfg.experiment_name}_spine"
    return cfg

# Baseline MLP: teren wklejony w płaski wektor obserwacji.
register_mjlab_task(
    task_id="Mjlab-Silver-Badger",
    env_cfg=baseline_cfg(),
    play_env_cfg=as_play(baseline_cfg()),
    rl_cfg=ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

# Płaski teren, kręgosłup usztywniony: pierwsza polityka na prawdziwego robota.
register_mjlab_task(
    task_id="Mjlab-Silver-Badger-Flat",
    env_cfg=flat_cfg(lock_spine=True),
    play_env_cfg=as_play(flat_cfg(lock_spine=True)),
    rl_cfg=flat_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

# Kręgosłup usztywniony - wariant CNN: teren jako obraz 2D + własne sieci konwolucyjne.
register_mjlab_task(
    task_id="Mjlab-Silver-Badger-CNN",
    env_cfg=cnn_cfg(lock_spine=True),
    play_env_cfg=as_play(cnn_cfg(lock_spine=True)),
    rl_cfg=cnn_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

# Kręgosłup ruchomy - wariant CNN
register_mjlab_task(
    task_id="Mjlab-Silver-Badger-CNN-Spine",
    env_cfg=cnn_cfg(lock_spine=False),
    play_env_cfg=as_play(cnn_cfg(lock_spine=False)),
    rl_cfg=_spine_experiment(cnn_ppo_runner_cfg()),
    runner_cls=VelocityOnPolicyRunner,
)

# Distylacja teacher -> student. Teacher wczytuje się z checkpointu CNN przez
# `--agent.resume True --agent.load-run <run>`.
register_mjlab_task(
    task_id="Mjlab-Silver-Badger-Distill",
    env_cfg=distill_cfg(),
    play_env_cfg=as_play(distill_cfg()),
    rl_cfg=distillation_runner_cfg(),
    runner_cls=MjlabDistillationRunner,
)
