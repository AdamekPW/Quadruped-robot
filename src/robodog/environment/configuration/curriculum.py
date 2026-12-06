""" Curriculum - stopniowe podkręcanie trudności w trakcie treningu """

from mjlab.managers.curriculum_manager import CurriculumTermCfg

from .. import mdp as robodog_mdp

# Zdarzenia objęte narastaniem siły.
_RANDOMIZED_EVENTS = (
    "encoder_bias",
    "foot_friction",
    "pd_gains",
    "joint_friction",
    "gravity",
    "push_robot",
    "pseudo_inertia",
    "joint_armature",
)


# Kroki liczone w krokach środowiska: iteracja PPO to 24 kroki (`num_steps_per_env`),
# więc randomizacja rusza po ~500 iteracjach i osiąga 100% po ~4000.
_STEPS_PER_ITERATION = 24
_START_ITERATION = 100_500
_END_ITERATION = 1004_000


def prepare_curriculum(curriculum: dict[str, CurriculumTermCfg]) -> None:
    """ Dokłada pomiar opanowania terenu i narastanie siły domain randomization """
    # Pomiar MUSI iść przed bazowym `terrain_levels`, bo tamten przy awansie
    # nadpisuje poziom, typ i origin resetowanych środowisk — po nim dystans i
    # przypisanie do komórki siatki byłyby liczone dla już zmienionego terenu.
    # Słownik przepisujemy w miejscu, bo `env_cfg` dostaje go przez referencję.
    existing = dict(curriculum)
    curriculum.clear()
    curriculum.update(existing)

    curriculum["domain_randomization"] = CurriculumTermCfg(
        func=robodog_mdp.dr_curriculum,
        params={
            "event_names": _RANDOMIZED_EVENTS,
            "action_name": "joint_pos",
        },
    )
    set_dr_window(
        curriculum, start_iteration=_START_ITERATION, end_iteration=_END_ITERATION
    )


def set_dr_window(
    curriculum: dict[str, CurriculumTermCfg],
    *,
    start_iteration: int,
    end_iteration: int,
) -> None:
    """Ustawia okno narastania DR: od `start_iteration` siła rośnie liniowo do 100%
    osiąganych w `end_iteration` (iteracje PPO, nie kroki środowiska).
    """
    params = curriculum["domain_randomization"].params
    params["start_step"] = start_iteration * _STEPS_PER_ITERATION
    params["end_step"] = end_iteration * _STEPS_PER_ITERATION
