""" Warianty środowiska Silver Badgera zbudowane na wspólnej bazie z env_cfg """

from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import SceneEntityCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.sensor import CameraSensorCfg
from mjlab.utils.spec_config import CameraCfg

from robodog.assets.robots.silver_badger.constants import TERRAIN_SCAN_SITE_HEIGHT
from robodog.environment import mdp as robodog_mdp

from .configuration.curriculum import set_dr_window
from .constants import (
    DEPTH_CAMERA_FOVY,
    DEPTH_CAMERA_HW,
    DEPTH_CAMERA_NAME,
    DEPTH_CAMERA_POS,
    DEPTH_CAMERA_QUAT,
    DEPTH_CUTOFF,
    PLAY_ROBOTS_PER_TERRAIN_CELL,
    TERRAIN_SCAN_GRID_HW,
    TERRAIN_SCAN_SENSOR_NAME,
)
from .env_cfg import env_cfg
from .mdp import depth_image, height_scan_image

# Render głębi + kolizje korpusu + height_scan = ciężkie; startowo mało środowisk
# (do dostrojenia pod VRAM). Distylacja i tak potrzebuje mniej danych niż RL.
_DISTILL_NUM_ENVS = 256

# Na płaszczyźnie kontakty są proste; 500 iteracji CCD było strojone pod małe
# stopy na heightfieldzie i tu tylko spowalnia symulację (Go1 flat ma 50).
_FLAT_CCD_ITERATIONS = 50

_FLAT_DR_START_ITERATION = 200
_FLAT_DR_END_ITERATION = 1500
_FLAT_FOOT_FRICTION = (0.4, 1.2)
_FLAT_PLAY_NUM_ENVS = 50


def baseline_cfg(*, lock_spine: bool = True) -> ManagerBasedRlEnvCfg:
    """Baseline MLP: teren jako płaski wektor w obserwacji actora i critica."""
    return env_cfg(lock_spine=lock_spine)


def flat_cfg(*, lock_spine: bool = True) -> ManagerBasedRlEnvCfg:
    """Płaski teren pod pierwszą politykę wdrażaną na prawdziwego robota.

    Aktor dostaje tylko to, co robot zmierzy sam: IMU (prędkość kątowa, grawitacja
    w układzie tułowia), enkodery stawów, poprzednią akcję i komendę. Prędkość
    liniowa tułowia zostaje wyłącznie u krytyka — działa on tylko w symulacji,
    a bez estymatora stanu na robocie aktor nie może na niej polegać.
    """
    cfg = baseline_cfg(lock_spine=lock_spine)
    _use_flat_terrain(cfg)
    # `critic` ma własny słownik członów (kopię), więc zdjęcie z aktora go nie rusza.
    cfg.observations["actor"].terms.pop("base_lin_vel")

    cfg.events["foot_friction"].params["ranges"] = _FLAT_FOOT_FRICTION
    set_dr_window(
        cfg.curriculum,
        start_iteration=_FLAT_DR_START_ITERATION,
        end_iteration=_FLAT_DR_END_ITERATION,
    )
    return cfg


def cnn_cfg(*, lock_spine: bool = True) -> ManagerBasedRlEnvCfg:
    """Wariant CNN: ten sam robot i teren, skan wystawiony jako obraz 2D."""
    cfg = baseline_cfg(lock_spine=lock_spine)
    _use_terrain_image(cfg)
    return cfg


def distill_cfg(*, lock_spine: bool = True) -> ManagerBasedRlEnvCfg:
    """Distylacja: środowisko wystawia JEDNOCZEŚNIE skan (teacher) i głębię (student)."""
    # KOLEJNOŚĆ JEST ISTOTNA: `_use_terrain_image` musi pójść pierwsze, bo zdejmuje
    # `height_scan` z grupy actora, a `_add_depth_camera` kopiuje tę grupę na
    # `student_proprio`. Odwrotna kolejność po cichu dałaby studentowi skan terenu,
    # czyli dokładnie tę informację, której ma się nauczyć odtwarzać z głębi.
    cfg = cnn_cfg(lock_spine=lock_spine)
    _add_depth_camera(cfg)
    cfg.scene.num_envs = _DISTILL_NUM_ENVS
    return cfg


def as_play(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """Przełącza wariant w tryb podglądu: długi epizod, bez zakłóceń, siatka terenu.

    Stosuj JAKO OSTATNIE — funkcja usuwa zdarzenia i curriculum, więc puszczona
    przed budową wariantu nie miałaby czego usuwać. Modyfikuje `cfg` w miejscu
    i zwraca je dla wygody zapisu `as_play(cnn_cfg())`.
    """
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum = {}

    terrain = cfg.scene.terrain
    if terrain is None or terrain.terrain_generator is None:
        # Płaszczyzna: nie ma siatki komórek do obsadzenia, wystarczy garść robotów.
        cfg.scene.num_envs = _FLAT_PLAY_NUM_ENVS
        return cfg

    generator = terrain.terrain_generator
    generator.curriculum = True
    generator.num_rows = 10
    generator.border_width = 20.0
    # `num_cols` celowo nie ustawiamy: przy `curriculum=True` generator i tak
    # je ignoruje i robi jedną kolumnę na typ terenu. Wiersz = poziom trudności,
    # kolumna = rodzaj przeszkody.
    num_cols = len(generator.sub_terrains)

    # Równa obsada każdego pola siatki zamiast losowego rozrzutu: cały
    # curriculum widać naraz. Liczba środowisk MUSI wyjść z siatki, inaczej
    # `assign_terrain_grid` zgłosi błąd.
    cfg.scene.num_envs = robodog_mdp.required_num_envs(
        generator.num_rows, num_cols, PLAY_ROBOTS_PER_TERRAIN_CELL
    )
    # Tryb `startup`, nie `reset`: odpala się raz, PRZED pierwszym resetem, więc
    # `reset_base` od razu widzi właściwe `env_origins`. Zdarzenie `reset`
    # dopisane na końcu słownika zadziałałoby dopiero na następny epizod.
    cfg.events["assign_terrain_grid"] = EventTermCfg(
        mode="startup",
        func=robodog_mdp.assign_terrain_grid,
        params={"robots_per_cell": PLAY_ROBOTS_PER_TERRAIN_CELL},
    )
    return cfg


def _use_flat_terrain(cfg: ManagerBasedRlEnvCfg) -> None:
    """Zamienia teren proceduralny na płaszczyznę i zdejmuje wszystko, co od niego zależy."""
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.sim.mujoco.ccd_iterations = _FLAT_CCD_ITERATIONS

    # Skan terenu: robot nie ma takiego czujnika, a na płaskim i tak nic nie mówi.
    # `trunk_ground_touch` zostaje (terminacja leżenia na brzuchu), a skan pod
    # stopami i kontakt stóp też — korzystają z nich nagrody i krytyk.
    cfg.scene.sensors = tuple(
        sensor
        for sensor in (cfg.scene.sensors or ())
        if sensor.name != TERRAIN_SCAN_SENSOR_NAME
    )
    for group_name in ("actor", "critic"):
        cfg.observations[group_name].terms.pop("height_scan")
    # Bez skanu „pion" liczy się względem świata — na płaszczyźnie to to samo.
    cfg.rewards["upright"].params.pop("terrain_sensor_names", None)

    # Curriculum terenu i granice siatki nie mają sensu bez siatki.
    cfg.curriculum.pop("terrain_levels")
    cfg.terminations.pop("out_of_terrain_bounds")


def _use_terrain_image(cfg: ManagerBasedRlEnvCfg) -> None:
    """Przenosi skan terenu z płaskiego wektora do osobnej grupy o kształcie obrazu."""
    # Zdejmij płaski height_scan z actora i critica (zostaje sama propriocepcja),
    # zachowując oryginalną skalę (1/max_distance sensora).
    scan_scale = cfg.observations["actor"].terms["height_scan"].scale
    for group_name in ("actor", "critic"):
        cfg.observations[group_name].terms.pop("height_scan", None)

    # Dodaj skan jako osobną grupę o kształcie obrazu (B, 1, H, W).
    cfg.observations["height_scan"] = ObservationGroupCfg(
        terms={
            "scan": ObservationTermCfg(
                func=height_scan_image,
                params={
                    "sensor_name": TERRAIN_SCAN_SENSOR_NAME,
                    "grid_hw": TERRAIN_SCAN_GRID_HW,
                    "offset": TERRAIN_SCAN_SITE_HEIGHT,
                },
                scale=scan_scale,
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
        nan_policy="sanitize",
    )


def _add_depth_camera(cfg: ManagerBasedRlEnvCfg) -> None:
    """Dokłada kamerę głębi: sensor, grupy obserwacji studenta i DR ustawienia kamery."""
    robot_cfg = cfg.scene.entities["robot"]
    robot_cfg.cameras = robot_cfg.cameras + (
        CameraCfg(
            name=DEPTH_CAMERA_NAME,
            body="trunk",
            pos=DEPTH_CAMERA_POS,
            quat=DEPTH_CAMERA_QUAT,
            fovy=DEPTH_CAMERA_FOVY,
        ),
    )
    depth_cam = CameraSensorCfg(
        name=DEPTH_CAMERA_NAME,
        camera_name=f"robot/{DEPTH_CAMERA_NAME}",
        width=DEPTH_CAMERA_HW[1],
        height=DEPTH_CAMERA_HW[0],
        data_types=("depth",),
    )
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (depth_cam,)
    cfg.observations["depth"] = ObservationGroupCfg(
        terms={
            "depth": ObservationTermCfg(
                func=depth_image,
                params={
                    "sensor_name": DEPTH_CAMERA_NAME,
                    "cutoff_distance": DEPTH_CUTOFF,
                },
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
        nan_policy="sanitize",
    )
    # Student to ta sama propriocepcja co actor, ale BEZ `base_lin_vel` — prędkości
    # liniowej korpusu nie da się zmierzyć na prawdziwym robocie.
    student_terms = {
        name: deepcopy(term)
        for name, term in cfg.observations["actor"].terms.items()
        if name != "base_lin_vel"
    }
    cfg.observations["student_proprio"] = ObservationGroupCfg(
        terms=student_terms,
        concatenate_terms=True,
        enable_corruption=cfg.observations["actor"].enable_corruption,
        nan_policy="sanitize",
    )

    # DR ustawienia kamery: na prawdziwym robocie nigdy nie siedzi idealnie tam,
    # gdzie w modelu. Bez tego student przeuczy się na jedno ustawienie.
    cfg.events["cam_pos"] = EventTermCfg(
        mode="startup",
        func=dr.cam_pos,
        params={
            "asset_cfg": SceneEntityCfg("robot", camera_names=(DEPTH_CAMERA_NAME,)),
            "operation": "add",  # przesunięcie w metrach: +-5 mm
            "ranges": (-0.005, 0.005),
        },
    )
    cfg.events["cam_quat"] = EventTermCfg(
        mode="startup",
        func=dr.cam_quat,
        params={
            "asset_cfg": SceneEntityCfg("robot", camera_names=(DEPTH_CAMERA_NAME,)),
            "roll_range": (-0.02, 0.02),
            "pitch_range": (-0.02, 0.02),
            "yaw_range": (-0.02, 0.02),
        },
    )
