from __future__ import annotations

import argparse

import wandb_workspaces.reports.v2 as wr # type: ignore
import wandb_workspaces.workspaces as ws # type: ignore

ENTITY = "szulczynskiadam31-poznan-university-of-technology"
PROJECT = "robodog"
# Nazwa zapisanego widoku workspace'u (rozwijana lista u góry projektu).
WORKSPACE_NAME = "RoboDog — zbiorczo"

# Typy terenu w ROUGH_TERRAINS_CFG, w kolejności kolumn siatki. Muszą zgadzać się
# z kluczami, które `terrain_levels_vel` wypuszcza do loga — mjlab nazywa je
# wprost po nazwach sub-terenów z konfiguracji generatora.
TERRAIN_TYPES = (
    "flat",
    "pyramid_stairs",
    "pyramid_stairs_inv",
    "hf_pyramid_slope",
    "hf_pyramid_slope_inv",
    "random_rough",
    "wave_terrain",
)

# Liczba wierszy siatki terenu = liczba poziomów trudności
NUM_TERRAIN_ROWS = 10

_CURRICULUM_PREFIX = "Curriculum/terrain_levels"


def terrain_levels_panel() -> wr.LinePlot:
    warianty = "|".join(("mean",) + TERRAIN_TYPES)
    return wr.LinePlot(
        title="Poziom curriculum wg typu terenu",
        x="Step",
        metric_regex=f"^{_CURRICULUM_PREFIX}/(?:{warianty})$",
        title_y="średni poziom (0 = najłatwiejszy)",
        range_y=(0.0, float(NUM_TERRAIN_ROWS - 1)),
        legend_position="east",
        smoothing_factor=0.0,
        layout=wr.Layout(w=16, h=10),
    )


def tracking_panel() -> wr.LinePlot:
    """Jak dobrze polityka trafia w zadaną prędkość — błąd liniowy i kątowy."""
    return wr.LinePlot(
        title="Błąd śledzenia komendy prędkości",
        x="Step",
        y=["Episode_Metrics/vel_error_xy", "Episode_Metrics/vel_error_yaw"],
        title_y="błąd [m/s] / [rad/s]",
        legend_position="east",
        layout=wr.Layout(w=8, h=8),
    )


def terminations_panel() -> wr.LinePlot:
    """Z jakiego powodu kończą się epizody — czyli JAK robot przegrywa."""
    return wr.LinePlot(
        title="Powody zakończenia epizodu",
        x="Step",
        y=[
            "Episode_Termination/fell_over",
            "Episode_Termination/trunk_contact",
            "Episode_Termination/time_out",
            "Episode_Termination/nan",
        ],
        title_y="udział epizodów",
        legend_position="east",
        layout=wr.Layout(w=8, h=8),
    )


def build_workspace(view_url: str | None = None) -> ws.Workspace:
    sekcja = ws.Section(
        name="Postęp treningu (zbiorczo)",
        panels=[
            terrain_levels_panel(),
            tracking_panel(),
            terminations_panel(),
        ],
        is_open=True,
    )
    if view_url:
        workspace = ws.Workspace.from_url(view_url)
        workspace.sections = [sekcja]
        return workspace

    return ws.Workspace(
        entity=ENTITY,
        project=PROJECT,
        name=WORKSPACE_NAME,
        auto_generate_panels=True,
        sections=[sekcja],
    )


def build_report(run_filter: str | None) -> wr.Report:
    """Składa raport z panelami zbiorczymi."""
    runset = wr.Runset(entity=ENTITY, project=PROJECT, name="Przebiegi")
    if run_filter:
        runset.query = run_filter

    return wr.Report(
        entity=ENTITY,
        project=PROJECT,
        title="RoboDog — postęp treningu",
        description=(
            "Panele zbiorcze generowane skryptem scripts/wandb_report.py. "
            "Kluczowy wykres: poziom curriculum osobno dla każdego z 7 typów terenu — "
            "rozjazd między krzywymi pokazuje, który teren jest wąskim gardłem."
        ),
        blocks=[
            wr.H1("Curriculum terenu"),
            wr.P(
                "Wysokość krzywej = na jak trudnym wierszu siatki utrzymują się roboty "
                "danego typu terenu. Rozjazd między krzywymi wskazuje wąskie gardło: "
                "jeśli `flat` dobija do maksimum, a `pyramid_stairs_inv` stoi nisko, "
                "robot umie chodzić, ale nie umie schodzić po schodach."
            ),
            wr.PanelGrid(runsets=[runset], panels=[terrain_levels_panel()]),
            wr.H1("Jakość sterowania"),
            wr.PanelGrid(
                runsets=[runset],
                panels=[tracking_panel(), terminations_panel()],
            ),
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-filter",
        default=None,
        help="Fragment nazwy przebiegu, np. 'rough-cnn'. Bez tego raport bierze wszystkie.",
    )
    parser.add_argument(
        "--target",
        choices=("workspace", "report", "both"),
        default="workspace",
        help=(
            "workspace = zapisany widok do oglądania W TRAKCIE treningu (domyślne), "
            "report = dokument do pracy, both = oba."
        ),
    )
    parser.add_argument(
        "--view-url",
        default=None,
        help=(
            "Adres istniejącego widoku (…?nw=xxxx) do NADPISANIA. Bez tego "
            "powstaje nowy widok obok starego."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Zbuduj, ale NIE zapisuj niczego w wandb.",
    )
    args = parser.parse_args()

    if args.target in ("workspace", "both"):
        workspace = build_workspace(args.view_url)
        if args.dry_run:
            print(f"[dry-run] Zbudowano widok '{workspace.name}' — nie zapisano.")
        else:
            saved = workspace.save()
            print(f"Zapisano widok workspace: {saved.url}")

    if args.target in ("report", "both"):
        report = build_report(args.run_filter)
        if args.dry_run:
            print(f"[dry-run] Zbudowano raport '{report.title}' — nie zapisano.")
        else:
            report.save()
            print(f"Zapisano raport: {report.url}")


if __name__ == "__main__":
    main()
