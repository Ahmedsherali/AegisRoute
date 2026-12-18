"""Midnight theme palette, UI interaction constants, and Windows/Tk DPI helpers."""

from __future__ import annotations

import ctypes
import tkinter as tk
from typing import Dict, List, Tuple

from aegisroute.core.models import TERRAIN_FLOOD, TERRAIN_ROAD, TERRAIN_RUBBLE

MODE_WALL: str = "WALL"
MODE_START: str = "START"
MODE_GOAL: str = "GOAL"
MODE_MEDKIT: str = "MEDKIT"
MODE_VICTIM: str = "VICTIM"
MODE_ROAD: str = "ROAD"
MODE_RUBBLE: str = "RUBBLE"
MODE_FLOOD: str = "FLOOD"

MODE_LABELS: Dict[str, str] = {
    MODE_WALL: "Fire / Collapsed Wall (Blocked)",
    MODE_START: "Move Start (Rescue)",
    MODE_GOAL: "Move Goal (Hospital)",
    MODE_MEDKIT: "Place / Toggle Medkit Depot",
    MODE_VICTIM: "Place / Toggle Victim (Max 6)",
    MODE_ROAD: "Paint Clear Road (Cost 1)",
    MODE_RUBBLE: "Paint Rubble / Traffic (Cost 4)",
    MODE_FLOOD: "Paint Flooded Street (Cost 8)",
}

MODE_BUTTON_TEXT: Dict[str, str] = {
    MODE_WALL: "Fire / Wall  [1]",
    MODE_START: "Move Start  [2]",
    MODE_GOAL: "Move Goal  [3]",
    MODE_MEDKIT: "Medkit Depot [7]",
    MODE_VICTIM: "Victim (V)   [8]",
    MODE_ROAD: "Clear Road  [4]",
    MODE_RUBBLE: "Rubble (4)  [5]",
    MODE_FLOOD: "Flood (8)   [6]",
}

MODE_ORDER: List[str] = [
    MODE_WALL,
    MODE_START,
    MODE_GOAL,
    MODE_ROAD,
    MODE_RUBBLE,
    MODE_FLOOD,
    MODE_MEDKIT,
    MODE_VICTIM,
]

MODE_TO_TERRAIN: Dict[str, str] = {
    MODE_ROAD: TERRAIN_ROAD,
    MODE_RUBBLE: TERRAIN_RUBBLE,
    MODE_FLOOD: TERRAIN_FLOOD,
}

KEY_TO_MODE: Dict[str, str] = {
    "1": MODE_WALL,
    "2": MODE_START,
    "3": MODE_GOAL,
    "4": MODE_ROAD,
    "5": MODE_RUBBLE,
    "6": MODE_FLOOD,
    "7": MODE_MEDKIT,
    "8": MODE_VICTIM,
}

SPEED_NAMES: Dict[int, str] = {
    0: "Instant",
    1: "Very Fast",
    2: "Fast",
    3: "Medium",
    4: "Slow",
    5: "Very Slow",
}

SPEED_SETTINGS: Dict[int, Tuple[int, int]] = {
    0: (0, 0),
    1: (1, 12),
    2: (5, 4),
    3: (15, 2),
    4: (30, 1),
    5: (90, 1),
}


class MidnightTheme:
    """Dark 'Midnight' color palette ported from legacy-java main.css & UIConstants."""

    BG_PRIMARY = "#0f172a"
    BG_SURFACE = "#1e293b"
    BG_CARD = "#273549"
    BG_CARD_INNER = "#334155"

    BORDER_SUBTLE = "#334155"
    BORDER_STRONG = "#475569"

    CELL_ROAD = "#334155"
    CELL_ROAD_OUTLINE = "#1e293b"
    CELL_RUBBLE = "#c2410c"
    CELL_FLOOD = "#0284c7"
    CELL_WALL = "#020617"
    CELL_WALL_OUTLINE = "#1e293b"
    CELL_START = "#22c55e"
    CELL_GOAL = "#ef4444"
    CELL_MEDKIT = "#d946ef"
    CELL_MEDKIT_OUTLINE = "#f0abfc"
    CELL_VICTIM = "#ec4899"
    CELL_VICTIM_OUTLINE = "#fbcfe8"
    CELL_AGENT = "#38bdf8"
    CELL_VISITED = "#7c3aed"
    CELL_FRONTIER = "#2dd4bf"
    CELL_PATH = "#facc15"
    CELL_HOVER = "#475569"

    ACCENT_PRIMARY = "#3b82f6"
    ACCENT_PRIMARY_HOVER = "#2563eb"
    ACCENT_RUN = "#16a34a"
    ACCENT_RUN_HOVER = "#15803d"
    ACCENT_CYAN = "#38bdf8"
    ACCENT_AMBER = "#f59e0b"

    BTN_SECONDARY = "#334155"
    BTN_SECONDARY_HOVER = "#475569"
    BTN_DANGER = "#3f222a"
    BTN_DANGER_HOVER = "#7f1d1d"

    TEXT_PRIMARY = "#f8fafc"
    TEXT_SECONDARY = "#cbd5e1"
    TEXT_MUTED = "#94a3b8"
    TEXT_HINT = "#64748b"

    STATUS_GOOD = "#22c55e"
    STATUS_BAD = "#ef4444"
    STATUS_WARN = "#f59e0b"


# What it does : Makes text and the canvas sharper on high-DPI Windows screens.
# Inputs       : None.
# Returns      : Nothing.
# Steps        : 1) Ask Windows for DPI awareness. 2) Ignore the error if this
#                is not Windows or the call is not available.
def enable_windows_dpi_awareness() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


# What it does : Finds how much bigger the screen is than a standard 96 DPI screen.
# Inputs       : root - the Tk root window.
# Returns      : A scale factor (1.0 or more).
# Steps        : 1) Ask Tk for its scaling value. 2) Divide by 96/72.
#                3) Fall back to 1.0 if Tk cannot answer.
def detect_dpi_scale(root: tk.Tk) -> float:
    try:
        tk_scaling = float(root.tk.call("tk", "scaling"))
        return max(1.0, tk_scaling / (96.0 / 72.0))
    except Exception:
        return 1.0


# What it does : Scales a pixel size so the UI looks right on any display.
# Inputs       : px - standard 96 DPI pixels; dpi_scale - detected DPI factor.
# Returns      : The scaled size as an integer (at least 1).
# Steps        : 1) Multiply px by dpi_scale. 2) Round and clamp to at least 1.
def scale_px(px: int, dpi_scale: float) -> int:
    return max(1, int(round(px * dpi_scale)))
