"""GUI subpackage exposing MidnightTheme, DPI helpers, and AegisRouteApp."""

from aegisroute.gui.app import AegisRouteApp
from aegisroute.gui.theme import (
    MidnightTheme,
    detect_dpi_scale,
    enable_windows_dpi_awareness,
    scale_px,
)

__all__ = [
    "AegisRouteApp",
    "MidnightTheme",
    "enable_windows_dpi_awareness",
    "detect_dpi_scale",
    "scale_px",
]
