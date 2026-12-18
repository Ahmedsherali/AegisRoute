"""
================================================================================
Project Title : AegisRoute AI — Intelligent Disaster Rescue & Autonomous
                Emergency Navigation System
Course        : CSC262 Artificial Intelligence Lab (COMSATS Lahore)
Group Leader  : [Leader Name] | SP25-BCS-009
Member 2      : [Member 2 Name | Reg No]
Member 3      : [Member 3 Name | Reg No]
Phase         : Phase 4 — Multi-Victim Optimization (Genetic Algorithm & Hill
                Climbing), 5 Built-in Test Cases & Dynamic Live Obstacle
                Re-routing (builds on Phases 1, 2 & 3)
================================================================================
"""

from __future__ import annotations

import tkinter as tk

from aegisroute.gui.app import AegisRouteApp
from aegisroute.gui.theme import enable_windows_dpi_awareness


# What it does : Starts the AegisRoute AI Phase 4 application.
# Inputs       : None.
# Returns      : Nothing (runs until the window is closed).
# Steps        : 1) Enable DPI awareness. 2) Create the Tk root window.
#                3) Create the application. 4) Start the Tk main loop.
def main() -> None:
    enable_windows_dpi_awareness()
    root = tk.Tk()
    AegisRouteApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
