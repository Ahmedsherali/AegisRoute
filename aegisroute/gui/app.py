"""Tkinter GUI application (AegisRouteApp) for AegisRoute AI."""

from __future__ import annotations

import math
import tkinter as tk
from functools import partial
from tkinter import ttk
from typing import Dict, List, Optional, Tuple

from aegisroute.core.maze_generator import MazeGenerator
from aegisroute.core.models import (
    ALGORITHM_ASTAR,
    ALGORITHM_NAMES,
    CSP_STATUS_FAIL,
    CSP_STATUS_PASS,
    DEFAULT_BATTERY_BUDGET,
    DEFAULT_CELL_SIZE,
    DEFAULT_COLS,
    DEFAULT_IDS_MAX_DEPTH,
    DEFAULT_ROWS,
    DIAGONAL_COST_FACTOR,
    HEURISTIC_MANHATTAN,
    HEURISTIC_NAMES,
    MAX_BATTERY_BUDGET,
    MAX_VICTIMS,
    MIN_BATTERY_BUDGET,
    OPTIMIZER_GA,
    OPTIMIZER_NAMES,
    STATUS_CUTOFF,
    STATUS_FOUND,
    TERRAIN_FLOOD,
    TERRAIN_LABELS,
    TERRAIN_ROAD,
    TERRAIN_RUBBLE,
    TEST_CASE_NAMES,
    Cell,
    GridModel,
)
from aegisroute.core.scenarios import TestScenarioLoader, WeightedScenarioGenerator
from aegisroute.csp.validator import CSPResult, CSPValidator
from aegisroute.expert_system.rule_engine import ExpertSystem
from aegisroute.gui.theme import (
    KEY_TO_MODE,
    MODE_BUTTON_TEXT,
    MODE_FLOOD,
    MODE_GOAL,
    MODE_LABELS,
    MODE_MEDKIT,
    MODE_ORDER,
    MODE_ROAD,
    MODE_RUBBLE,
    MODE_START,
    MODE_TO_TERRAIN,
    MODE_VICTIM,
    MODE_WALL,
    SPEED_NAMES,
    SPEED_SETTINGS,
    MidnightTheme,
    detect_dpi_scale,
    scale_px,
)
from aegisroute.search.engine import SearchEngine
from aegisroute.search.result import SearchResult


class AegisRouteApp:
    """Midnight-themed Tkinter GUI for AegisRoute AI (Phase 4)."""

    # What it does : Builds the whole application window and its state.
    # Inputs       : root - the Tk root window.
    # Returns      : Nothing.
    # Steps        : 1) Create grid model, generators, search engine, CSP
    #                validator, expert system and test scenario loader.
    #                2) Create all Tk variables for controls, metrics and legend.
    #                3) Configure window, styles, layout and canvas.
    #                4) Bind events, populate initial metrics and AI advice.
    def __init__(self, root: tk.Tk) -> None:
        self.root: tk.Tk = root
        self.model: GridModel = GridModel(DEFAULT_ROWS, DEFAULT_COLS)
        self.maze_generator: MazeGenerator = MazeGenerator()
        self.scenario_generator: WeightedScenarioGenerator = WeightedScenarioGenerator()
        self.search_engine: SearchEngine = SearchEngine(self.model)
        self.csp_validator: CSPValidator = CSPValidator(self.model, self.search_engine)
        self.expert_system: ExpertSystem = ExpertSystem()
        self.test_loader: TestScenarioLoader = TestScenarioLoader()

        self.active_mode: str = MODE_WALL
        self._hover_coords: Optional[Tuple[int, int]] = None

        self._cell_rects: List[List[int]] = []
        self._start_badge_id: Optional[int] = None
        self._goal_badge_id: Optional[int] = None
        self._medkit_badge_id: Optional[int] = None
        self._victim_badge_ids: List[int] = []
        self._agent_badge_id: Optional[int] = None
        self._cell_size: float = float(DEFAULT_CELL_SIZE)
        self._offset_x: float = 0.0
        self._offset_y: float = 0.0

        self._animation_job: Optional[str] = None
        self._reroute_job: Optional[str] = None
        self._animation_result: Optional[SearchResult] = None
        self._last_csp_result: Optional[CSPResult] = None
        self._animation_visited_index: int = 0
        self._animation_path_index: int = 0
        self._search_marks_visible: bool = False
        self._active_agent_pos: Optional[Tuple[int, int]] = None
        self._traversed_prefix: List[Tuple[int, int]] = []
        self._traversed_cost: float = 0.0
        self._mission_medkit_done: bool = False
        self._mission_victims_done: set = set()

        self.var_start_pos = tk.StringVar()
        self.var_goal_pos = tk.StringVar()
        self.var_medkit_pos = tk.StringVar()
        self.var_victim_stats = tk.StringVar()
        self.var_wall_stats = tk.StringVar()
        self.var_road_stats = tk.StringVar()
        self.var_rubble_stats = tk.StringVar()
        self.var_flood_stats = tk.StringVar()
        self.var_footer_cursor = tk.StringVar(
            value="Cursor: Row --, Col --  |  Move pointer over grid"
        )
        self.var_footer_mode = tk.StringVar(
            value=f"Active Mode: {MODE_LABELS[MODE_WALL]}"
        )

        self.var_test_case = tk.StringVar(value=TEST_CASE_NAMES[0])
        self.var_algorithm = tk.StringVar(value=ALGORITHM_ASTAR)
        self.var_heuristic = tk.StringVar(value=HEURISTIC_MANHATTAN)
        self.var_optimizer = tk.StringVar(value=OPTIMIZER_GA)
        self.var_allow_diagonal = tk.BooleanVar(value=False)
        self.var_drop_live_fire = tk.BooleanVar(value=True)
        self.var_speed = tk.IntVar(value=2)
        self.var_speed_label = tk.StringVar(value=f"Speed: {SPEED_NAMES[2]}")

        self.var_safe_buffer = tk.BooleanVar(value=False)
        self.var_battery_budget = tk.IntVar(value=DEFAULT_BATTERY_BUDGET)
        self.var_battery_unlimited = tk.BooleanVar(value=False)
        self.var_battery_label = tk.StringVar(
            value=f"Battery Budget: {DEFAULT_BATTERY_BUDGET}"
        )

        self.var_metric_algorithm = tk.StringVar()
        self.var_metric_status = tk.StringVar()
        self.var_metric_csp = tk.StringVar()
        self.var_metric_battery = tk.StringVar()
        self.var_metric_nodes = tk.StringVar()
        self.var_metric_cost = tk.StringVar()
        self.var_metric_length = tk.StringVar()
        self.var_metric_time = tk.StringVar()
        self.var_metric_frontier = tk.StringVar()
        self.var_status_message = tk.StringVar()
        self.metric_status_label: Optional[tk.Label] = None
        self.metric_csp_label: Optional[tk.Label] = None

        self._mode_buttons: Dict[str, tk.Button] = {}
        self._button_colors: Dict[tk.Widget, Tuple[str, str]] = {}
        self.heuristic_combo: Optional[ttk.Combobox] = None
        self.optimizer_combo: Optional[ttk.Combobox] = None
        self.battery_scale: Optional[tk.Scale] = None
        self.battery_spinbox: Optional[tk.Spinbox] = None
        self.advisor_text: Optional[tk.Text] = None
        self.sidebar_canvas: Optional[tk.Canvas] = None
        self.sidebar_frame: Optional[tk.Frame] = None
        self._sidebar_window_id: Optional[int] = None

        self._dpi_scale: float = self._detect_dpi_scale()
        self._configure_window()
        self._configure_ttk_styles()
        self._build_layout()
        self._init_canvas_items()
        self._bind_events()
        self._fit_window_to_content()
        self._reset_metrics_panel()
        self._update_heuristic_state()
        self._update_battery_controls_state()
        self._refresh_all()
        self.on_check_ai_advice()

    # What it does : Finds how much bigger the screen is than a standard 96 DPI screen.
    # Inputs       : None.
    # Returns      : A scale factor (1.0 or more).
    # Steps        : 1) Delegate to detect_dpi_scale in aegisroute.gui.theme.
    def _detect_dpi_scale(self) -> float:
        return detect_dpi_scale(self.root)

    # What it does : Scales a pixel size so the UI looks right on any display.
    # Inputs       : px - the size in standard 96 DPI pixels.
    # Returns      : The scaled size as an integer (at least 1).
    # Steps        : 1) Delegate to scale_px using self._dpi_scale.
    def _s(self, px: int) -> int:
        return scale_px(px, self._dpi_scale)

    # What it does : Sets the window title, color, size and minimum size.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Set title and background. 2) Compute a window size that
    #                fits the screen. 3) Center it and set its minimum size.
    #                4) Make the close button stop any running animation first.
    def _configure_window(self) -> None:
        self.root.title("AegisRoute AI — Disaster Rescue Search Studio")
        self.root.configure(bg=MidnightTheme.BG_PRIMARY)

        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        win_w = min(self._s(1240), int(screen_w * 0.94))
        win_h = min(self._s(720), int(screen_h * 0.90))
        pos_x = max(0, (screen_w - win_w) // 2)
        pos_y = max(0, (screen_h - win_h) // 2)

        self.root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.root.minsize(
            min(self._s(980), int(screen_w * 0.85)),
            min(self._s(580), int(screen_h * 0.80)),
        )
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # What it does : Gives the dropdowns and the scrollbar a dark Midnight look.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Switch to the "clam" ttk theme (it allows custom colors).
    #                2) Style the combobox and the vertical scrollbar.
    #                3) Style the dropdown list popup colors.
    def _configure_ttk_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Midnight.TCombobox",
            fieldbackground=MidnightTheme.BG_CARD_INNER,
            background=MidnightTheme.BG_CARD_INNER,
            foreground=MidnightTheme.TEXT_PRIMARY,
            arrowcolor=MidnightTheme.TEXT_PRIMARY,
            bordercolor=MidnightTheme.BORDER_STRONG,
            lightcolor=MidnightTheme.BG_CARD_INNER,
            darkcolor=MidnightTheme.BG_CARD_INNER,
            selectbackground=MidnightTheme.BG_CARD_INNER,
            selectforeground=MidnightTheme.TEXT_PRIMARY,
        )
        style.map(
            "Midnight.TCombobox",
            fieldbackground=[
                ("readonly", MidnightTheme.BG_CARD_INNER),
                ("disabled", MidnightTheme.BG_CARD),
            ],
            foreground=[("disabled", MidnightTheme.TEXT_HINT)],
            selectbackground=[("readonly", MidnightTheme.BG_CARD_INNER)],
            selectforeground=[("readonly", MidnightTheme.TEXT_PRIMARY)],
        )
        style.configure(
            "Midnight.Vertical.TScrollbar",
            background=MidnightTheme.BORDER_STRONG,
            troughcolor=MidnightTheme.BG_SURFACE,
            bordercolor=MidnightTheme.BG_SURFACE,
            arrowcolor=MidnightTheme.TEXT_SECONDARY,
            lightcolor=MidnightTheme.BORDER_STRONG,
            darkcolor=MidnightTheme.BORDER_STRONG,
        )
        self.root.option_add(
            "*TCombobox*Listbox.background", MidnightTheme.BG_CARD_INNER
        )
        self.root.option_add(
            "*TCombobox*Listbox.foreground", MidnightTheme.TEXT_PRIMARY
        )
        self.root.option_add(
            "*TCombobox*Listbox.selectBackground", MidnightTheme.ACCENT_PRIMARY
        )
        self.root.option_add(
            "*TCombobox*Listbox.selectForeground", MidnightTheme.TEXT_PRIMARY
        )

    # What it does : Makes sure the first window size never clips the sidebar.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Let Tk finish layout work. 2) Read the requested size.
    #                3) Resize and center the window within the screen limits.
    def _fit_window_to_content(self) -> None:
        self.root.update_idletasks()
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        req_w = max(self.root.winfo_width(), self.root.winfo_reqwidth())
        req_h = max(self.root.winfo_height(), self.root.winfo_reqheight())

        target_w = min(max(req_w, self._s(1240)), int(screen_w * 0.94))
        target_h = min(max(req_h, self._s(720)), int(screen_h * 0.90))
        pos_x = max(0, (screen_w - target_w) // 2)
        pos_y = max(0, (screen_h - target_h) // 2)
        self.root.geometry(f"{target_w}x{target_h}+{pos_x}+{pos_y}")

    # What it does : Lays out header, workspace, footer and divider lines.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Let the workspace row stretch. 2) Build the header,
    #                a divider, the workspace, another divider and the footer.
    def _build_layout(self) -> None:
        self.root.grid_rowconfigure(2, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        self._build_header()
        tk.Frame(self.root, bg=MidnightTheme.BORDER_SUBTLE, height=1).grid(
            row=1, column=0, columnspan=2, sticky="ew"
        )
        self._build_workspace()
        tk.Frame(self.root, bg=MidnightTheme.BORDER_SUBTLE, height=1).grid(
            row=3, column=0, columnspan=2, sticky="ew"
        )
        self._build_footer()

    # What it does : Builds the top title bar with the grid-size badge.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Create the header frame. 2) Add the title and subtitle
    #                on the left. 3) Add the grid-size badge on the right.
    def _build_header(self) -> None:
        header = tk.Frame(
            self.root,
            bg=MidnightTheme.BG_SURFACE,
            padx=self._s(16),
            pady=self._s(7),
        )
        header.grid(row=0, column=0, columnspan=2, sticky="ew")

        title_box = tk.Frame(header, bg=MidnightTheme.BG_SURFACE)
        title_box.pack(side="left", fill="y")

        tk.Label(
            title_box,
            text="AegisRoute AI",
            font=("Segoe UI", 14, "bold"),
            fg=MidnightTheme.TEXT_PRIMARY,
            bg=MidnightTheme.BG_SURFACE,
        ).pack(anchor="w")

        tk.Label(
            title_box,
            text="Intelligent Disaster Rescue & Autonomous Emergency Navigation  |  CSC262 AI Lab",
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_MUTED,
            bg=MidnightTheme.BG_SURFACE,
        ).pack(anchor="w")

        badge = tk.Label(
            header,
            text=f"GRID {self.model.rows} × {self.model.cols}",
            font=("Consolas", 9, "bold"),
            fg=MidnightTheme.ACCENT_CYAN,
            bg=MidnightTheme.BG_CARD,
            padx=self._s(10),
            pady=self._s(4),
            highlightbackground=MidnightTheme.BORDER_SUBTLE,
            highlightthickness=1,
        )
        badge.pack(side="right", pady=2)

    # What it does : Builds the middle area: the grid canvas and the right sidebar.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Create the canvas container and the canvas.
    #                2) Create the sidebar wrapper with a left border line.
    #                3) Fill the scrollable sidebar with all the control cards.
    def _build_workspace(self) -> None:
        canvas_container = tk.Frame(
            self.root,
            bg=MidnightTheme.BG_PRIMARY,
            padx=self._s(14),
            pady=self._s(10),
        )
        canvas_container.grid(row=2, column=0, sticky="nsew")
        canvas_container.grid_rowconfigure(0, weight=1)
        canvas_container.grid_columnconfigure(0, weight=1)

        init_w = self._s(self.model.cols * DEFAULT_CELL_SIZE + 8)
        init_h = self._s(self.model.rows * DEFAULT_CELL_SIZE + 8)
        self.canvas = tk.Canvas(
            canvas_container,
            width=init_w,
            height=init_h,
            bg=MidnightTheme.BG_PRIMARY,
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")

        sidebar_wrapper = tk.Frame(
            self.root,
            bg=MidnightTheme.BG_SURFACE,
            width=self._s(350),
        )
        sidebar_wrapper.grid(row=2, column=1, sticky="ns")
        sidebar_wrapper.pack_propagate(False)

        tk.Frame(
            sidebar_wrapper,
            bg=MidnightTheme.BORDER_SUBTLE,
            width=1,
        ).pack(side="left", fill="y")

        self._build_scrollable_sidebar(sidebar_wrapper)

        self._build_test_cases_card(self.sidebar_frame)
        self._build_search_card(self.sidebar_frame)
        self._build_csp_card(self.sidebar_frame)
        self._build_metrics_card(self.sidebar_frame)
        self._build_advisor_card(self.sidebar_frame)
        self._build_mode_card(self.sidebar_frame)
        self._build_controls_card(self.sidebar_frame)
        self._build_status_legend_card(self.sidebar_frame)
        self._build_hints_footer(self.sidebar_frame)

    # What it does : Creates a sidebar that scrolls, so every control fits on small screens.
    # Inputs       : wrapper - the frame that will hold the scrollable area.
    # Returns      : Nothing (stores sidebar_canvas and sidebar_frame on self).
    # Steps        : 1) Create a canvas and a dark scrollbar linked together.
    #                2) Put a frame inside the canvas to hold the cards.
    #                3) Bind resize events so the scroll area always matches.
    def _build_scrollable_sidebar(self, wrapper: tk.Frame) -> None:
        self.sidebar_canvas = tk.Canvas(
            wrapper,
            bg=MidnightTheme.BG_SURFACE,
            highlightthickness=0,
        )
        scrollbar = ttk.Scrollbar(
            wrapper,
            orient="vertical",
            style="Midnight.Vertical.TScrollbar",
            command=self.sidebar_canvas.yview,
        )
        self.sidebar_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.sidebar_canvas.pack(side="left", fill="both", expand=True)

        self.sidebar_frame = tk.Frame(
            self.sidebar_canvas,
            bg=MidnightTheme.BG_SURFACE,
            padx=self._s(12),
            pady=self._s(10),
        )
        self._sidebar_window_id = self.sidebar_canvas.create_window(
            (0, 0), window=self.sidebar_frame, anchor="nw"
        )
        self.sidebar_frame.bind("<Configure>", self._on_sidebar_content_resize)
        self.sidebar_canvas.bind("<Configure>", self._on_sidebar_canvas_resize)

    # What it does : Updates the scrollable height when the sidebar content changes size.
    # Inputs       : _event - the Tk resize event (not used).
    # Returns      : Nothing.
    # Steps        : 1) Read the bounding box of everything in the sidebar canvas.
    #                2) Use it as the new scroll region.
    def _on_sidebar_content_resize(self, _event: tk.Event) -> None:
        self.sidebar_canvas.configure(scrollregion=self.sidebar_canvas.bbox("all"))

    # What it does : Keeps the sidebar content as wide as its canvas.
    # Inputs       : event - the Tk resize event holding the new width.
    # Returns      : Nothing.
    # Steps        : 1) Set the inner window width to the canvas width.
    def _on_sidebar_canvas_resize(self, event: tk.Event) -> None:
        self.sidebar_canvas.itemconfigure(self._sidebar_window_id, width=event.width)

    # What it does : Scrolls the sidebar with the mouse wheel when the pointer is over it.
    # Inputs       : event - the Tk mouse wheel event.
    # Returns      : Nothing.
    # Steps        : 1) Find which widget is under the pointer. 2) Walk up its
    #                parents to see if it belongs to the sidebar. 3) If yes, scroll
    #                the canvas by one unit per wheel notch.
    def _on_mouse_wheel(self, event: tk.Event) -> None:
        widget = self.root.winfo_containing(event.x_root, event.y_root)
        while widget is not None:
            if widget == self.sidebar_canvas:
                scroll_units = int(-1 * (event.delta / 120))
                self.sidebar_canvas.yview_scroll(scroll_units, "units")
                return
            widget = widget.master

    # What it does : Creates a titled card (rounded panel look) inside the sidebar.
    # Inputs       : parent frame and the card title text.
    # Returns      : The card Frame where the caller adds its widgets.
    # Steps        : 1) Create a bordered frame. 2) Add the cyan title label.
    #                3) Add a thin divider line under the title.
    def _create_sidebar_card(self, parent: tk.Frame, title: str) -> tk.Frame:
        card = tk.Frame(
            parent,
            bg=MidnightTheme.BG_CARD,
            padx=self._s(10),
            pady=self._s(7),
            highlightbackground=MidnightTheme.BORDER_SUBTLE,
            highlightthickness=1,
        )
        card.pack(fill="x", pady=(0, self._s(7)))

        tk.Label(
            card,
            text=title,
            font=("Segoe UI", 8, "bold"),
            fg=MidnightTheme.ACCENT_CYAN,
            bg=MidnightTheme.BG_CARD,
        ).pack(anchor="w")

        tk.Frame(card, bg=MidnightTheme.BORDER_STRONG, height=1).pack(
            fill="x", pady=(self._s(3), self._s(5))
        )
        return card

    # What it does : Creates a flat colored button with a hover color change.
    # Inputs       : parent widget, button text, normal color, hover color,
    #                text color, command to run on click, font size and padding.
    # Returns      : The new tk.Button (the caller places it with pack or grid).
    # Steps        : 1) Create the button with the given colors. 2) Remember its
    #                normal and hover colors. 3) Bind mouse enter/leave to change color.
    def _create_button(
        self,
        parent: tk.Widget,
        text: str,
        normal_bg: str,
        hover_bg: str,
        text_color: str,
        command,
        font_size: int = 8,
        vertical_padding: int = 4,
    ) -> tk.Button:
        button = tk.Button(
            parent,
            text=text,
            font=("Segoe UI", font_size, "bold"),
            fg=text_color,
            bg=normal_bg,
            activebackground=hover_bg,
            activeforeground=MidnightTheme.TEXT_PRIMARY,
            bd=0,
            relief="flat",
            pady=self._s(vertical_padding),
            cursor="hand2",
            command=command,
        )
        self._button_colors[button] = (normal_bg, hover_bg)
        button.bind("<Enter>", self._on_button_enter)
        button.bind("<Leave>", self._on_button_leave)
        return button

    # What it does : Changes a button to its hover color when the mouse enters.
    # Inputs       : event - the Tk event (event.widget is the button).
    # Returns      : Nothing.
    # Steps        : 1) Look up the hover color saved for this button.
    #                2) Apply it as the background.
    def _on_button_enter(self, event: tk.Event) -> None:
        colors = self._button_colors.get(event.widget)
        if colors is not None:
            event.widget.configure(bg=colors[1])

    # What it does : Restores a button's normal color when the mouse leaves.
    # Inputs       : event - the Tk event (event.widget is the button).
    # Returns      : Nothing.
    # Steps        : 1) Look up the normal color saved for this button.
    #                2) Apply it as the background.
    def _on_button_leave(self, event: tk.Event) -> None:
        colors = self._button_colors.get(event.widget)
        if colors is not None:
            event.widget.configure(bg=colors[0])

    # What it does : Builds the 1-click TEST SCENARIOS card with dropdown and Load button.
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Create the card. 2) Add the Test Case combobox listing all
    #                5 built-in scenarios. 3) Add the Load Test Case button.
    def _build_test_cases_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "TEST SCENARIOS (1-CLICK)")

        test_combo = ttk.Combobox(
            card,
            textvariable=self.var_test_case,
            values=TEST_CASE_NAMES,
            state="readonly",
            style="Midnight.TCombobox",
            font=("Segoe UI", 9),
        )
        test_combo.pack(fill="x", pady=(0, self._s(5)))

        load_button = self._create_button(
            card,
            "Load Test Case",
            MidnightTheme.ACCENT_PRIMARY,
            MidnightTheme.ACCENT_PRIMARY_HOVER,
            MidnightTheme.TEXT_PRIMARY,
            self.on_load_test_case,
            font_size=9,
            vertical_padding=4,
        )
        load_button.pack(fill="x")

    # What it does : Builds the SEARCH card: algorithm, heuristic, optimizer,
    #                diagonal/live-fire toggles, speed slider and Run/Clear buttons.
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Add Algorithm, Heuristic and Victim Optimizer dropdowns.
    #                2) Add Allow Diagonal and Drop Live Fire checkboxes.
    #                3) Add the speed slider and Run Search / Clear Search buttons.
    def _build_search_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "SEARCH & OPTIMIZATION")

        tk.Label(
            card,
            text="Algorithm",
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
        ).pack(anchor="w")
        algorithm_combo = ttk.Combobox(
            card,
            textvariable=self.var_algorithm,
            values=ALGORITHM_NAMES,
            state="readonly",
            style="Midnight.TCombobox",
            font=("Segoe UI", 9),
        )
        algorithm_combo.pack(fill="x", pady=(0, self._s(4)))
        algorithm_combo.bind("<<ComboboxSelected>>", self._on_algorithm_changed)

        tk.Label(
            card,
            text="Heuristic (A* only)",
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
        ).pack(anchor="w")
        self.heuristic_combo = ttk.Combobox(
            card,
            textvariable=self.var_heuristic,
            values=HEURISTIC_NAMES,
            state="readonly",
            style="Midnight.TCombobox",
            font=("Segoe UI", 9),
        )
        self.heuristic_combo.pack(fill="x", pady=(0, self._s(4)))
        self.heuristic_combo.bind("<<ComboboxSelected>>", self._on_algorithm_changed)

        tk.Label(
            card,
            text="Victim Optimizer (2+ Victims)",
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
        ).pack(anchor="w")
        self.optimizer_combo = ttk.Combobox(
            card,
            textvariable=self.var_optimizer,
            values=OPTIMIZER_NAMES,
            state="readonly",
            style="Midnight.TCombobox",
            font=("Segoe UI", 9),
        )
        self.optimizer_combo.pack(fill="x", pady=(0, self._s(4)))
        self.optimizer_combo.bind("<<ComboboxSelected>>", self._on_algorithm_changed)

        tk.Checkbutton(
            card,
            text="Allow Diagonal (8-way)",
            variable=self.var_allow_diagonal,
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
            activebackground=MidnightTheme.BG_CARD,
            activeforeground=MidnightTheme.TEXT_PRIMARY,
            selectcolor=MidnightTheme.BG_CARD_INNER,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        ).pack(anchor="w", pady=(0, self._s(2)))

        tk.Checkbutton(
            card,
            text="Drop Live Fire (click path during run)",
            variable=self.var_drop_live_fire,
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
            activebackground=MidnightTheme.BG_CARD,
            activeforeground=MidnightTheme.TEXT_PRIMARY,
            selectcolor=MidnightTheme.BG_CARD_INNER,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        ).pack(anchor="w", pady=(0, self._s(4)))

        tk.Label(
            card,
            textvariable=self.var_speed_label,
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
        ).pack(anchor="w")
        tk.Scale(
            card,
            from_=0,
            to=5,
            orient="horizontal",
            showvalue=False,
            variable=self.var_speed,
            command=self._on_speed_changed,
            bg=MidnightTheme.BG_CARD,
            fg=MidnightTheme.TEXT_PRIMARY,
            troughcolor=MidnightTheme.BG_CARD_INNER,
            activebackground=MidnightTheme.ACCENT_PRIMARY,
            highlightthickness=0,
            bd=0,
            sliderrelief="flat",
        ).pack(fill="x", pady=(0, self._s(2)))

        speed_hint = tk.Frame(card, bg=MidnightTheme.BG_CARD)
        speed_hint.pack(fill="x", pady=(0, self._s(5)))
        tk.Label(
            speed_hint,
            text="Instant",
            font=("Segoe UI", 7),
            fg=MidnightTheme.TEXT_HINT,
            bg=MidnightTheme.BG_CARD,
        ).pack(side="left")
        tk.Label(
            speed_hint,
            text="Slow",
            font=("Segoe UI", 7),
            fg=MidnightTheme.TEXT_HINT,
            bg=MidnightTheme.BG_CARD,
        ).pack(side="right")

        run_button = self._create_button(
            card,
            "Run Search  [Enter]",
            MidnightTheme.ACCENT_RUN,
            MidnightTheme.ACCENT_RUN_HOVER,
            MidnightTheme.TEXT_PRIMARY,
            self.on_run_search,
            font_size=9,
            vertical_padding=5,
        )
        run_button.pack(fill="x", pady=(0, self._s(5)))

        clear_search_button = self._create_button(
            card,
            "Clear Search  [C]",
            MidnightTheme.BTN_SECONDARY,
            MidnightTheme.BTN_SECONDARY_HOVER,
            MidnightTheme.TEXT_SECONDARY,
            self.on_clear_search,
        )
        clear_search_button.pack(fill="x")

    # What it does : Builds the CSP CONSTRAINTS card (Safe Buffer and Battery Budget).
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Create the card. 2) Add the Safe Buffer Around Fire checkbox.
    #                3) Add the Battery Budget header, numeric Spinbox and slider.
    #                4) Add the Unlimited Battery checkbox.
    def _build_csp_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "CSP CONSTRAINTS")

        tk.Checkbutton(
            card,
            text="Safe Buffer Around Fire (avoid adj.)",
            variable=self.var_safe_buffer,
            command=self._on_csp_setting_changed,
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
            activebackground=MidnightTheme.BG_CARD,
            activeforeground=MidnightTheme.TEXT_PRIMARY,
            selectcolor=MidnightTheme.BG_CARD_INNER,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        ).pack(anchor="w", pady=(0, self._s(5)))

        budget_header = tk.Frame(card, bg=MidnightTheme.BG_CARD)
        budget_header.pack(fill="x", pady=(0, self._s(2)))
        tk.Label(
            budget_header,
            textvariable=self.var_battery_label,
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
        ).pack(side="left")

        self.battery_spinbox = tk.Spinbox(
            budget_header,
            from_=MIN_BATTERY_BUDGET,
            to=MAX_BATTERY_BUDGET,
            width=5,
            textvariable=self.var_battery_budget,
            command=self._on_battery_spinbox_changed,
            font=("Consolas", 8, "bold"),
            fg=MidnightTheme.TEXT_PRIMARY,
            bg=MidnightTheme.BG_CARD_INNER,
            buttonbackground=MidnightTheme.BORDER_STRONG,
            insertbackground=MidnightTheme.TEXT_PRIMARY,
            highlightthickness=1,
            highlightbackground=MidnightTheme.BORDER_STRONG,
            bd=0,
        )
        self.battery_spinbox.pack(side="right")
        self.battery_spinbox.bind("<FocusOut>", self._on_battery_spinbox_event)
        self.battery_spinbox.bind("<Return>", self._on_battery_spinbox_event)

        self.battery_scale = tk.Scale(
            card,
            from_=MIN_BATTERY_BUDGET,
            to=MAX_BATTERY_BUDGET,
            orient="horizontal",
            showvalue=False,
            variable=self.var_battery_budget,
            command=self._on_battery_slider_changed,
            bg=MidnightTheme.BG_CARD,
            fg=MidnightTheme.TEXT_PRIMARY,
            troughcolor=MidnightTheme.BG_CARD_INNER,
            activebackground=MidnightTheme.ACCENT_PRIMARY,
            highlightthickness=0,
            bd=0,
            sliderrelief="flat",
        )
        self.battery_scale.pack(fill="x", pady=(0, self._s(2)))

        tk.Checkbutton(
            card,
            text="Unlimited Battery (ignore budget)",
            variable=self.var_battery_unlimited,
            command=self._on_csp_setting_changed,
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
            activebackground=MidnightTheme.BG_CARD,
            activeforeground=MidnightTheme.TEXT_PRIMARY,
            selectcolor=MidnightTheme.BG_CARD_INNER,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        ).pack(anchor="w")

    # What it does : Builds the LIVE METRICS card with search and CSP status rows.
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Create the card. 2) Add rows for algorithm, status,
    #                CSP status, remaining battery, nodes, cost, length, time
    #                and peak frontier. 3) Add the short status message below.
    def _build_metrics_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "LIVE METRICS")

        self._add_metric_row(card, "Active Algorithm", self.var_metric_algorithm)
        self.metric_status_label = self._add_metric_row(
            card, "Status", self.var_metric_status
        )
        self.metric_csp_label = self._add_metric_row(
            card, "CSP Status", self.var_metric_csp
        )
        self._add_metric_row(card, "Remaining Battery", self.var_metric_battery)
        self._add_metric_row(card, "Nodes Explored", self.var_metric_nodes)
        self._add_metric_row(card, "Path Cost", self.var_metric_cost)
        self._add_metric_row(card, "Path Length (steps)", self.var_metric_length)
        self._add_metric_row(card, "Execution Time", self.var_metric_time)
        self._add_metric_row(card, "Peak Frontier Size", self.var_metric_frontier)

        tk.Label(
            card,
            textvariable=self.var_status_message,
            font=("Segoe UI", 7),
            fg=MidnightTheme.TEXT_MUTED,
            bg=MidnightTheme.BG_CARD,
            wraplength=self._s(290),
            justify="left",
        ).pack(anchor="w", pady=(self._s(3), 0))

    # What it does : Builds the AI ADVISOR card with the Check AI Advice button
    #                and a compact scrollable explanation log.
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Create the card. 2) Add the Check AI Advice button.
    #                3) Add a frame with a dark read-only tk.Text and scrollbar.
    def _build_advisor_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "AI ADVISOR (EXPERT SYSTEM)")

        advice_button = self._create_button(
            card,
            "Check AI Advice  [A]",
            MidnightTheme.ACCENT_PRIMARY,
            MidnightTheme.ACCENT_PRIMARY_HOVER,
            MidnightTheme.TEXT_PRIMARY,
            self.on_check_ai_advice,
        )
        advice_button.pack(fill="x", pady=(0, self._s(5)))

        log_frame = tk.Frame(card, bg=MidnightTheme.BG_CARD_INNER)
        log_frame.pack(fill="x")

        scrollbar = ttk.Scrollbar(
            log_frame,
            orient="vertical",
            style="Midnight.Vertical.TScrollbar",
        )
        self.advisor_text = tk.Text(
            log_frame,
            height=7,
            wrap="word",
            font=("Consolas", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD_INNER,
            insertbackground=MidnightTheme.TEXT_PRIMARY,
            relief="flat",
            bd=0,
            padx=self._s(6),
            pady=self._s(5),
            yscrollcommand=scrollbar.set,
            state="disabled",
        )
        scrollbar.configure(command=self.advisor_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.advisor_text.pack(side="left", fill="both", expand=True)

    # What it does : Adds one "title ... value" row to a metrics card.
    # Inputs       : card frame, the row title and the StringVar holding the value.
    # Returns      : The value Label (so its color can be changed later).
    # Steps        : 1) Create a row frame. 2) Add the title on the left.
    #                3) Add the value label on the right and return it.
    def _add_metric_row(
        self, card: tk.Frame, title: str, variable: tk.StringVar
    ) -> tk.Label:
        row = tk.Frame(card, bg=MidnightTheme.BG_CARD)
        row.pack(fill="x", pady=(0, self._s(2)))

        tk.Label(
            row,
            text=title,
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
        ).pack(side="left")

        value_label = tk.Label(
            row,
            textvariable=variable,
            font=("Consolas", 9, "bold"),
            fg=MidnightTheme.TEXT_PRIMARY,
            bg=MidnightTheme.BG_CARD,
        )
        value_label.pack(side="right")
        return value_label

    # What it does : Builds the TERRAIN BRUSH card with mode buttons and Clear buttons.
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Create the card and a two-column button grid.
    #                2) Add a button for each mode in MODE_ORDER.
    #                3) Add Clear Medkit and Clear Victims buttons in the last row.
    def _build_mode_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "INTERACTION MODE / TERRAIN BRUSH")

        button_grid = tk.Frame(card, bg=MidnightTheme.BG_CARD)
        button_grid.pack(fill="x")
        button_grid.grid_columnconfigure(0, weight=1, uniform="modes")
        button_grid.grid_columnconfigure(1, weight=1, uniform="modes")

        for index, mode_key in enumerate(MODE_ORDER):
            button = tk.Button(
                button_grid,
                text=MODE_BUTTON_TEXT[mode_key],
                font=("Segoe UI", 8, "bold"),
                anchor="w",
                padx=self._s(8),
                pady=self._s(3),
                bd=0,
                relief="flat",
                cursor="hand2",
                command=partial(self.set_mode, mode_key),
            )
            grid_row = index // 2
            grid_col = index % 2
            button.grid(
                row=grid_row,
                column=grid_col,
                sticky="ew",
                padx=(
                    0 if grid_col == 0 else self._s(3),
                    self._s(3) if grid_col == 0 else 0,
                ),
                pady=(0, self._s(3)),
            )
            self._mode_buttons[mode_key] = button

        clear_row = len(MODE_ORDER) // 2
        clear_medkit_btn = self._create_button(
            button_grid,
            "Clear Medkit",
            MidnightTheme.BTN_SECONDARY,
            MidnightTheme.BTN_SECONDARY_HOVER,
            MidnightTheme.TEXT_SECONDARY,
            self.on_clear_medkit,
            vertical_padding=3,
        )
        clear_medkit_btn.grid(
            row=clear_row,
            column=0,
            sticky="ew",
            padx=(0, self._s(3)),
            pady=(0, self._s(3)),
        )

        clear_victims_btn = self._create_button(
            button_grid,
            "Clear Victims",
            MidnightTheme.BTN_SECONDARY,
            MidnightTheme.BTN_SECONDARY_HOVER,
            MidnightTheme.TEXT_SECONDARY,
            self.on_clear_victims,
            vertical_padding=3,
        )
        clear_victims_btn.grid(
            row=clear_row,
            column=1,
            sticky="ew",
            padx=(self._s(3), 0),
            pady=(0, self._s(3)),
        )

    # What it does : Builds the GRID CONTROLS card (maze, weighted scenario, clear
    #                walls and full reset).
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Add the big Generate Maze button. 2) Add the Generate
    #                Weighted Scenario button. 3) Add Clear Walls and Full Reset
    #                side by side.
    def _build_controls_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "GRID CONTROLS")

        maze_button = self._create_button(
            card,
            "Generate Maze  [M]",
            MidnightTheme.ACCENT_PRIMARY,
            MidnightTheme.ACCENT_PRIMARY_HOVER,
            MidnightTheme.TEXT_PRIMARY,
            self.on_generate_maze,
            font_size=9,
            vertical_padding=5,
        )
        maze_button.pack(fill="x", pady=(0, self._s(5)))

        scenario_button = self._create_button(
            card,
            "Generate Weighted Scenario  [W]",
            MidnightTheme.CELL_RUBBLE,
            "#9a3412",
            MidnightTheme.TEXT_PRIMARY,
            self.on_generate_weighted_scenario,
            font_size=9,
            vertical_padding=5,
        )
        scenario_button.pack(fill="x", pady=(0, self._s(5)))

        button_row = tk.Frame(card, bg=MidnightTheme.BG_CARD)
        button_row.pack(fill="x")
        button_row.grid_columnconfigure(0, weight=1)
        button_row.grid_columnconfigure(1, weight=1)

        clear_button = self._create_button(
            button_row,
            "Clear Walls",
            MidnightTheme.BTN_SECONDARY,
            MidnightTheme.BTN_SECONDARY_HOVER,
            MidnightTheme.TEXT_SECONDARY,
            self.on_clear_walls,
        )
        clear_button.grid(row=0, column=0, sticky="ew", padx=(0, self._s(4)))

        reset_button = self._create_button(
            button_row,
            "Full Reset",
            MidnightTheme.BTN_DANGER,
            MidnightTheme.BTN_DANGER_HOVER,
            MidnightTheme.TEXT_SECONDARY,
            self.on_full_reset,
        )
        reset_button.grid(row=0, column=1, sticky="ew", padx=(self._s(4), 0))

    # What it does : Builds the STATUS & LEGEND card listing every cell color.
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Create the card. 2) Describe each legend row as
    #                (fill color, border color, badge letter, text, value
    #                variable, value color). 3) Add every row with _add_legend_row.
    def _build_status_legend_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "STATUS & LEGEND")

        rows = [
            (
                MidnightTheme.CELL_START,
                MidnightTheme.CELL_START,
                "S",
                "Start (Ambulance / Rescue)",
                self.var_start_pos,
                MidnightTheme.CELL_START,
            ),
            (
                MidnightTheme.CELL_GOAL,
                MidnightTheme.CELL_GOAL,
                "G",
                "Goal (Hospital)",
                self.var_goal_pos,
                MidnightTheme.CELL_GOAL,
            ),
            (
                MidnightTheme.CELL_MEDKIT,
                MidnightTheme.CELL_MEDKIT_OUTLINE,
                "M",
                "Medkit Depot (Pickup)",
                self.var_medkit_pos,
                MidnightTheme.CELL_MEDKIT,
            ),
            (
                MidnightTheme.CELL_VICTIM,
                MidnightTheme.CELL_VICTIM_OUTLINE,
                "V1",
                "Victims (Rescue Stops)",
                self.var_victim_stats,
                MidnightTheme.CELL_VICTIM,
            ),
            (
                MidnightTheme.CELL_WALL,
                MidnightTheme.BORDER_STRONG,
                "",
                "Fire / Collapsed Wall (Blocked)",
                self.var_wall_stats,
                MidnightTheme.TEXT_PRIMARY,
            ),
            (
                MidnightTheme.CELL_ROAD,
                MidnightTheme.BORDER_STRONG,
                "1",
                "Clear Road (Cost: 1)",
                self.var_road_stats,
                MidnightTheme.TEXT_SECONDARY,
            ),
            (
                MidnightTheme.CELL_RUBBLE,
                MidnightTheme.CELL_RUBBLE,
                "4",
                "Rubble / Traffic (Cost: 4)",
                self.var_rubble_stats,
                MidnightTheme.CELL_RUBBLE,
            ),
            (
                MidnightTheme.CELL_FLOOD,
                MidnightTheme.CELL_FLOOD,
                "8",
                "Flooded Street (Cost: 8)",
                self.var_flood_stats,
                MidnightTheme.CELL_FLOOD,
            ),
            (
                MidnightTheme.CELL_VISITED,
                MidnightTheme.CELL_VISITED,
                "",
                "Visited / Explored",
                None,
                MidnightTheme.TEXT_SECONDARY,
            ),
            (
                MidnightTheme.CELL_FRONTIER,
                MidnightTheme.CELL_FRONTIER,
                "",
                "Frontier (Waiting)",
                None,
                MidnightTheme.TEXT_SECONDARY,
            ),
            (
                MidnightTheme.CELL_PATH,
                MidnightTheme.CELL_PATH,
                "",
                "Final Rescue Path",
                None,
                MidnightTheme.TEXT_SECONDARY,
            ),
        ]

        for index, row_spec in enumerate(rows):
            is_last_row = index == len(rows) - 1
            self._add_legend_row(card, row_spec, is_last_row)

    # What it does : Adds one legend row (color swatch, description, optional value).
    # Inputs       : card frame, a row spec tuple and whether it is the last row.
    # Returns      : Nothing.
    # Steps        : 1) Unpack the tuple. 2) Add the color swatch on the left.
    #                3) Add the description. 4) If a value variable exists, add it
    #                on the right.
    def _add_legend_row(
        self, card: tk.Frame, row_spec: tuple, is_last_row: bool
    ) -> None:
        fill_hex, border_hex, badge_char, description, variable, value_color = row_spec

        row = tk.Frame(card, bg=MidnightTheme.BG_CARD)
        pad_bottom = 0 if is_last_row else self._s(4)
        row.pack(fill="x", pady=(0, pad_bottom))

        tk.Label(
            row,
            text=badge_char,
            font=("Segoe UI", 8, "bold"),
            fg=MidnightTheme.TEXT_PRIMARY,
            bg=fill_hex,
            width=2,
            height=1,
            highlightbackground=border_hex,
            highlightthickness=1,
        ).pack(side="left", padx=(0, self._s(8)))

        tk.Label(
            row,
            text=description,
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
        ).pack(side="left", anchor="w")

        if variable is not None:
            tk.Label(
                row,
                textvariable=variable,
                font=("Consolas", 8, "bold"),
                fg=value_color,
                bg=MidnightTheme.BG_CARD,
            ).pack(side="right", anchor="e")

    # What it does : Adds small keyboard / mouse hint lines at the bottom of the sidebar.
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Create a frame. 2) Add one small label per hint line.
    def _build_hints_footer(self, parent: tk.Frame) -> None:
        hints = tk.Frame(parent, bg=MidnightTheme.BG_SURFACE)
        hints.pack(fill="x", pady=(2, 0))

        hint_lines = [
            "Left Drag: Brush  |  Right Drag: Erase  |  Live Run Click: Drop Fire",
            "Keys: [1] Fire [2] Start [3] Goal [4] Road [5] Rubble [6] Flood [7] Medkit [8] Victim",
            "[M] Maze  [W] Weighted  [A] AI Advice  [Enter] Run  [C] Clear Search",
        ]
        for line in hint_lines:
            tk.Label(
                hints,
                text=line,
                font=("Segoe UI", 7),
                fg=MidnightTheme.TEXT_HINT,
                bg=MidnightTheme.BG_SURFACE,
            ).pack(anchor="center")

    # What it does : Builds the bottom status bar (cursor info and active mode).
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Create the footer frame. 2) Add the cursor label on the
    #                left. 3) Add the mode label on the right.
    def _build_footer(self) -> None:
        footer = tk.Frame(
            self.root,
            bg=MidnightTheme.BG_SURFACE,
            padx=self._s(16),
            pady=self._s(4),
        )
        footer.grid(row=4, column=0, columnspan=2, sticky="ew")

        tk.Label(
            footer,
            textvariable=self.var_footer_cursor,
            font=("Consolas", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_SURFACE,
        ).pack(side="left")

        tk.Label(
            footer,
            textvariable=self.var_footer_mode,
            font=("Segoe UI", 8, "bold"),
            fg=MidnightTheme.ACCENT_CYAN,
            bg=MidnightTheme.BG_SURFACE,
        ).pack(side="right")

    # What it does : Creates one canvas rectangle per cell plus S, G, M, Victim and Agent badges.
    # Inputs       : None.
    # Returns      : Nothing (stores the canvas item ids on self).
    # Steps        : 1) Delete anything on the canvas. 2) Create a placeholder
    #                rectangle for each grid cell and remember its id.
    #                3) Create S, G, M, V1..V6 and moving Agent badges.
    def _init_canvas_items(self) -> None:
        self.canvas.delete("all")
        self._cell_rects = []

        for r in range(self.model.rows):
            row_rects: List[int] = []
            for c in range(self.model.cols):
                rect_id = self.canvas.create_rectangle(
                    0,
                    0,
                    1,
                    1,
                    fill=MidnightTheme.CELL_ROAD,
                    outline=MidnightTheme.CELL_ROAD_OUTLINE,
                    width=1,
                )
                row_rects.append(rect_id)
            self._cell_rects.append(row_rects)

        self._start_badge_id = self.canvas.create_text(
            0,
            0,
            text="S",
            fill=MidnightTheme.TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
        )
        self._goal_badge_id = self.canvas.create_text(
            0,
            0,
            text="G",
            fill=MidnightTheme.TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
        )
        self._medkit_badge_id = self.canvas.create_text(
            0,
            0,
            text="M",
            fill=MidnightTheme.TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
            state="hidden",
        )
        self._victim_badge_ids = []
        for idx in range(MAX_VICTIMS):
            badge_id = self.canvas.create_text(
                0,
                0,
                text=f"V{idx + 1}",
                fill=MidnightTheme.TEXT_PRIMARY,
                font=("Segoe UI", 8, "bold"),
                state="hidden",
            )
            self._victim_badge_ids.append(badge_id)

        self._agent_badge_id = self.canvas.create_oval(
            0,
            0,
            1,
            1,
            fill=MidnightTheme.CELL_AGENT,
            outline=MidnightTheme.TEXT_PRIMARY,
            width=2,
            state="hidden",
        )

    # What it does : Sizes and positions every cell rectangle to fit the canvas.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Read the canvas size. 2) Choose the biggest square cell
    #                size that fits. 3) Center the grid. 4) Move every rectangle
    #                to its pixel box. 5) Re-position the S and G badges.
    def _layout_canvas_geometry(self) -> None:
        cw = max(self.canvas.winfo_width(), 1)
        ch = max(self.canvas.winfo_height(), 1)
        padding = 6.0

        usable_w = max(cw - 2 * padding, self.model.cols * 8)
        usable_h = max(ch - 2 * padding, self.model.rows * 8)

        self._cell_size = min(
            usable_w / self.model.cols, usable_h / self.model.rows
        )
        grid_w = self._cell_size * self.model.cols
        grid_h = self._cell_size * self.model.rows
        self._offset_x = (cw - grid_w) / 2.0
        self._offset_y = (ch - grid_h) / 2.0

        gap = 1.0 if self._cell_size >= 14 else 0.5
        for r in range(self.model.rows):
            y0 = self._offset_y + r * self._cell_size + gap
            y1 = self._offset_y + (r + 1) * self._cell_size - gap
            for c in range(self.model.cols):
                x0 = self._offset_x + c * self._cell_size + gap
                x1 = self._offset_x + (c + 1) * self._cell_size - gap
                self.canvas.coords(self._cell_rects[r][c], x0, y0, x1, y1)

        self._position_endpoint_badges()

    # What it does : Centers S, G, M, Victim and moving Agent badges over their cells.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Pick font sizes from cell_size. 2) Position S and G badges.
    #                3) Show and center M if Medkit exists, else hide it.
    #                4) Show and label V1..Vk for placed victims, hide unused badges.
    #                5) Show the moving rescue agent circle if animating along a path.
    def _position_endpoint_badges(self) -> None:
        font_size = max(7, min(14, int(self._cell_size * 0.48)))
        victim_font_size = max(6, min(11, int(self._cell_size * 0.38)))
        badge_font = ("Segoe UI", font_size, "bold")
        victim_font = ("Segoe UI", victim_font_size, "bold")

        sr, sc = self.model.start_pos
        sx = self._offset_x + (sc + 0.5) * self._cell_size
        sy = self._offset_y + (sr + 0.5) * self._cell_size
        if self._start_badge_id is not None:
            self.canvas.coords(self._start_badge_id, sx, sy)
            self.canvas.itemconfigure(self._start_badge_id, font=badge_font)
            self.canvas.tag_raise(self._start_badge_id)

        gr, gc = self.model.goal_pos
        gx = self._offset_x + (gc + 0.5) * self._cell_size
        gy = self._offset_y + (gr + 0.5) * self._cell_size
        if self._goal_badge_id is not None:
            self.canvas.coords(self._goal_badge_id, gx, gy)
            self.canvas.itemconfigure(self._goal_badge_id, font=badge_font)
            self.canvas.tag_raise(self._goal_badge_id)

        if self._medkit_badge_id is not None:
            if self.model.medkit_pos is not None:
                mr, mc = self.model.medkit_pos
                mx = self._offset_x + (mc + 0.5) * self._cell_size
                my = self._offset_y + (mr + 0.5) * self._cell_size
                self.canvas.coords(self._medkit_badge_id, mx, my)
                self.canvas.itemconfigure(
                    self._medkit_badge_id, font=badge_font, state="normal"
                )
                self.canvas.tag_raise(self._medkit_badge_id)
            else:
                self.canvas.itemconfigure(self._medkit_badge_id, state="hidden")

        for idx, badge_id in enumerate(self._victim_badge_ids):
            if idx < len(self.model.victim_positions):
                vr, vc = self.model.victim_positions[idx]
                vx = self._offset_x + (vc + 0.5) * self._cell_size
                vy = self._offset_y + (vr + 0.5) * self._cell_size
                self.canvas.coords(badge_id, vx, vy)
                self.canvas.itemconfigure(
                    badge_id, text=f"V{idx + 1}", font=victim_font, state="normal"
                )
                self.canvas.tag_raise(badge_id)
            else:
                self.canvas.itemconfigure(badge_id, state="hidden")

        self._position_agent_badge()

    # What it does : Draws or hides the moving rescue vehicle marker during path animation.
    # Inputs       : None (reads self._active_agent_pos).
    # Returns      : Nothing.
    # Steps        : 1) Hide the marker if _active_agent_pos is None.
    #                2) Otherwise place a centered circle inside that cell and raise it.
    def _position_agent_badge(self) -> None:
        if self._agent_badge_id is None:
            return
        if self._active_agent_pos is None:
            self.canvas.itemconfigure(self._agent_badge_id, state="hidden")
            return
        ar, ac = self._active_agent_pos
        radius = max(3.0, self._cell_size * 0.28)
        cx = self._offset_x + (ac + 0.5) * self._cell_size
        cy = self._offset_y + (ar + 0.5) * self._cell_size
        self.canvas.coords(
            self._agent_badge_id, cx - radius, cy - radius, cx + radius, cy + radius
        )
        self.canvas.itemconfigure(self._agent_badge_id, state="normal")
        self.canvas.tag_raise(self._agent_badge_id)

    # What it does : Chooses the fill and outline color of a cell from its state.
    # Inputs       : cell - the Cell to color.
    # Returns      : A (fill color, outline color) tuple.
    # Steps        : 1) Check states in priority order: Start, Goal, Medkit, Victim,
    #                Wall, final Path, Visited, Frontier, Rubble, Flood. 2) If none
    #                apply, use hover color when mouse is over the cell, else road.
    def _cell_colors(self, cell: Cell) -> Tuple[str, str]:
        if cell.is_start:
            return (MidnightTheme.CELL_START, MidnightTheme.CELL_START)
        if cell.is_goal:
            return (MidnightTheme.CELL_GOAL, MidnightTheme.CELL_GOAL)
        if cell.is_medkit:
            return (MidnightTheme.CELL_MEDKIT, MidnightTheme.CELL_MEDKIT_OUTLINE)
        if cell.is_victim:
            return (MidnightTheme.CELL_VICTIM, MidnightTheme.CELL_VICTIM_OUTLINE)
        if cell.is_wall:
            return (MidnightTheme.CELL_WALL, MidnightTheme.CELL_WALL_OUTLINE)
        if cell.is_path:
            return (MidnightTheme.CELL_PATH, MidnightTheme.CELL_PATH)
        if cell.is_visited:
            return (MidnightTheme.CELL_VISITED, MidnightTheme.CELL_ROAD_OUTLINE)
        if cell.is_frontier:
            return (MidnightTheme.CELL_FRONTIER, MidnightTheme.CELL_ROAD_OUTLINE)
        if cell.terrain == TERRAIN_RUBBLE:
            return (MidnightTheme.CELL_RUBBLE, MidnightTheme.CELL_ROAD_OUTLINE)
        if cell.terrain == TERRAIN_FLOOD:
            return (MidnightTheme.CELL_FLOOD, MidnightTheme.CELL_ROAD_OUTLINE)

        if self._hover_coords == (cell.row, cell.col):
            return (MidnightTheme.CELL_HOVER, MidnightTheme.BORDER_STRONG)
        return (MidnightTheme.CELL_ROAD, MidnightTheme.CELL_ROAD_OUTLINE)

    # What it does : Repaints one cell rectangle with its current colors.
    # Inputs       : row and col of the cell.
    # Returns      : Nothing.
    # Steps        : 1) Find the cell (do nothing if outside). 2) Ask for its
    #                colors. 3) Apply them to the canvas rectangle.
    def _redraw_cell(self, row: int, col: int) -> None:
        cell = self.model.get_cell(row, col)
        if cell is None:
            return
        fill, outline = self._cell_colors(cell)
        self.canvas.itemconfigure(
            self._cell_rects[row][col], fill=fill, outline=outline
        )

    # What it does : Repaints every cell and the S/G badges.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Loop over all rows and columns calling _redraw_cell.
    #                2) Re-position the badges.
    def _redraw_all_cells(self) -> None:
        for r in range(self.model.rows):
            for c in range(self.model.cols):
                self._redraw_cell(r, c)
        self._position_endpoint_badges()

    # What it does : Refreshes the grid, sidebar numbers, mode buttons and footer.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Redraw all cells. 2) Update counts. 3) Update the mode
    #                button highlight. 4) Update the footer cursor text.
    def _refresh_all(self) -> None:
        self._redraw_all_cells()
        self._update_status_labels()
        self._update_mode_buttons()
        self._update_footer_cursor(self._hover_coords)

    # What it does : Connects mouse and keyboard events to their handler methods.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Bind canvas resize, click, drag, hover and leave events.
    #                2) Bind the mouse wheel for sidebar scrolling.
    #                3) Bind keys 1-8 to modes, M to maze, W to weighted
    #                scenario, A to AI advice, Enter to run search and C to clear.
    def _bind_events(self) -> None:
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind("<Button-1>", self._on_left_click)
        self.canvas.bind("<B1-Motion>", self._on_left_drag)
        self.canvas.bind("<Button-3>", self._on_right_press)
        self.canvas.bind("<B3-Motion>", self._on_right_press)
        self.canvas.bind("<Motion>", self._on_mouse_move)
        self.canvas.bind("<Leave>", self._on_mouse_leave)
        self.root.bind_all("<MouseWheel>", self._on_mouse_wheel)

        for key_name, mode_key in KEY_TO_MODE.items():
            self.root.bind(key_name, partial(self._on_key_set_mode, mode_key))
        self.root.bind("m", self._on_key_generate_maze)
        self.root.bind("M", self._on_key_generate_maze)
        self.root.bind("w", self._on_key_weighted_scenario)
        self.root.bind("W", self._on_key_weighted_scenario)
        self.root.bind("a", self._on_key_check_advice)
        self.root.bind("A", self._on_key_check_advice)
        self.root.bind("<Return>", self._on_key_run_search)
        self.root.bind("c", self._on_key_clear_search)
        self.root.bind("C", self._on_key_clear_search)

    # What it does : Re-fits the grid when the canvas is resized.
    # Inputs       : _event - the Tk resize event (not used).
    # Returns      : Nothing.
    # Steps        : 1) Recompute the cell size and positions.
    def _on_canvas_resize(self, _event: tk.Event) -> None:
        self._layout_canvas_geometry()

    # What it does : Keyboard shortcut handler that switches the interaction mode.
    # Inputs       : mode - the mode to switch to; _event - the key event.
    # Returns      : Nothing.
    # Steps        : 1) Call set_mode with the given mode.
    def _on_key_set_mode(self, mode: str, _event: tk.Event) -> None:
        self.set_mode(mode)

    # What it does : Keyboard shortcut handler for the Generate Maze button.
    # Inputs       : _event - the key event.
    # Returns      : Nothing.
    # Steps        : 1) Call on_generate_maze.
    def _on_key_generate_maze(self, _event: tk.Event) -> None:
        self.on_generate_maze()

    # What it does : Keyboard shortcut handler for Generate Weighted Scenario.
    # Inputs       : _event - the key event.
    # Returns      : Nothing.
    # Steps        : 1) Call on_generate_weighted_scenario.
    def _on_key_weighted_scenario(self, _event: tk.Event) -> None:
        self.on_generate_weighted_scenario()

    # What it does : Keyboard shortcut handler for Run Search (unless typing in Spinbox).
    # Inputs       : event - the key event.
    # Returns      : Nothing.
    # Steps        : 1) If focus is inside the battery spinbox, let it commit
    #                the number without triggering a search. 2) Otherwise run search.
    def _on_key_run_search(self, event: tk.Event) -> None:
        if event.widget == self.battery_spinbox:
            return
        self.on_run_search()

    # What it does : Keyboard shortcut handler for Check AI Advice.
    # Inputs       : event - the key event.
    # Returns      : Nothing.
    # Steps        : 1) Ignore if focus is inside the battery spinbox.
    #                2) Call on_check_ai_advice.
    def _on_key_check_advice(self, event: tk.Event) -> None:
        if event.widget == self.battery_spinbox:
            return
        self.on_check_ai_advice()

    # What it does : Keyboard shortcut handler for Clear Search.
    # Inputs       : _event - the key event.
    # Returns      : Nothing.
    # Steps        : 1) Call on_clear_search.
    def _on_key_clear_search(self, _event: tk.Event) -> None:
        self.on_clear_search()

    # What it does : Converts canvas pixel coordinates to a grid cell position.
    # Inputs       : x and y pixel coordinates.
    # Returns      : (row, col), or None when the pixel is outside the grid.
    # Steps        : 1) Subtract the grid offset and divide by the cell size.
    #                2) Round down to whole cells. 3) Return None if out of bounds.
    def _pixel_to_cell(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        if self._cell_size <= 0:
            return None
        col = int(math.floor((x - self._offset_x) / self._cell_size))
        row = int(math.floor((y - self._offset_y) / self._cell_size))
        if self.model.in_bounds(row, col):
            return (row, col)
        return None

    # What it does : Handles a single left click on the grid canvas.
    # Inputs       : event - the Tk mouse click event.
    # Returns      : Nothing.
    # Steps        : 1) Give focus to the canvas so typed spinbox edits commit.
    #                2) Apply the active brush with is_drag=False.
    def _on_left_click(self, event: tk.Event) -> None:
        self.canvas.focus_set()
        self._apply_left_brush(event, is_drag=False)

    # What it does : Handles dragging with the left mouse button held down.
    # Inputs       : event - the Tk mouse motion event.
    # Returns      : Nothing.
    # Steps        : 1) Apply the active brush with is_drag=True.
    def _on_left_drag(self, event: tk.Event) -> None:
        self._apply_left_brush(event, is_drag=True)

    # What it does : Applies the active brush / mode, or drops live fire during animation.
    # Inputs       : event - the Tk mouse event; is_drag - True while dragging.
    # Returns      : Nothing.
    # Steps        : 1) Convert pixel to cell. 2) If animation is running and Drop
    #                Live Fire is enabled, handle live obstacle click on non-drag.
    #                3) Otherwise apply wall, terrain, Start, Goal, Medkit or Victim.
    #                4) Redraw changed cells, update badges/legend and AI advice.
    def _apply_left_brush(self, event: tk.Event, is_drag: bool) -> None:
        coords = self._pixel_to_cell(event.x, event.y)
        if coords is None:
            return
        r, c = coords
        self._set_hover(coords)

        if self._animation_result is not None and self.var_drop_live_fire.get():
            if not is_drag:
                self._handle_live_fire_click(r, c)
            self._update_footer_cursor(coords)
            return

        previous_position: Optional[Tuple[int, int]] = None
        changed = False

        if self.active_mode == MODE_WALL:
            changed = self.model.set_wall(r, c, True)
        elif self.active_mode in MODE_TO_TERRAIN:
            changed = self.model.set_terrain_at(r, c, MODE_TO_TERRAIN[self.active_mode])
        elif self.active_mode == MODE_START:
            previous_position = self.model.start_pos
            changed = self.model.set_start(r, c)
        elif self.active_mode == MODE_GOAL:
            previous_position = self.model.goal_pos
            changed = self.model.set_goal(r, c)
        elif self.active_mode == MODE_MEDKIT:
            previous_position = self.model.medkit_pos
            if is_drag:
                changed = self.model.set_medkit(r, c)
            else:
                changed = self.model.toggle_medkit(r, c)
        elif self.active_mode == MODE_VICTIM:
            if is_drag:
                changed = self.model.add_victim(r, c)
            else:
                changed = self.model.toggle_victim(r, c)

        if changed:
            self._discard_stale_search()
            self._redraw_cell(r, c)
            if previous_position is not None:
                self._redraw_cell(previous_position[0], previous_position[1])
            self._position_endpoint_badges()
            self._update_status_labels()
            self.on_check_ai_advice()

        self._update_footer_cursor(coords)

    # What it does : Erases the clicked or dragged cell back to a plain Clear Road.
    # Inputs       : event - the Tk mouse event holding the pixel position.
    # Returns      : Nothing.
    # Steps        : 1) Convert the pixel to a cell. 2) Erase it in the model.
    #                3) If it changed, discard stale search marks, update badges,
    #                redraw it and refresh AI advice.
    def _on_right_press(self, event: tk.Event) -> None:
        coords = self._pixel_to_cell(event.x, event.y)
        if coords is None:
            return
        r, c = coords
        self._set_hover(coords)

        if self.model.erase_cell(r, c):
            self._discard_stale_search()
            self._redraw_cell(r, c)
            self._position_endpoint_badges()
            self._update_status_labels()
            self.on_check_ai_advice()
        self._update_footer_cursor(coords)

    # What it does : Tracks the mouse so the hovered cell is highlighted.
    # Inputs       : event - the Tk motion event.
    # Returns      : Nothing.
    # Steps        : 1) Convert the pixel to a cell. 2) Update the hover cell.
    #                3) Update the footer text.
    def _on_mouse_move(self, event: tk.Event) -> None:
        coords = self._pixel_to_cell(event.x, event.y)
        self._set_hover(coords)
        self._update_footer_cursor(coords)

    # What it does : Clears the hover highlight when the mouse leaves the canvas.
    # Inputs       : _event - the Tk leave event (not used).
    # Returns      : Nothing.
    # Steps        : 1) Set hover to None. 2) Update the footer text.
    def _on_mouse_leave(self, _event: tk.Event) -> None:
        self._set_hover(None)
        self._update_footer_cursor(None)

    # What it does : Moves the hover highlight from the old cell to the new one.
    # Inputs       : new_coords - (row, col) or None.
    # Returns      : Nothing.
    # Steps        : 1) Do nothing if unchanged. 2) Remember the new hover.
    #                3) Redraw the old and the new hovered cells.
    def _set_hover(self, new_coords: Optional[Tuple[int, int]]) -> None:
        if new_coords == self._hover_coords:
            return
        old_coords = self._hover_coords
        self._hover_coords = new_coords
        if old_coords is not None:
            self._redraw_cell(*old_coords)
        if new_coords is not None:
            self._redraw_cell(*new_coords)

    # What it does : Switches the active interaction mode / terrain brush.
    # Inputs       : mode - one of the MODE_* constants.
    # Returns      : Nothing.
    # Steps        : 1) Ignore unknown modes. 2) Save the mode. 3) Update the
    #                button highlight and the footer label.
    def set_mode(self, mode: str) -> None:
        if mode not in MODE_LABELS:
            return
        self.active_mode = mode
        self._update_mode_buttons()
        self.var_footer_mode.set(f"Active Mode: {MODE_LABELS[mode]}")

    # What it does : Turns the Heuristic dropdown on only when A* is selected.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Read the chosen algorithm. 2) Enable the heuristic
    #                dropdown for A*, otherwise disable it.
    def _update_heuristic_state(self) -> None:
        if self.heuristic_combo is None:
            return
        if self.var_algorithm.get() == ALGORITHM_ASTAR:
            self.heuristic_combo.configure(state="readonly")
        else:
            self.heuristic_combo.configure(state="disabled")

    # What it does : Reacts to a dropdown choice and gives keyboard focus back to the canvas.
    # Inputs       : _event - the Tk combobox event (not used).
    # Returns      : Nothing.
    # Steps        : 1) Update the heuristic dropdown state. 2) Refresh AI advice.
    #                3) Move focus to the canvas so keyboard shortcuts keep working.
    def _on_algorithm_changed(self, _event: tk.Event) -> None:
        self._update_heuristic_state()
        self.on_check_ai_advice()
        self.canvas.focus_set()

    # What it does : Updates the speed label when the slider moves.
    # Inputs       : _value - the slider value as text (not used, we read var_speed).
    # Returns      : Nothing.
    # Steps        : 1) Read the slider number. 2) Show its name (Instant ... Very Slow).
    def _on_speed_changed(self, _value: str) -> None:
        speed_level = self.var_speed.get()
        self.var_speed_label.set(f"Speed: {SPEED_NAMES[speed_level]}")

    # What it does : Returns the active battery budget, or None when set to Unlimited.
    # Inputs       : None (reads var_battery_unlimited and var_battery_budget).
    # Returns      : Float battery limit, or None if unlimited.
    # Steps        : 1) Return None if Unlimited is checked. 2) Read the numeric
    #                budget safely and clamp it to [MIN_BATTERY_BUDGET, MAX_BATTERY_BUDGET].
    def _get_effective_battery_budget(self) -> Optional[float]:
        if self.var_battery_unlimited.get():
            return None
        try:
            raw_budget = int(self.var_battery_budget.get())
        except Exception:
            raw_budget = DEFAULT_BATTERY_BUDGET
        clamped = max(MIN_BATTERY_BUDGET, min(MAX_BATTERY_BUDGET, raw_budget))
        if clamped != raw_budget:
            self.var_battery_budget.set(clamped)
        return float(clamped)

    # What it does : Enables or disables the battery slider/spinbox and updates its label.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Check if Unlimited Battery is enabled. 2) Update the label
    #                text and disable or enable the slider and spinbox accordingly.
    def _update_battery_controls_state(self) -> None:
        if self.var_battery_unlimited.get():
            self.var_battery_label.set("Battery Budget: Unlimited")
            widget_state = "disabled"
        else:
            budget = self._get_effective_battery_budget()
            self.var_battery_label.set(f"Battery Budget: {int(budget)}")
            widget_state = "normal"

        if self.battery_scale is not None:
            self.battery_scale.configure(state=widget_state)
        if self.battery_spinbox is not None:
            self.battery_spinbox.configure(state=widget_state)

    # What it does : Reacts when the Battery Budget slider moves.
    # Inputs       : _value - slider value text (unused).
    # Returns      : Nothing.
    # Steps        : 1) Delegate to _on_csp_setting_changed.
    def _on_battery_slider_changed(self, _value: str) -> None:
        self._on_csp_setting_changed()

    # What it does : Reacts when the Battery Budget spinbox arrows are clicked.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Delegate to _on_csp_setting_changed.
    def _on_battery_spinbox_changed(self) -> None:
        self._on_csp_setting_changed()

    # What it does : Commits a manually typed Battery Budget and refreshes CSP state.
    # Inputs       : _event - FocusOut or Return key event.
    # Returns      : Nothing.
    # Steps        : 1) Refresh CSP settings and return focus to canvas.
    def _on_battery_spinbox_event(self, _event: tk.Event) -> None:
        self._on_csp_setting_changed()
        self.canvas.focus_set()

    # What it does : Updates CSP controls, clears stale search marks and updates AI advice.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Update battery control label and enabled states.
    #                2) Discard any displayed search that no longer matches.
    #                3) Refresh the AI Advisor log.
    def _on_csp_setting_changed(self) -> None:
        self._update_battery_controls_state()
        self._discard_stale_search()
        self.on_check_ai_advice()

    # What it does : Loads the selected built-in test scenario and applies its settings.
    # Inputs       : None (reads var_test_case).
    # Returns      : Nothing (updates grid, sidebar controls, legend and AI advice).
    # Steps        : 1) Cancel any animation and clear search marks. 2) Load the
    #                selected scenario onto self.model via test_loader. 3) Apply
    #                recommended algorithm, optimizer, heuristic, buffer and battery
    #                settings from TestCaseConfig. 4) Refresh UI and AI advice.
    def on_load_test_case(self) -> None:
        self._clear_search_display()
        case_name = self.var_test_case.get()
        config = self.test_loader.load(self.model, case_name)

        self.var_algorithm.set(config.algorithm)
        self.var_heuristic.set(config.heuristic_name)
        self.var_optimizer.set(config.optimizer_name)
        self.var_allow_diagonal.set(config.allow_diagonal)
        self.var_safe_buffer.set(config.safe_buffer)
        self.var_battery_budget.set(config.battery_budget)
        self.var_battery_unlimited.set(config.battery_unlimited)

        self._update_heuristic_state()
        self._update_battery_controls_state()
        self._reset_metrics_panel()
        self._refresh_all()
        self.var_status_message.set(config.description)
        self.on_check_ai_advice()

    # What it does : Runs the chosen search through CSPValidator and animates the result.
    # Inputs       : None (reads search, optimizer and CSP controls).
    # Returns      : Nothing.
    # Steps        : 1) Cancel any running animation and clear old search marks.
    #                2) Read algorithm, heuristic, diagonal, optimizer, buffer and battery.
    #                3) Run CSPValidator.validate(...) for single or multi-leg routing.
    #                4) Save CSPResult, show Searching status and start animation.
    def on_run_search(self) -> None:
        self._clear_search_display()
        self._redraw_all_cells()

        algorithm = self.var_algorithm.get()
        heuristic_name = self.var_heuristic.get()
        allow_diagonal = self.var_allow_diagonal.get()
        safe_buffer = self.var_safe_buffer.get()
        battery_budget = self._get_effective_battery_budget()
        optimizer_name = self.var_optimizer.get()

        csp_result = self.csp_validator.validate(
            algorithm,
            heuristic_name=heuristic_name,
            allow_diagonal=allow_diagonal,
            max_depth=DEFAULT_IDS_MAX_DEPTH,
            battery_budget=battery_budget,
            safe_buffer=safe_buffer,
            optimizer_name=optimizer_name,
        )

        self._last_csp_result = csp_result
        self._search_marks_visible = True
        self._show_running_metrics(algorithm, heuristic_name, allow_diagonal)
        self._start_animation(csp_result.search_result, reset_mission_progress=True)

    # What it does : Evaluates the Expert System rules and writes the log box.
    # Inputs       : None.
    # Returns      : Nothing (updates the AI Advisor text widget).
    # Steps        : 1) Read current algorithm, heuristic, diagonal, buffer,
    #                battery and optimizer settings plus any active CSPResult.
    #                2) Call expert_system.evaluate(...). 3) Write formatted report.
    def on_check_ai_advice(self) -> None:
        advice = self.expert_system.evaluate(
            self.model,
            selected_algorithm=self.var_algorithm.get(),
            heuristic_name=self.var_heuristic.get(),
            allow_diagonal=self.var_allow_diagonal.get(),
            safe_buffer=self.var_safe_buffer.get(),
            battery_budget=self._get_effective_battery_budget(),
            csp_result=self._last_csp_result,
            optimizer_name=self.var_optimizer.get(),
        )
        self._set_advisor_text(advice.formatted_report)

    # What it does : Replaces the text inside the AI Advisor log widget safely.
    # Inputs       : report_text - multi-line explanation string.
    # Returns      : Nothing.
    # Steps        : 1) Do nothing if widget is not built yet. 2) Enable editing,
    #                replace all text, scroll to top and lock the widget again.
    def _set_advisor_text(self, report_text: str) -> None:
        if self.advisor_text is None:
            return
        self.advisor_text.configure(state="normal")
        self.advisor_text.delete("1.0", tk.END)
        self.advisor_text.insert("1.0", report_text)
        self.advisor_text.see("1.0")
        self.advisor_text.configure(state="disabled")

    # What it does : Removes the Medkit Depot from the grid and refreshes the UI.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Remember old medkit position. 2) Clear it in the model.
    #                3) If removed, clear stale search, redraw cell, update
    #                badges/legend and refresh AI advice.
    def on_clear_medkit(self) -> None:
        old_pos = self.model.medkit_pos
        if self.model.clear_medkit():
            self._discard_stale_search()
            if old_pos is not None:
                self._redraw_cell(old_pos[0], old_pos[1])
            self._position_endpoint_badges()
            self._update_status_labels()
            self.on_check_ai_advice()

    # What it does : Removes all Victim markers from the grid and refreshes the UI.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Remember existing victim coordinates. 2) Clear them in model.
    #                3) Redraw old cells, update badges/legend and refresh AI advice.
    def on_clear_victims(self) -> None:
        old_victims = list(self.model.victim_positions)
        if self.model.clear_victims():
            self._discard_stale_search()
            for vr, vc in old_victims:
                self._redraw_cell(vr, vc)
            self._position_endpoint_badges()
            self._update_status_labels()
            self.on_check_ai_advice()

    # What it does : Removes the search drawing but keeps walls, terrain, endpoints and Medkit.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel any animation. 2) Clear marks, reset metrics
    #                and refresh AI advice. 3) Redraw all cells.
    def on_clear_search(self) -> None:
        self._clear_search_display()
        self._redraw_all_cells()
        self.on_check_ai_advice()

    # What it does : Generates a maze, replacing walls and terrain.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel any animation and clear search marks.
    #                2) Ask the maze generator to carve a maze. 3) Refresh UI and advice.
    def on_generate_maze(self) -> None:
        self._clear_search_display()
        self.maze_generator.generate_recursive_backtracking(self.model)
        self._refresh_all()
        self.on_check_ai_advice()

    # What it does : Scatters rubble / flood terrain (and a flood barrier) for quick tests.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel any animation and clear search marks.
    #                2) Ask the scenario generator to paint terrain. 3) Refresh UI and advice.
    def on_generate_weighted_scenario(self) -> None:
        self._clear_search_display()
        self.scenario_generator.generate(self.model)
        self._refresh_all()
        self.on_check_ai_advice()

    # What it does : Removes all walls but keeps terrain, Start, Goal and Medkit.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel any animation and clear search marks.
    #                2) Clear walls in the model. 3) Refresh UI and advice.
    def on_clear_walls(self) -> None:
        self._clear_search_display()
        self.model.clear_walls()
        self._refresh_all()
        self.on_check_ai_advice()

    # What it does : Resets everything: walls, terrain, Medkit, search and endpoints.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel any animation and clear search marks.
    #                2) Fully reset the model. 3) Return to wall mode, refresh
    #                the grid and update AI advice.
    def on_full_reset(self) -> None:
        self._clear_search_display()
        self.model.full_reset()
        self.set_mode(MODE_WALL)
        self._refresh_all()
        self.on_check_ai_advice()

    # What it does : Stops the window safely, cancelling any pending animation tick.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel the animation. 2) Destroy the window.
    def _on_close(self) -> None:
        self._cancel_animation()
        self.root.destroy()

    # What it does : Stops any scheduled animation or dynamic re-route timers.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel animation_job and reroute_job if scheduled.
    #                2) Forget active animation result and hide moving agent marker.
    def _cancel_animation(self) -> None:
        if self._animation_job is not None:
            self.canvas.after_cancel(self._animation_job)
            self._animation_job = None
        if self._reroute_job is not None:
            self.canvas.after_cancel(self._reroute_job)
            self._reroute_job = None
        self._animation_result = None
        self._active_agent_pos = None
        self._position_agent_badge()

    # What it does : Cancels animation, wipes search marks from the model and
    #                resets the metrics panel (it does not redraw the canvas).
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel the animation. 2) Reset mission progress fields.
    #                3) Reset search state on all cells and reset metrics.
    def _clear_search_display(self) -> None:
        self._cancel_animation()
        self._last_csp_result = None
        self._traversed_prefix = []
        self._traversed_cost = 0.0
        self._mission_medkit_done = False
        self._mission_victims_done = set()
        self.model.reset_search_state()
        self._reset_metrics_panel()
        self._search_marks_visible = False

    # What it does : Throws away a search drawing that no longer matches the grid
    #                (called after the user edits the grid).
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Do nothing if no search is shown. 2) Otherwise clear the
    #                search display and redraw every cell.
    def _discard_stale_search(self) -> None:
        if not self._search_marks_visible:
            return
        self._clear_search_display()
        self._redraw_all_cells()

    # What it does : Drops a live fire obstacle during active animation and triggers
    #                real-time re-routing if the remaining path is blocked.
    # Inputs       : row and col clicked during animation.
    # Returns      : Nothing.
    # Steps        : 1) Ignore clicks on the agent's current cell or protected markers.
    #                2) Place a wall/fire cell at (row, col) and redraw it.
    #                3) If (row, col) sits on the remaining path, pause animation,
    #                log the dynamic alert in AI Advisor, and schedule re-routing.
    def _handle_live_fire_click(self, row: int, col: int) -> None:
        result = self._animation_result
        if result is None:
            return
        if (row, col) == self._active_agent_pos:
            return
        if not self.model.set_wall(row, col, True):
            return

        self._redraw_cell(row, col)
        self._update_status_labels()

        remaining_path = result.path[self._animation_path_index :]
        if (row, col) not in remaining_path:
            return

        current_pos = (
            self._active_agent_pos
            if self._active_agent_pos is not None
            else self.model.start_pos
        )
        if self._animation_job is not None:
            self.canvas.after_cancel(self._animation_job)
            self._animation_job = None
        if self._reroute_job is not None:
            self.canvas.after_cancel(self._reroute_job)
            self._reroute_job = None
        self._animation_result = None

        self._set_status_text("Re-routing...", MidnightTheme.STATUS_WARN)
        self.var_status_message.set(
            f"Dynamic obstacle detected — re-routing from {current_pos}"
        )
        self._set_advisor_text(
            f"[ALERT] Dynamic obstacle detected — re-routing from {current_pos}...\n"
            f"Blocked cell: ({row}, {col}). Computing alternate rescue route..."
        )
        self._reroute_job = self.canvas.after(
            220, partial(self._execute_dynamic_reroute, current_pos)
        )

    # What it does : Computes an alternate route from current_pos after live fire drops.
    # Inputs       : current_pos - (row, col) where the rescue agent paused.
    # Returns      : Nothing.
    # Steps        : 1) Clear old visited/frontier marks while keeping the already-driven
    #                prefix highlighted. 2) Build remaining Medkit and Victim targets.
    #                3) Call csp_validator.reroute_from_position(...). 4) Refresh AI
    #                Advisor log and animate the alternate route (or report blockage).
    def _execute_dynamic_reroute(self, current_pos: Tuple[int, int]) -> None:
        self._reroute_job = None
        self.model.reset_search_state()
        for pr, pc in self._traversed_prefix:
            self.model.grid[pr][pc].is_path = True
        self._redraw_all_cells()

        remaining_medkit = (
            None if self._mission_medkit_done else self.model.medkit_pos
        )
        remaining_victims: List[Tuple[int, int]] = []
        for victim_pos in self.model.victim_positions:
            if victim_pos not in self._mission_victims_done:
                remaining_victims.append(victim_pos)

        rerouted = self.csp_validator.reroute_from_position(
            current_pos=current_pos,
            already_spent_cost=self._traversed_cost,
            remaining_medkit=remaining_medkit,
            remaining_victims=remaining_victims,
            algorithm=self.var_algorithm.get(),
            heuristic_name=self.var_heuristic.get(),
            allow_diagonal=self.var_allow_diagonal.get(),
            max_depth=DEFAULT_IDS_MAX_DEPTH,
            battery_budget=self._get_effective_battery_budget(),
            safe_buffer=self.var_safe_buffer.get(),
            optimizer_name=self.var_optimizer.get(),
        )
        self._last_csp_result = rerouted
        self.on_check_ai_advice()
        self._start_animation(rerouted.search_result, reset_mission_progress=False)

    # What it does : Starts animating a search result on the canvas.
    # Inputs       : result - the SearchResult to display; reset_mission_progress -
    #                True on fresh runs, False when continuing after dynamic re-route.
    # Returns      : Nothing.
    # Steps        : 1) Reset traversed prefix/targets if reset_mission_progress is True.
    #                2) Remember result and reset animation counters.
    #                3) Draw immediately if Instant speed, else schedule canvas.after.
    def _start_animation(
        self, result: SearchResult, reset_mission_progress: bool = True
    ) -> None:
        if reset_mission_progress:
            self._traversed_prefix = []
            self._traversed_cost = 0.0
            self._mission_medkit_done = False
            self._mission_victims_done = set()
            self._active_agent_pos = None

        self._animation_result = result
        self._animation_visited_index = 0
        self._animation_path_index = 0

        delay_ms, _cells_per_tick = SPEED_SETTINGS[self.var_speed.get()]
        if delay_ms == 0:
            self._draw_result_instantly(result)
            return
        self._animation_job = self.canvas.after(delay_ms, self._animation_tick)

    # What it does : One animation step: reveals explored cells, then advances agent along path.
    # Inputs       : None (reads the animation counters and the speed slider).
    # Returns      : Nothing.
    # Steps        : 1) Read speed delay and batch size. 2) Reveal explored cells
    #                while visited_order remains. 3) Advance one path step at a
    #                time, updating traversed prefix, cost, Medkit/Victim progress
    #                and the moving agent marker. 4) Finish when complete.
    def _animation_tick(self) -> None:
        self._animation_job = None
        result = self._animation_result
        if result is None:
            return

        delay_ms, cells_per_tick = SPEED_SETTINGS[self.var_speed.get()]
        if delay_ms == 0:
            self._draw_result_instantly(result)
            return

        next_delay_ms = delay_ms
        if self._animation_visited_index < len(result.visited_order):
            revealed_count = 0
            while (
                revealed_count < cells_per_tick
                and self._animation_visited_index < len(result.visited_order)
            ):
                self._reveal_visited_step(result, self._animation_visited_index)
                self._animation_visited_index += 1
                revealed_count += 1
            self.var_metric_nodes.set(str(self._animation_visited_index))
        elif self._animation_path_index < len(result.path):
            path_row, path_col = result.path[self._animation_path_index]
            self._record_agent_step((path_row, path_col))
            self.model.grid[path_row][path_col].is_path = True
            self._redraw_cell(path_row, path_col)
            self._active_agent_pos = (path_row, path_col)
            self._position_agent_badge()
            self._animation_path_index += 1
            next_delay_ms = max(delay_ms, min(140, delay_ms * 3))
        else:
            self._finish_animation(result)
            return

        self._animation_job = self.canvas.after(next_delay_ms, self._animation_tick)

    # What it does : Records one cell stepped onto by the animating agent for live re-routing.
    # Inputs       : pos - (row, col) just entered by the rescue agent.
    # Returns      : Nothing.
    # Steps        : 1) Append pos to _traversed_prefix if not a duplicate repeat,
    #                and add the step's terrain (and diagonal) cost to _traversed_cost.
    #                2) Mark Medkit or any Victim reached at pos as completed.
    def _record_agent_step(self, pos: Tuple[int, int]) -> None:
        if not self._traversed_prefix:
            self._traversed_prefix.append(pos)
        elif self._traversed_prefix[-1] != pos:
            prev_row, prev_col = self._traversed_prefix[-1]
            curr_row, curr_col = pos
            step_cost = float(self.model.grid[curr_row][curr_col].cost)
            if prev_row != curr_row and prev_col != curr_col:
                step_cost = step_cost * DIAGONAL_COST_FACTOR
            self._traversed_cost += step_cost
            self._traversed_prefix.append(pos)

        if self.model.medkit_pos == pos:
            self._mission_medkit_done = True
        if pos in self.model.victim_positions:
            self._mission_victims_done.add(pos)

    # What it does : Marks one explored cell and the frontier cells it created.
    # Inputs       : result - the SearchResult, and step_index - which explored step.
    # Returns      : Nothing.
    # Steps        : 1) Mark the explored cell visited (and no longer frontier).
    #                2) Mark every cell added to the frontier at this step.
    #                3) Redraw those cells.
    def _reveal_visited_step(self, result: SearchResult, step_index: int) -> None:
        visited_row, visited_col = result.visited_order[step_index]
        visited_cell = self.model.grid[visited_row][visited_col]
        visited_cell.is_frontier = False
        visited_cell.is_visited = True
        self._redraw_cell(visited_row, visited_col)

        for frontier_row, frontier_col in result.frontier_added_per_step[step_index]:
            frontier_cell = self.model.grid[frontier_row][frontier_col]
            if not frontier_cell.is_visited:
                frontier_cell.is_frontier = True
                self._redraw_cell(frontier_row, frontier_col)

    # What it does : Draws the whole search result at once (Instant speed).
    # Inputs       : result - the SearchResult to display.
    # Returns      : Nothing.
    # Steps        : 1) Reveal every explored step in the model without redrawing.
    #                2) Mark every path cell. 3) Redraw the whole grid once.
    #                4) Finish and show the final metrics.
    def _draw_result_instantly(self, result: SearchResult) -> None:
        for step_index in range(len(result.visited_order)):
            visited_row, visited_col = result.visited_order[step_index]
            visited_cell = self.model.grid[visited_row][visited_col]
            visited_cell.is_frontier = False
            visited_cell.is_visited = True
            for frontier_row, frontier_col in result.frontier_added_per_step[
                step_index
            ]:
                frontier_cell = self.model.grid[frontier_row][frontier_col]
                if not frontier_cell.is_visited:
                    frontier_cell.is_frontier = True

        for path_row, path_col in result.path:
            self._record_agent_step((path_row, path_col))
            self.model.grid[path_row][path_col].is_path = True

        self._redraw_all_cells()
        self._finish_animation(result)

    # What it does : Ends the animation, hides the agent marker, shows metrics and refreshes advice.
    # Inputs       : result - the finished SearchResult.
    # Returns      : Nothing.
    # Steps        : 1) Forget animation state and hide the moving agent marker.
    #                2) Fill the metrics panel including CSP Status and Remaining Battery.
    #                3) Automatically run the Expert System to update the AI Advisor log.
    def _finish_animation(self, result: SearchResult) -> None:
        self._animation_job = None
        self._animation_result = None
        self._active_agent_pos = None
        self._position_agent_badge()
        self._show_final_metrics(result, self._last_csp_result)
        self.on_check_ai_advice()

    # What it does : Builds a readable name such as "A* (Manhattan, 8-way)".
    # Inputs       : algorithm, heuristic_name and allow_diagonal.
    # Returns      : The text to show as the Active Algorithm.
    # Steps        : 1) Start with the algorithm name. 2) Add the heuristic for
    #                A*. 3) Add "8-way" or "4-way" movement.
    def _describe_algorithm(
        self, algorithm: str, heuristic_name: str, allow_diagonal: bool
    ) -> str:
        movement_text = "8-way" if allow_diagonal else "4-way"
        if algorithm == ALGORITHM_ASTAR:
            return f"{algorithm} ({heuristic_name}, {movement_text})"
        return f"{algorithm} ({movement_text})"

    # What it does : Formats a cost number: whole numbers without decimals.
    # Inputs       : cost - a float.
    # Returns      : A string such as "24" or "26.97".
    # Steps        : 1) If the cost is a whole number, show it as an integer.
    #                2) Otherwise show two decimals.
    def _format_cost(self, cost: float) -> str:
        if abs(cost - round(cost)) < 0.000001:
            return str(int(round(cost)))
        return f"{cost:.2f}"

    # What it does : Sets the status text and its color in the metrics panel.
    # Inputs       : status_text and color.
    # Returns      : Nothing.
    # Steps        : 1) Set the text variable. 2) Recolor the status label.
    def _set_status_text(self, status_text: str, color: str) -> None:
        self.var_metric_status.set(status_text)
        if self.metric_status_label is not None:
            self.metric_status_label.configure(fg=color)

    # What it does : Sets the CSP Status text and color in the metrics panel.
    # Inputs       : csp_text ("PASS", "FAIL", or "Idle") and color.
    # Returns      : Nothing.
    # Steps        : 1) Set var_metric_csp. 2) Recolor metric_csp_label.
    def _set_csp_text(self, csp_text: str, color: str) -> None:
        self.var_metric_csp.set(csp_text)
        if self.metric_csp_label is not None:
            self.metric_csp_label.configure(fg=color)

    # What it does : Puts the metrics panel into its empty "Idle" state.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Set metrics to "--", Status and CSP Status to Idle.
    #                2) Set Remaining Battery to current budget or Unlimited.
    #                3) Set the short status message.
    def _reset_metrics_panel(self) -> None:
        self.var_metric_algorithm.set("--")
        self._set_status_text("Idle", MidnightTheme.TEXT_MUTED)
        self._set_csp_text("Idle", MidnightTheme.TEXT_MUTED)
        budget = self._get_effective_battery_budget()
        if budget is None:
            self.var_metric_battery.set("Unlimited")
        else:
            self.var_metric_battery.set(self._format_cost(budget))
        self.var_metric_nodes.set("--")
        self.var_metric_cost.set("--")
        self.var_metric_length.set("--")
        self.var_metric_time.set("--")
        self.var_metric_frontier.set("--")
        self.var_status_message.set("Pick an algorithm and press Run Search.")

    # What it does : Shows a "Searching..." state while the animation runs.
    # Inputs       : algorithm, heuristic_name and allow_diagonal.
    # Returns      : Nothing.
    # Steps        : 1) Show the active algorithm name. 2) Show Searching status
    #                and Checking CSP status. 3) Start Nodes Explored at 0.
    def _show_running_metrics(
        self, algorithm: str, heuristic_name: str, allow_diagonal: bool
    ) -> None:
        self.var_metric_algorithm.set(
            self._describe_algorithm(algorithm, heuristic_name, allow_diagonal)
        )
        self._set_status_text("Searching...", MidnightTheme.ACCENT_CYAN)
        self._set_csp_text("Checking...", MidnightTheme.ACCENT_CYAN)
        self.var_metric_battery.set("--")
        self.var_metric_nodes.set("0")
        self.var_metric_cost.set("--")
        self.var_metric_length.set("--")
        self.var_metric_time.set("--")
        self.var_metric_frontier.set("--")
        self.var_status_message.set("Animating the search...")

    # What it does : Fills the metrics panel with the final search and CSP numbers.
    # Inputs       : result - finished SearchResult; csp_result - optional CSPResult.
    # Returns      : Nothing.
    # Steps        : 1) Color and set Search Status. 2) Show nodes explored, time
    #                and peak frontier. 3) Show cost and length when path found.
    #                4) Show CSP Status (PASS / FAIL) and Remaining Battery.
    def _show_final_metrics(
        self, result: SearchResult, csp_result: Optional[CSPResult] = None
    ) -> None:
        if result.status == STATUS_FOUND:
            status_color = MidnightTheme.STATUS_GOOD
        elif result.status == STATUS_CUTOFF:
            status_color = MidnightTheme.STATUS_WARN
        else:
            status_color = MidnightTheme.STATUS_BAD
        self._set_status_text(result.status, status_color)

        self.var_metric_nodes.set(str(result.nodes_explored))
        self.var_metric_time.set(f"{result.runtime_ms:.3f} ms")
        self.var_metric_frontier.set(str(result.peak_frontier_size))

        if result.found:
            if csp_result is not None:
                self.var_metric_cost.set(self._format_cost(csp_result.required_cost))
            else:
                self.var_metric_cost.set(self._format_cost(result.total_cost))
            if len(self._traversed_prefix) > 1 and (
                csp_result is not None and csp_result.dynamic_hazard_active
            ):
                total_steps = max(0, len(self._traversed_prefix) - 1)
            else:
                total_steps = result.path_length
            self.var_metric_length.set(str(total_steps))
        else:
            self.var_metric_cost.set("--")
            self.var_metric_length.set("--")

        if csp_result is not None:
            if csp_result.is_valid:
                self._set_csp_text(CSP_STATUS_PASS, MidnightTheme.STATUS_GOOD)
            else:
                self._set_csp_text(CSP_STATUS_FAIL, MidnightTheme.STATUS_BAD)

            if csp_result.battery_unlimited:
                self.var_metric_battery.set("Unlimited")
            elif result.found:
                rem = csp_result.remaining_battery
                if rem < -1e-9:
                    shortage = -rem
                    self.var_metric_battery.set(
                        f"-{self._format_cost(shortage)} (Short)"
                    )
                else:
                    self.var_metric_battery.set(
                        f"{self._format_cost(rem)} / {self._format_cost(csp_result.battery_budget)}"
                    )
            else:
                self.var_metric_battery.set(
                    self._format_cost(csp_result.battery_budget)
                )

            self.var_status_message.set(csp_result.summary)
        else:
            self.var_status_message.set(result.status_message)

    # What it does : Highlights the active mode button and dims the others.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Define an active color per mode. 2) For each button use
    #                its active color if it is the current mode, else the dim color.
    def _update_mode_buttons(self) -> None:
        active_colors = {
            MODE_WALL: MidnightTheme.ACCENT_PRIMARY,
            MODE_START: MidnightTheme.CELL_START,
            MODE_GOAL: MidnightTheme.CELL_GOAL,
            MODE_MEDKIT: MidnightTheme.CELL_MEDKIT,
            MODE_VICTIM: MidnightTheme.CELL_VICTIM,
            MODE_ROAD: MidnightTheme.BORDER_STRONG,
            MODE_RUBBLE: MidnightTheme.CELL_RUBBLE,
            MODE_FLOOD: MidnightTheme.CELL_FLOOD,
        }
        for mode_key, btn in self._mode_buttons.items():
            if mode_key == self.active_mode:
                bg = active_colors[mode_key]
                fg = MidnightTheme.TEXT_PRIMARY
                btn.configure(bg=bg, fg=fg, activebackground=bg, activeforeground=fg)
            else:
                btn.configure(
                    bg=MidnightTheme.BG_CARD_INNER,
                    fg=MidnightTheme.TEXT_SECONDARY,
                    activebackground=MidnightTheme.BTN_SECONDARY_HOVER,
                    activeforeground=MidnightTheme.TEXT_PRIMARY,
                )

    # What it does : Refreshes the legend numbers (positions and cell counts).
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Read Start, Goal, Medkit and Victim counts. 2) Count walls
    #                and each terrain. 3) Store them in the legend variables.
    def _update_status_labels(self) -> None:
        sr, sc = self.model.start_pos
        gr, gc = self.model.goal_pos
        walls = self.model.count_walls()
        total = self.model.rows * self.model.cols
        density_pct = (walls / total) * 100.0

        self.var_start_pos.set(f"({sr}, {sc})")
        self.var_goal_pos.set(f"({gr}, {gc})")
        if self.model.medkit_pos is not None:
            mr, mc = self.model.medkit_pos
            self.var_medkit_pos.set(f"({mr}, {mc})")
        else:
            self.var_medkit_pos.set("None")
        self.var_victim_stats.set(
            f"{len(self.model.victim_positions)} / {MAX_VICTIMS}"
        )
        self.var_wall_stats.set(f"{walls} ({density_pct:.1f}%)")
        self.var_road_stats.set(f"{self.model.count_terrain(TERRAIN_ROAD)} cells")
        self.var_rubble_stats.set(
            f"{self.model.count_terrain(TERRAIN_RUBBLE)} cells"
        )
        self.var_flood_stats.set(f"{self.model.count_terrain(TERRAIN_FLOOD)} cells")

    # What it does : Updates the footer with the cell under the mouse.
    # Inputs       : coords - (row, col) or None when the mouse is outside the grid.
    # Returns      : Nothing.
    # Steps        : 1) If no cell, show "Outside Grid". 2) Otherwise describe the
    #                cell (Start, Goal, Medkit, Victim, Wall, or terrain with cost).
    #                3) Put the text in the footer variable.
    def _update_footer_cursor(self, coords: Optional[Tuple[int, int]]) -> None:
        if coords is None:
            self.var_footer_cursor.set(
                "Cursor: Row --, Col --  |  Cell: Outside Grid"
            )
            return

        r, c = coords
        cell = self.model.get_cell(r, c)
        if cell is None:
            return

        if cell.is_start:
            cell_desc = "Start (Ambulance / Rescue)"
        elif cell.is_goal:
            cell_desc = "Goal (Hospital)"
        elif cell.is_medkit:
            cell_desc = (
                f"Medkit Depot (Pickup, {TERRAIN_LABELS[cell.terrain]} Cost: {cell.cost})"
            )
        elif cell.is_victim:
            victim_num = self.model.victim_positions.index((r, c)) + 1
            cell_desc = (
                f"Victim V{victim_num} ({TERRAIN_LABELS[cell.terrain]} Cost: {cell.cost})"
            )
        elif cell.is_wall:
            cell_desc = "Fire / Collapsed Wall (Blocked)"
        else:
            cell_desc = f"{TERRAIN_LABELS[cell.terrain]} (Cost: {cell.cost})"

        self.var_footer_cursor.set(
            f"Cursor: Row {r:02d}, Col {c:02d}  |  Cell: {cell_desc}"
        )
