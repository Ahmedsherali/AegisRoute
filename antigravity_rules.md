# Antigravity Rules — AegisRoute AI (CSC262 Final AI Lab Project)

> **MANDATORY:** Read and strictly follow this file before planning, writing, editing, or committing any code or documentation in this workspace.

## 1. Project Identity & Course Compliance
- **Project Title:** AegisRoute AI — Intelligent Disaster Rescue & Autonomous Emergency Navigation System
- **Course:** CSC262 – Artificial Intelligence Lab (COMSATS University Islamabad, Lahore Campus)
- **Group Identification (must appear inside BOTH `.py` header docstring and `.docx` report):**
  - Group Leader: `[Leader Name]` | `SP25-BCS-009`
  - Member 2: `[Name | Reg No]` (remove if solo/pair)
  - Member 3: `[Name | Reg No]` (remove if solo/pair)
- **Mandatory Final Submission (EXACTLY 2 files):**
  1. `SP25-BCS-009.py` — single, self-contained, executable Python implementation.
  2. `SP25-BCS-009.docx` — technical report (also serves as Class Assignment 4).
- **Strict Rule:** Do NOT modify anything inside `legacy-java/` (it is read-only reference from the old DSA JavaFX project).

## 2. Technical Constraints
- **Language & GUI:** Python 3 using built-in **`tkinter` only** (zero external `pip` dependencies so it runs smoothly during live viva).
- **Single-File Architecture:** Keep ALL runnable Python code inside `SP25-BCS-009.py`, organized into clean, well-commented classes/sections (Data Models, Search Algorithms, Optimization, CSP Validator, Rule-Based Expert System, Test Scenarios, Tkinter UI).
- **No Unnecessary Files:** Do not split code into multiple `.py` modules.
- **Symbolic AI First:** Do not replace core AI logic with ML. Keep every algorithm transparent, traceable, and easy to explain during viva.
- **Visual Theme:** Dark "Midnight" theme inspired by the legacy JavaFX project (`legacy-java/src/main/resources/styles/main.css`), responsive canvas, crisp legend, and clear controls.

## 3. Core Architecture (4 Integrated AI Modules)
1. **Multi-Terrain Search Engine:**
  - Terrain costs: Clear Road (`1`), Rubble/Traffic (`4`), Flood (`8`), Fire/Collapsed Wall (`blocked`).
  - Algorithms: `BFS`, `DFS`, `IDS` (Iterative Deepening Search), `UCS` (Uniform Cost Search), and `A*` (selectable **Manhattan** vs **Euclidean** heuristic + diagonal toggle).
2. **Optimization Layer (Multi-Victim Mode):**
  - **Genetic Algorithm (GA):** Optimize visit sequence of multiple victims (chromosome = stop order, fitness = `1 / total_A*_cost`, tournament selection, Order Crossover, swap mutation).
  - **Hill Climbing (optional comparison):** Show how local search can get stuck in local optima vs GA.
3. **Constraint Satisfaction Problem (CSP) Layer:**
  - Mandatory **Medkit Depot** pickup before reaching the final **Hospital/Goal** (`Start -> Medkit -> Victims -> Hospital`).
  - **Battery/Fuel Budget** constraint (total path cost <= battery limit).
  - **Hazard Exclusion** (hard-block active Fire/collapsed cells).
  - Return structured **CSP Violation Reports** when constraints cannot be satisfied.
4. **Rule-Based Expert System (Forward Chaining):**
  - Extract live grid facts (`has_weighted_terrain`, `obstacle_density`, `num_victims`, `battery_tight`, `allow_diagonal`, `dynamic_hazard_active`).
  - Fire clear IF-THEN rules to recommend the best algorithm and explain *why* a route was chosen, re-routed, or failed.

## 4. Required Evaluation, Metrics & Test Cases
- **Live Metrics Panel:** Nodes Explored, Path Cost, Path Length, Runtime (ms), Peak Frontier Size, Remaining Battery, Active Algorithm.
- **5 Built-in Test Cases (1-click dropdown):**
  1. `Easy Corridor` (unweighted sanity test)
  2. `Weighted Flood Trap` (shows BFS vs UCS/A* cost difference)
  3. `Multi-Victim Rescue` (triggers GA + A*)
  4. `Blocked Target` (unreachable failure case)
  5. `Low-Battery Failure` (CSP constraint failure case)
- **Dynamic Live Rerouting:** Allow injecting Fire/obstacle during simulation to trigger real-time A* re-planning.

## 5. Development Phases (Strictly Sequential)
- **Phase 1:** Port `legacy-java/` core grid + Midnight dark UI + Maze Generator (Recursive Backtracking) into `SP25-BCS-009.py`.
- **Phase 2:** Add weighted terrains + BFS, DFS, IDS, UCS, A* (Manhattan/Euclidean + diagonal toggle) + live metrics panel.
- **Phase 3:** Add CSP layer (Battery budget, mandatory Medkit pickup, hazard exclusion) + Rule-Based Expert System & explanation log panel.
- **Phase 4:** Add Multi-Victim Genetic Algorithm (with optional Hill Climbing comparison) + 5 built-in Test Cases + Dynamic obstacle re-routing.
- **Phase 5:** Verify all 5 test cases, collect real metrics/screenshots, and prepare `SP25-BCS-009.docx` with all 11 mandatory sections from the CSC262 PDF.

## 6. Verification & Git Workflow (After Every Phase)
1. Run `python -m py_compile SP25-BCS-009.py` and launch `python SP25-BCS-009.py` to confirm zero runtime errors.
2. Never leave stubbed/`TODO` features in a completed phase.
3. Give a brief summary of what was implemented, key design choices, and any viva notes (complexity/edge cases).
4. Once verification passes with zero errors, automatically run `git add SP25-BCS-009.py`, commit with a clear conventional message (`feat(phase-X): ...`), and run `git push origin main`.
