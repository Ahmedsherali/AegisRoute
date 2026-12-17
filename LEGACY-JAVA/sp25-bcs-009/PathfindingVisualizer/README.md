# Pathfinding Visualizer (Java + JavaFX)

A professional, university-level Data Structures & Algorithms project demonstrating various pathfinding techniques on a dynamic grid.

## 🚀 Features

- **Algorithm Implementations**:
  - **A* Search**: Guaranteed shortest path using Manhattan Distance heuristic.
  - **Dijkstra's Algorithm**: Weighted search for optimal paths without heuristics.
  - **BFS (Breadth-First Search)**: Optimal for unweighted graphs, exploring level by level.
  - **DFS (Depth-First Search)**: Explores depth first, may produce sub-optimal paths.
- **Maze Generation**: Recursive backtracking algorithm to create complex wall patterns.
- **Modern UI**: Dark-themed "Midnight" interface with smooth animations and statistics.
- **Interactive Grid**: Place/remove walls with mouse dragging.

## 🛠️ Tech Stack

- **Language**: Java 17+
- **Framework**: JavaFX (MVC Pattern)
- **Build Tool**: Maven

## 📂 Project Structure

```text
src/main/java/
├── app/             # Application Entry Point
├── algorithms/      # DSA Logic (Manual Implementations)
├── models/          # Data Entities (Node, Result)
├── controllers/     # UI Control Logic
└── utils/           # Constants and Styles
```

## 🏃 How to Run

1.  **Prerequisites**:
    -   Java 17 or higher installed.
    -   Maven installed.

2.  **Compile and Run**:
    ```bash
    mvn clean javafx:run
    ```

3.  **Controls**:
    -   **Left Click + Drag**: Place Walls
    -   **Right Click + Drag**: Remove Walls
    -   **Visualize!**: Run the selected algorithm
    -   **Generate Maze**: Create a random maze

## 🧠 Algorithm Explanations

### 1. A* Search
- **Data Structure**: `PriorityQueue` (Min-Heap), `HashSet`, `HashMap`.
- **Strategy**: Uses `fScore = gScore + hScore`. It is an "informed" search that prioritizes nodes closer to the destination.

### 2. Dijkstra
- **Data Structure**: `PriorityQueue`.
- **Strategy**: A specialized version of A* where `hScore = 0`. It expands in all directions equally.

### 3. BFS
- **Data Structure**: `Queue` (FIFO).
- **Strategy**: Explores all neighbors at the current depth before moving deeper. Guarantees shortest path in unweighted grids.

### 4. DFS
- **Data Structure**: `Stack` (LIFO).
- **Strategy**: Explores as far as possible along each branch before backtracking.

---
Developed as a high-quality DSA learning tool.
