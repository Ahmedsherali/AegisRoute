package com.visualizer.models;

import java.util.Objects;

/**
 * Represents a single cell/node in the grid.
 * Stores state, weights, and algorithm-specific calculations.
 */
public class Node {
    private final int row;
    private final int col;
    
    // State flags
    private boolean isWall = false;
    private boolean isVisited = false;
    private boolean isPath = false;
    private boolean isStart = false;
    private boolean isEnd = false;
    private int weight = 1; // Default weight for weighted algorithms

    // Algorithm calculation values
    private double gScore = Double.POSITIVE_INFINITY; // Distance from start
    private double hScore = 0; // Heuristic (distance to end)
    private Node parent = null;

    public Node(int row, int col) {
        this.row = row;
        this.col = col;
    }

    // Getters and Setters
    public int getRow() { return row; }
    public int getCol() { return col; }
    
    public boolean isWall() { return isWall; }
    public void setWall(boolean wall) { isWall = wall; }
    
    public boolean isVisited() { return isVisited; }
    public void setVisited(boolean visited) { isVisited = visited; }
    
    public boolean isPath() { return isPath; }
    public void setPath(boolean path) { isPath = path; }
    
    public boolean isStart() { return isStart; }
    public void setStart(boolean start) { isStart = start; }
    
    public boolean isEnd() { return isEnd; }
    public void setEnd(boolean end) { isEnd = end; }

    public int getWeight() { return weight; }
    public void setWeight(int weight) { this.weight = weight; }

    public double getGScore() { return gScore; }
    public void setGScore(double gScore) { this.gScore = gScore; }

    public double getHScore() { return hScore; }
    public void setHScore(double hScore) { this.hScore = hScore; }

    public double getFScore() { return gScore + hScore; }

    public Node getParent() { return parent; }
    public void setParent(Node parent) { this.parent = parent; }

    public void reset() {
        isVisited = false;
        isPath = false;
        gScore = Double.POSITIVE_INFINITY;
        hScore = 0;
        parent = null;
    }

    public void fullReset() {
        reset();
        isWall = false;
        isStart = false;
        isEnd = false;
        weight = 1;
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (o == null || getClass() != o.getClass()) return false;
        Node node = (Node) o;
        return row == node.row && col == node.col;
    }

    @Override
    public int hashCode() {
        return Objects.hash(row, col);
    }
}
