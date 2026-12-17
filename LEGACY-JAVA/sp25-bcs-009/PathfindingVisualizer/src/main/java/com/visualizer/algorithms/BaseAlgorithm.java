package com.visualizer.algorithms;

import com.visualizer.models.Node;
import java.util.*;

public abstract class BaseAlgorithm {
    
    protected List<Node> reconstructPath(Node endNode) {
        List<Node> path = new ArrayList<>();
        Node current = endNode;
        while (current != null) {
            path.add(0, current);
            current = current.getParent();
        }
        return path;
    }

    protected List<Node> getNeighbors(Node node, Node[][] grid, boolean allowDiagonal) {
        List<Node> neighbors = new ArrayList<>();
        int rows = grid.length;
        int cols = grid[0].length;
        int r = node.getRow();
        int c = node.getCol();

        // Cardinal directions
        int[][] dirs = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
        for (int[] dir : dirs) {
            int nr = r + dir[0];
            int nc = c + dir[1];
            if (isValid(nr, nc, rows, cols) && !grid[nr][nc].isWall()) {
                neighbors.add(grid[nr][nc]);
            }
        }

        if (allowDiagonal) {
            int[][] diagDirs = {{-1, -1}, {-1, 1}, {1, -1}, {1, 1}};
            for (int[] dir : diagDirs) {
                int nr = r + dir[0];
                int nc = c + dir[1];
                if (isValid(nr, nc, rows, cols) && !grid[nr][nc].isWall()) {
                    neighbors.add(grid[nr][nc]);
                }
            }
        }
        return neighbors;
    }

    private boolean isValid(int r, int c, int rows, int cols) {
        return r >= 0 && r < rows && c >= 0 && c < cols;
    }

    protected double manhattanDistance(Node a, Node b) {
        return Math.abs(a.getRow() - b.getRow()) + Math.abs(a.getCol() - b.getCol());
    }
}
