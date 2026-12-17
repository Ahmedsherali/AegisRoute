package com.visualizer.algorithms;

import com.visualizer.models.Node;
import java.util.*;

public class MazeGenerator {
    private final Random random = new Random();

    public void generateRecursiveBacktracking(Node[][] grid) {
        // First, make everything a wall
        for (Node[] row : grid) {
            for (Node node : row) {
                node.setWall(true);
            }
        }

        int rows = grid.length;
        int cols = grid[0].length;
        
        // Start from (1, 1) to ensure boundaries
        carvePath(grid, 1, 1);
    }

    private void carvePath(Node[][] grid, int r, int c) {
        grid[r][c].setWall(false);

        Integer[] dirs = {0, 1, 2, 3};
        List<Integer> dirList = Arrays.asList(dirs);
        Collections.shuffle(dirList);

        for (int dir : dirList) {
            int dr = 0, dc = 0;
            if (dir == 0) dr = -2;      // Up
            else if (dir == 1) dr = 2; // Down
            else if (dir == 2) dc = -2; // Left
            else if (dir == 3) dc = 2;  // Right

            int nr = r + dr;
            int nc = c + dc;

            if (isValid(grid, nr, nc)) {
                if (grid[nr][nc].isWall()) {
                    grid[r + dr / 2][c + dc / 2].setWall(false);
                    carvePath(grid, nr, nc);
                }
            }
        }
    }

    private boolean isValid(Node[][] grid, int r, int c) {
        return r > 0 && r < grid.length - 1 && c > 0 && c < grid[0].length - 1;
    }
}
