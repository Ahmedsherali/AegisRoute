package com.visualizer.algorithms;

import com.visualizer.models.AlgorithmResult;
import com.visualizer.models.Node;
import java.util.*;

public class BFSAlgorithm extends BaseAlgorithm {

    public AlgorithmResult run(Node[][] grid, Node start, Node end, boolean allowDiagonal) {
        long startTime = System.currentTimeMillis();
        List<Node> visitedNodes = new ArrayList<>();
        
        Queue<Node> queue = new LinkedList<>();
        Set<Node> visited = new HashSet<>();

        queue.add(start);
        visited.add(start);

        while (!queue.isEmpty()) {
            Node current = queue.poll();

            if (current.equals(end)) {
                return new AlgorithmResult(visitedNodes, reconstructPath(end), System.currentTimeMillis() - startTime);
            }

            if (!current.equals(start)) {
                visitedNodes.add(current);
            }

            for (Node neighbor : getNeighbors(current, grid, allowDiagonal)) {
                if (!visited.contains(neighbor)) {
                    neighbor.setParent(current);
                    visited.add(neighbor);
                    queue.add(neighbor);
                }
            }
        }

        return new AlgorithmResult(visitedNodes, new ArrayList<>(), System.currentTimeMillis() - startTime);
    }
}
