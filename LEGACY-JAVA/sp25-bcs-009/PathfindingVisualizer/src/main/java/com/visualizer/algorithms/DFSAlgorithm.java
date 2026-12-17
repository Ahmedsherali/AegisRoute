package com.visualizer.algorithms;

import com.visualizer.models.AlgorithmResult;
import com.visualizer.models.Node;
import java.util.*;

public class DFSAlgorithm extends BaseAlgorithm {

    public AlgorithmResult run(Node[][] grid, Node start, Node end, boolean allowDiagonal) {
        long startTime = System.currentTimeMillis();
        List<Node> visitedNodes = new ArrayList<>();
        
        Stack<Node> stack = new Stack<>();
        Set<Node> visited = new HashSet<>();

        stack.push(start);

        while (!stack.isEmpty()) {
            Node current = stack.pop();

            if (current.equals(end)) {
                return new AlgorithmResult(visitedNodes, reconstructPath(end), System.currentTimeMillis() - startTime);
            }

            if (!visited.contains(current)) {
                visited.add(current);
                if (!current.equals(start)) {
                    visitedNodes.add(current);
                }

                List<Node> neighbors = getNeighbors(current, grid, allowDiagonal);
                // Reverse to maintain consistent behavior with other algorithms
                Collections.reverse(neighbors);
                for (Node neighbor : neighbors) {
                    if (!visited.contains(neighbor)) {
                        neighbor.setParent(current);
                        stack.push(neighbor);
                    }
                }
            }
        }

        return new AlgorithmResult(visitedNodes, new ArrayList<>(), System.currentTimeMillis() - startTime);
    }
}
