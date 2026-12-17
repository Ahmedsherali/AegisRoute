package com.visualizer.algorithms;

import com.visualizer.models.AlgorithmResult;
import com.visualizer.models.Node;
import java.util.*;

public class DijkstraAlgorithm extends BaseAlgorithm {

    public AlgorithmResult run(Node[][] grid, Node start, Node end, boolean allowDiagonal) {
        long startTime = System.currentTimeMillis();
        List<Node> visitedNodes = new ArrayList<>();
        
        PriorityQueue<Node> openSet = new PriorityQueue<>(Comparator.comparingDouble(Node::getGScore));
        Set<Node> inOpenSet = new HashSet<>();

        start.setGScore(0);
        openSet.add(start);
        inOpenSet.add(start);

        while (!openSet.isEmpty()) {
            Node current = openSet.poll();
            inOpenSet.remove(current);

            if (current.equals(end)) {
                return new AlgorithmResult(visitedNodes, reconstructPath(end), System.currentTimeMillis() - startTime);
            }

            if (!current.equals(start)) {
                visitedNodes.add(current);
            }

            for (Node neighbor : getNeighbors(current, grid, allowDiagonal)) {
                double tentativeGScore = current.getGScore() + neighbor.getWeight();

                if (tentativeGScore < neighbor.getGScore()) {
                    neighbor.setParent(current);
                    neighbor.setGScore(tentativeGScore);

                    if (!inOpenSet.contains(neighbor)) {
                        openSet.add(neighbor);
                        inOpenSet.add(neighbor);
                    }
                }
            }
        }

        return new AlgorithmResult(visitedNodes, new ArrayList<>(), System.currentTimeMillis() - startTime);
    }
}
