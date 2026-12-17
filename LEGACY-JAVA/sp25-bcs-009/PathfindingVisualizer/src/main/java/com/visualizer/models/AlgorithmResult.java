package com.visualizer.models;

import java.util.List;

/**
 * Encapsulates the results of a pathfinding algorithm for visualization.
 */
public record AlgorithmResult(List<Node> visitedNodes, List<Node> path, long executionTimeMs) {}
