package com.visualizer.controllers;

import com.visualizer.algorithms.*;
import com.visualizer.models.*;
import com.visualizer.utils.UIConstants;
import javafx.animation.KeyFrame;
import javafx.animation.Timeline;
import javafx.application.Platform;
import javafx.fxml.FXML;
import javafx.scene.canvas.Canvas;
import javafx.scene.canvas.GraphicsContext;
import javafx.scene.control.*;
import javafx.scene.input.MouseButton;
import javafx.scene.layout.VBox;
import javafx.util.Duration;

import java.util.List;

public class MainController {

    @FXML private Canvas gridCanvas;
    @FXML private ComboBox<String> algorithmSelector;
    @FXML private ComboBox<String> speedSelector;
    @FXML private Label visitedLabel;
    @FXML private Label pathLengthLabel;
    @FXML private Label timeLabel;
    @FXML private VBox statsPanel;

    private Node[][] grid;
    private Node startNode;
    private Node endNode;
    
    private int rows;
    private int cols;
    private boolean isAnimating = false;
    private double animationSpeed = 10.0;

    public void initialize() {
        algorithmSelector.getItems().addAll("A*", "Dijkstra", "BFS", "DFS");
        algorithmSelector.getSelectionModel().selectFirst();

        speedSelector.getItems().addAll("Fast", "Medium", "Slow");
        speedSelector.getSelectionModel().selectFirst();
        speedSelector.setOnAction(e -> updateSpeed());

        setupGrid();
        drawGrid();
        setupCanvasInteractions();
    }

    private void setupGrid() {
        // Dynamic grid size based on canvas dimensions
        rows = (int) (gridCanvas.getHeight() / UIConstants.NODE_SIZE);
        cols = (int) (gridCanvas.getWidth() / UIConstants.NODE_SIZE);
        grid = new Node[rows][cols];

        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                grid[r][c] = new Node(r, c);
            }
        }

        // Default start and end
        startNode = grid[rows / 2][cols / 4];
        endNode = grid[rows / 2][(3 * cols) / 4];
        startNode.setStart(true);
        endNode.setEnd(true);
    }

    private void setupCanvasInteractions() {
        gridCanvas.setOnMousePressed(e -> handleMouseInteraction(e.getX(), e.getY(), e.getButton()));
        gridCanvas.setOnMouseDragged(e -> handleMouseInteraction(e.getX(), e.getY(), e.getButton()));
    }

    private void handleMouseInteraction(double x, double y, MouseButton button) {
        if (isAnimating) return;

        int r = (int) (y / UIConstants.NODE_SIZE);
        int c = (int) (x / UIConstants.NODE_SIZE);

        if (r >= 0 && r < rows && c >= 0 && c < cols) {
            Node node = grid[r][c];
            if (button == MouseButton.PRIMARY) {
                if (!node.isStart() && !node.isEnd()) {
                    node.setWall(true);
                }
            } else if (button == MouseButton.SECONDARY) {
                node.setWall(false);
            }
            drawGrid();
        }
    }

    private void updateSpeed() {
        switch (speedSelector.getValue()) {
            case "Fast" -> animationSpeed = 5;
            case "Medium" -> animationSpeed = 20;
            case "Slow" -> animationSpeed = 50;
        }
    }

    @FXML
    private void startAlgorithm() {
        if (isAnimating) return;
        resetAlgorithmData();

        AlgorithmResult result = switch (algorithmSelector.getValue()) {
            case "A*" -> new AStarAlgorithm().run(grid, startNode, endNode, false);
            case "Dijkstra" -> new DijkstraAlgorithm().run(grid, startNode, endNode, false);
            case "BFS" -> new BFSAlgorithm().run(grid, startNode, endNode, false);
            case "DFS" -> new DFSAlgorithm().run(grid, startNode, endNode, false);
            default -> null;
        };

        if (result != null) {
            animateAlgorithm(result);
            updateStats(result);
        }
    }

    private void animateAlgorithm(AlgorithmResult result) {
        isAnimating = true;
        Timeline timeline = new Timeline();
        List<Node> visited = result.visitedNodes();
        List<Node> path = result.path();

        // Animation for visited nodes
        for (int i = 0; i < visited.size(); i++) {
            Node node = visited.get(i);
            KeyFrame frame = new KeyFrame(Duration.millis(i * animationSpeed), e -> {
                node.setVisited(true);
                drawGrid();
            });
            timeline.getKeyFrames().add(frame);
        }

        // Animation for path nodes after visited
        double delay = visited.size() * animationSpeed;
        for (int i = 0; i < path.size(); i++) {
            Node node = path.get(i);
            KeyFrame frame = new KeyFrame(Duration.millis(delay + (i * animationSpeed * 2)), e -> {
                node.setPath(true);
                drawGrid();
            });
            timeline.getKeyFrames().add(frame);
        }

        timeline.setOnFinished(e -> isAnimating = false);
        timeline.play();
    }

    private void resetAlgorithmData() {
        for (Node[] row : grid) {
            for (Node node : row) {
                node.reset();
            }
        }
        drawGrid();
    }

    @FXML
    private void clearGrid() {
        if (isAnimating) return;
        for (Node[] row : grid) {
            for (Node node : row) {
                node.fullReset();
            }
        }
        setupGrid();
        drawGrid();
    }

    @FXML
    private void generateMaze() {
        if (isAnimating) return;
        clearGrid();
        new MazeGenerator().generateRecursiveBacktracking(grid);
        // Ensure start and end are not walls
        startNode.setWall(false);
        endNode.setWall(false);
        drawGrid();
    }

    private void updateStats(AlgorithmResult result) {
        visitedLabel.setText(String.valueOf(result.visitedNodes().size()));
        pathLengthLabel.setText(String.valueOf(result.path().size()));
        timeLabel.setText(result.executionTimeMs() + " ms");
    }

    private void drawGrid() {
        GraphicsContext gc = gridCanvas.getGraphicsContext2D();
        gc.setFill(UIConstants.COLOR_BACKGROUND);
        gc.fillRect(0, 0, gridCanvas.getWidth(), gridCanvas.getHeight());

        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                Node node = grid[r][c];
                double x = c * UIConstants.NODE_SIZE;
                double y = r * UIConstants.NODE_SIZE;
                double size = UIConstants.NODE_SIZE - 1; // Grid gap

                if (node.isStart()) gc.setFill(UIConstants.COLOR_NODE_START);
                else if (node.isEnd()) gc.setFill(UIConstants.COLOR_NODE_END);
                else if (node.isPath()) gc.setFill(UIConstants.COLOR_NODE_PATH);
                else if (node.isVisited()) gc.setFill(UIConstants.COLOR_NODE_VISITED);
                else if (node.isWall()) gc.setFill(UIConstants.COLOR_NODE_WALL);
                else if (node.getWeight() > 1) gc.setFill(UIConstants.COLOR_NODE_WEIGHT);
                else gc.setFill(UIConstants.COLOR_NODE_DEFAULT);

                gc.fillRoundRect(x, y, size, size, 5, 5);
            }
        }
    }
}
