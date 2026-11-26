"""
Goal-Based Warehouse Navigation Agent
Artificial Intelligence (CS F407) - Agents Laboratory

This module implements an autonomous goal-based agent navigating a 2D warehouse grid.
The agent computes a collision-free path from the loading bay (S) to dispatch (G)
avoiding shelving obstacles (#) using Breadth-First Search (BFS) and A* Search.
"""

from collections import deque
import heapq
from typing import List, Tuple, Optional, Dict, Set


class WarehouseEnvironment:
    """Represents the 2D warehouse grid environment."""

    DEFAULT_MAP = [
        "#####################",
        "#S....#............G#",
        "#.##....##########..#",
        "#....##.............#",
        "#.######.###.#.###..#",
        "#........#..........#",
        "#####################",
    ]

    # Directions: (row_delta, col_delta, action_name)
    ACTIONS = [
        (-1, 0, "Up"),
        (1, 0, "Down"),
        (0, -1, "Left"),
        (0, 1, "Right"),
    ]

    def __init__(self, grid_map: Optional[List[str]] = None):
        self.grid = grid_map if grid_map is not None else [row for row in self.DEFAULT_MAP]
        self.rows = len(self.grid)
        self.cols = len(self.grid[0]) if self.rows > 0 else 0
        self.start: Optional[Tuple[int, int]] = None
        self.goal: Optional[Tuple[int, int]] = None

        self._parse_grid()

    def _parse_grid(self):
        for r in range(self.rows):
            for c in range(self.cols):
                cell = self.grid[r][c]
                if cell == "S":
                    self.start = (r, c)
                elif cell == "G":
                    self.goal = (r, c)

        if not self.start:
            raise ValueError("No start position 'S' found in grid.")
        if not self.goal:
            raise ValueError("No goal position 'G' found in grid.")

    def is_valid(self, r: int, c: int) -> bool:
        """Check if coordinates are within bounds and not an obstacle."""
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return self.grid[r][c] != "#"
        return False

    def get_neighbors(self, state: Tuple[int, int]) -> List[Tuple[Tuple[int, int], str]]:
        """Return accessible neighbor coordinates and corresponding actions."""
        r, c = state
        neighbors = []
        for dr, dc, action in self.ACTIONS:
            nr, nc = r + dr, c + dc
            if self.is_valid(nr, nc):
                neighbors.append(((nr, nc), action))
        return neighbors

    def render_path(self, path: List[Tuple[int, int]]) -> str:
        """Renders the grid with the solution path marked with '*'."""
        path_set = set(path)
        output_lines = []
        for r in range(self.rows):
            line = []
            for c in range(self.cols):
                coord = (r, c)
                if coord == self.start:
                    line.append("S")
                elif coord == self.goal:
                    line.append("G")
                elif coord in path_set:
                    line.append("*")
                else:
                    line.append(self.grid[r][c])
            output_lines.append("".join(line))
        return "\n".join(output_lines)


class GoalBasedAgent:
    """
    Goal-based agent that perceives state, checks goal condition,
    and formulates action plans using search.
    """

    def __init__(self, env: WarehouseEnvironment):
        self.env = env
        self.start = env.start
        self.goal = env.goal

    def solve_bfs(self) -> Dict:
        """
        Solves using Breadth-First Search (Blind Search).
        Guarantees shortest path in unweighted graphs.
        """
        start = self.start
        goal = self.goal
        queue = deque([start])
        came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
        action_taken: Dict[Tuple[int, int], Optional[str]] = {start: None}
        nodes_expanded = 0

        while queue:
            current = queue.popleft()
            nodes_expanded += 1

            if current == goal:
                path, actions = self._reconstruct_path(came_from, action_taken, goal)
                return {
                    "success": True,
                    "algorithm": "Breadth-First Search (BFS)",
                    "path": path,
                    "actions": actions,
                    "cost": len(path) - 1,
                    "nodes_expanded": nodes_expanded,
                }

            for neighbor, action in self.env.get_neighbors(current):
                if neighbor not in came_from:
                    came_from[neighbor] = current
                    action_taken[neighbor] = action
                    queue.append(neighbor)

        return {"success": False, "algorithm": "BFS", "nodes_expanded": nodes_expanded}

    @staticmethod
    def manhattan_distance(p1: Tuple[int, int], p2: Tuple[int, int]) -> int:
        """Admissible and consistent heuristic for 4-directional grid movement."""
        return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

    def solve_astar(self) -> Dict:
        """
        Solves using A* Search (Informed Search) with Manhattan Distance.
        Guarantees optimal shortest path while pruning unpromising search directions.
        """
        start = self.start
        goal = self.goal

        # Priority queue stores (f_score, tie_breaker, state)
        counter = 0
        frontier = [(self.manhattan_distance(start, goal), counter, start)]
        came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
        action_taken: Dict[Tuple[int, int], Optional[str]] = {start: None}
        g_score: Dict[Tuple[int, int], int] = {start: 0}
        visited: Set[Tuple[int, int]] = set()
        nodes_expanded = 0

        while frontier:
            f, _, current = heapq.heappop(frontier)

            if current in visited:
                continue
            visited.add(current)
            nodes_expanded += 1

            if current == goal:
                path, actions = self._reconstruct_path(came_from, action_taken, goal)
                return {
                    "success": True,
                    "algorithm": "A* Search (Manhattan Heuristic)",
                    "path": path,
                    "actions": actions,
                    "cost": len(path) - 1,
                    "nodes_expanded": nodes_expanded,
                }

            for neighbor, action in self.env.get_neighbors(current):
                tentative_g = g_score[current] + 1
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + self.manhattan_distance(neighbor, goal)
                    came_from[neighbor] = current
                    action_taken[neighbor] = action
                    counter += 1
                    heapq.heappush(frontier, (f_score, counter, neighbor))

        return {"success": False, "algorithm": "A*", "nodes_expanded": nodes_expanded}

    def _reconstruct_path(
        self,
        came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]],
        action_taken: Dict[Tuple[int, int], Optional[str]],
        goal: Tuple[int, int],
    ) -> Tuple[List[Tuple[int, int]], List[str]]:
        path = []
        actions = []
        curr = goal
        while curr is not None:
            path.append(curr)
            act = action_taken.get(curr)
            if act:
                actions.append(act)
            curr = came_from[curr]
        path.reverse()
        actions.reverse()
        return path, actions


if __name__ == "__main__":
    env = WarehouseEnvironment()
    agent = GoalBasedAgent(env)

    print("=" * 60)
    print("Warehouse Navigation Problem - Goal-Based Agent")
    print("=" * 60)
    print(f"Start: {env.start}, Goal: {env.goal}")
    print("\nInitial Warehouse Map:")
    print("\n".join(env.grid))

    # Solve with BFS
    bfs_res = agent.solve_bfs()
    print("\n" + "-" * 40)
    print("1. Breadth-First Search (BFS):")
    print(f"   Success: {bfs_res['success']}")
    print(f"   Path Length (Cost): {bfs_res['cost']} moves")
    print(f"   Nodes Expanded: {bfs_res['nodes_expanded']}")
    print(f"   Action Sequence: {bfs_res['actions']}")

    # Solve with A*
    astar_res = agent.solve_astar()
    print("\n" + "-" * 40)
    print("2. A* Search (Manhattan Heuristic):")
    print(f"   Success: {astar_res['success']}")
    print(f"   Path Length (Cost): {astar_res['cost']} moves")
    print(f"   Nodes Expanded: {astar_res['nodes_expanded']}")
    print(f"   Action Sequence: {astar_res['actions']}")

    print("\n" + "=" * 60)
    print("Solution Path Visualization ('*' denotes path):")
    print("=" * 60)
    print(env.render_path(astar_res["path"]))
