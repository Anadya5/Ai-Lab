import unittest
from warehouse_agent import WarehouseEnvironment, GoalBasedAgent


class TestWarehouseAgent(unittest.TestCase):
    def setUp(self):
        self.env = WarehouseEnvironment()
        self.agent = GoalBasedAgent(self.env)

    def test_start_and_goal(self):
        self.assertEqual(self.env.start, (1, 1))
        self.assertEqual(self.env.goal, (1, 19))

    def test_bfs_solution(self):
        result = self.agent.solve_bfs()
        self.assertTrue(result["success"])
        self.assertEqual(result["path"][0], self.env.start)
        self.assertEqual(result["path"][-1], self.env.goal)
        self.assertEqual(result["cost"], 20)
        # Ensure no wall collisions
        for r, c in result["path"]:
            self.assertNotEqual(self.env.grid[r][c], "#")

    def test_astar_solution(self):
        result = self.agent.solve_astar()
        self.assertTrue(result["success"])
        self.assertEqual(result["path"][0], self.env.start)
        self.assertEqual(result["path"][-1], self.env.goal)
        self.assertEqual(result["cost"], 20)
        # Ensure no wall collisions
        for r, c in result["path"]:
            self.assertNotEqual(self.env.grid[r][c], "#")

    def test_astar_expands_fewer_nodes_than_bfs(self):
        bfs_res = self.agent.solve_bfs()
        astar_res = self.agent.solve_astar()
        self.assertLess(astar_res["nodes_expanded"], bfs_res["nodes_expanded"])

    def test_unreachable_goal(self):
        blocked_map = [
            "#####",
            "#S#G#",
            "#####"
        ]
        env = WarehouseEnvironment(blocked_map)
        agent = GoalBasedAgent(env)
        res_bfs = agent.solve_bfs()
        res_astar = agent.solve_astar()
        self.assertFalse(res_bfs["success"])
        self.assertFalse(res_astar["success"])


if __name__ == "__main__":
    unittest.main()
