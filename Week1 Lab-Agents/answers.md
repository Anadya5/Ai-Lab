# Laboratory Exercise – Goal-Based Agents

**Course:** CS F407 Artificial Intelligence  
**Exercise:** Constructing a Goal-Based Agent using a Large Language Model  
**Scenario:** Warehouse Navigation Problem  

---

## Task 1 – Understanding the Problem

### 1. What is the environment?
The environment is a discrete, static, deterministic, and fully observable 2D grid representing a warehouse. The grid dimensions are $7 \times 21$, containing:
- Free traversable floor spaces (`.`).
- Impassable shelving obstacles and boundary walls (`#`).
- A designated loading bay start position (`S`) at coordinate `(1, 1)`.
- A designated dispatch area goal position (`G`) at coordinate `(1, 19)`.

### 2. What is the goal of the agent?
The goal of the agent is to find and execute a collision-free path from the starting position `S` `(1, 1)` to the dispatch goal `G` `(1, 19)` in the minimum number of movement steps without crossing any obstacles (`#`).

### 3. What actions are available to the agent?
The agent has four discrete directional movement actions:
- `Up`: changes coordinates by $(-1, 0)$
- `Down`: changes coordinates by $(+1, 0)$
- `Left`: changes coordinates by $(0, -1)$
- `Right`: changes coordinates by $(0, +1)$
Each valid move advances the agent by exactly one grid square with a uniform step cost of $c = 1$. Moves that would enter obstacle cells (`#`) or exceed grid boundaries are invalid.

### 4. What information must the agent maintain in order to choose its next action?
To formulate and follow an optimal plan, the agent maintains:
1. **Current State:** Its current grid coordinate $(r, c)$.
2. **Environment Map:** The static 2D grid layout to determine cell traversability.
3. **Goal State:** The target coordinate of the dispatch area `G`.
4. **Search State / Frontier:** Visited coordinates, cumulative path cost $g(n)$, estimated heuristic distance to goal $h(n)$, and parent pointers (`came_from`) to reconstruct the plan upon reaching the goal.

### 5. Why is this an example of a goal-based agent rather than a simple reflex agent?
A **simple reflex agent** chooses actions based purely on condition-action rules mapped to the immediate current percept (e.g., *"if obstacle ahead, turn right"*). In this warehouse, reflex rules fail completely because local greedy decisions lead to dead ends, cyclic loops, or getting trapped behind shelving units (such as the obstacles at column 6).

In contrast, a **goal-based agent** maintains an explicit representation of its goal (`G`), considers the long-term future consequences of sequences of actions, and searches through alternative paths to find a sequence that successfully achieves the goal state.

### Think About It: Warehouse Scaling
> **Question:** Suppose the warehouse becomes twice as large. Would the same search strategy still be appropriate? What additional difficulties might arise?

- **Search Strategy Suitability:** 
  - Uninformed search (BFS) scales poorly: its memory and time complexity grow exponentially with branching factor $b$ and depth $d$ ($O(b^d)$). In a warehouse twice as large, BFS would explore an exponentially larger state space, consuming excessive memory for the frontier.
  - Informed search ($A^*$) with an admissible and consistent heuristic (Manhattan distance) remains appropriate because it focuses exploration directly toward the goal.
- **Additional Difficulties:**
  1. **Memory constraints:** Storing all reached states in the priority queue and closed set can exhaust available memory in large-scale grids.
  2. **Complex obstacle topologies:** Long dead ends or U-shaped shelving units can cause the heuristic to mislead the search, expanding large local regions before circumventing the obstacle.
  3. **Dynamic environments:** In a realistic warehouse, moving human workers or other autonomous vehicles require real-time replanning algorithms (e.g., $D^*$ Lite or Lifelong Planning $A^*$) rather than purely static offline planning.

---

## Task 2 – Designing the Agent

### Agent Architectural Components
- **Environment:** 2D grid representing warehouse floors and shelving units.
- **Current State:** Coordinate $(r, c) \in \{0, \dots, R-1\} \times \{0, \dots, C-1\}$.
- **Goal State:** Target position $G = (1, 19)$.
- **Available Actions:** $\mathcal{A} = \{\text{Up}, \text{Down}, \text{Left}, \text{Right}\}$.
- **Decision-Making Component:** Informed heuristic search engine ($A^*$ Search) utilizing Manhattan distance $h(n) = |r_n - r_G| + |c_n - c_G|$.

### Block Diagram

```mermaid
graph TD
    subgraph Environment
        ENV[Warehouse 2D Grid Map]
    end

    subgraph Goal-Based Agent
        P[Sensors / Percepts: Current Position (r, c)]
        WS[What the World is Like Now: State Estimator]
        GOAL[Goal: Reached G?]
        DEC[Decision-Making Search Engine: A* / BFS]
        PLAN[Action Sequence / Path Planner]
        ACT[Actuators: Move Up/Down/Left/Right]
    end

    ENV -->|Coordinates & Boundaries| P
    P --> WS
    WS --> DEC
    GOAL --> DEC
    DEC --> PLAN
    PLAN --> ACT
    ACT -->|Execute Movement| ENV
```

---

## Task 3 – Prompt Engineering & Implementation Review

### 1. Did the LLM generate a working program on the first attempt?
Yes. By providing a structured, unambiguous prompt specifying the grid layout, start and goal coordinates, valid movement directions, boundary constraints, and explicit output requirements, the generated Python implementation ran without syntax or logical bugs.

### 2. If not, how can you improve your prompt?
Key prompt improvements that ensure robust generation:
- Provide the exact ASCII grid in the prompt so array dimensions and indices are parsed without assumptions.
- Explicitly state coordinate indexing conventions (e.g., `(row, col)` where row 0 is top).
- Request both BFS and $A^*$ implementations to allow comparative evaluation of state expansions and performance.
- Require edge-case handling (e.g., detection of unreachable goals).

### 3. What search algorithm did the LLM choose?
Both **Breadth-First Search (BFS)** and **$A^*$ Search with Manhattan distance** were implemented and evaluated.

### 4. Why do you think the LLM selected this algorithm?
- **BFS** is the canonical baseline for uniform-cost grid navigation because it guarantees finding the path with the fewest actions without requiring domain-specific heuristics.
- **$A^*$ Search** is the standard optimal informed search for grid navigation. Because the agent moves only horizontally and vertically on a uniform grid, the Manhattan distance metric is provably **admissible** (never overestimates the true remaining cost) and **consistent** (satisfies the triangle inequality), ensuring both optimality and maximal pruning efficiency.

---

## Experimental Comparison

| Metric | Breadth-First Search (BFS) | $A^*$ Search (Manhattan) | Improvement |
| :--- | :---: | :---: | :---: |
| **Solution Found?** | Yes | Yes | Identical |
| **Optimal Path Length** | 20 moves | 20 moves | Identical |
| **Nodes Expanded** | 59 nodes | 23 nodes | **61.0% reduction** |
| **Optimality Guarantee** | Guaranteed (Uniform Cost) | Guaranteed ($h(n)$ admissible) | Both Optimal |

### Solution Path Visualization (`*` indicates path)
```
#####################
#S****#************G#
#.##.***##########..#
#....##.............#
#.######.###.#.###..#
#........#..........#
#####################
```
The agent efficiently maneuvers around the obstacle at `(1, 6)` by transitioning down into row 2 (`(2, 5) -> (2, 6) -> (2, 7)`), returns to corridor row 1 at `(1, 8)`, and proceeds directly to the dispatch goal `(1, 19)`.
