# Goal-Based Warehouse Navigation Agent

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Course](https://img.shields.io/badge/CS--F407-Artificial%20Intelligence-orange.svg)](#)

This repository contains the implementation, test suite, and laboratory analysis for the **Goal-Based Agent Laboratory** in **CS F407: Artificial Intelligence**.

---

## Overview

The problem models an autonomous warehouse vehicle that transports packages from a loading bay (`S`) to a dispatch area (`G`) across a 2D grid filled with obstacles and shelving units (`#`).

```
#####################
#S....#............G#
#.##....##########..#
#....##.............#
#.######.###.#.###..#
#........#..........#
#####################
```

### Key Features
- **Environment & State Representation:** 2D grid graph traversal with obstacle collision detection.
- **Algorithms Implemented:**
  - **Breadth-First Search (BFS):** Uninformed baseline search with optimal shortest-path guarantee.
  - **$A^*$ Search:** Informed search with an admissible & consistent Manhattan distance heuristic.
- **Comparative Metrics:** Quantitative comparison of path length, execution success, and state expansions.
- **ASCII Path Visualizer:** Clear grid visualization of the collision-free trajectory.

---

## Repository Structure

```
agents/
├── warehouse_agent.py   # Complete environment and goal-based search agent implementation
├── test_agent.py        # Comprehensive unit test suite
├── answers.md           # Detailed lab answers, architecture design, and reflection questions
└── README.md            # Project overview and run instructions
```

---

## Quickstart

### 1. Run the Agent
To execute the navigation agent and view the search comparison and path visualization:

```bash
python warehouse_agent.py
```

### 2. Run the Unit Tests
To run the automated test suite:

```bash
python test_agent.py
```

---

## Results Summary

| Metric | BFS | A* Search (Manhattan) |
| :--- | :---: | :---: |
| **Path Found** | Yes | Yes |
| **Path Length (Moves)** | 20 | 20 |
| **States Expanded** | 59 | 23 |
| **Search Space Reduction** | Baseline | **-61.0%** |

Refer to [answers.md](answers.md) for full architectural design diagrams, task responses, and scaling analysis.
