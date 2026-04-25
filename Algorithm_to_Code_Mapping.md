# Algorithm to Code Mapping: LLM-Augmented Symbolic RL

This document maps the theoretical steps outlined in the paper *"LLM-augmented symbolic RL with landmark-based task decomposition"* to the corresponding Python implementations within this repository.

## Overview of the Workflow
The algorithm consists of three main phases designed to break down complex tasks into subtasks using logical states, landmarks, and language models:

1. **Trajectory Collection (Exploring the Environment)**
2. **Landmark Detection (Finding Subtasks)**
   - 2a. Contrastive Learning
   - 2b. Graph Search
3. **Rule Generation (LLM-Guided Policies)**

---

## Phase 1: Trajectory Collection
**Goal:** Gather positive (successful) and negative (unsuccessful) trajectories from the environment to provide raw data for learning.

**Code Location:** `Games/train_1.py` (and the `Games/` directory in general).
* **What it does:** Runs a Reinforcement Learning (RL) agent (usually a Neural Network without prior knowledge of the environment) to explore and interact with the game. It collects data on states the agent visits, marking trajectories that reach the goal as positive and those that fail or reach bad states as negative. 
* **Paper Reference:** Section 2 ("Landmark Identification from trajectories") mentions collecting 50 positive and 500 negative trajectories using a Neural Network agent.

---

## Phase 2: Landmark Detection
The core innovation of the paper involves identifying "landmarks"—necessary states that must be visited to complete a task.

### Phase 2a: Contrastive Learning
**Goal:** Train a model to distinguish between states that are part of a successful run versus an unsuccessful run.

**Code Location:** `Landmark_detection/Contrastive_learning.py`
* **What it does:** Uses PyTorch to train a Contrastive Neural Network. It takes the positive and negative trajectories collected in Phase 1 and learns to output a `1` for landmark states (crucial milestones) and a `0` for non-landmark states. 
* **Paper Reference:** Section 2, equations for contrastive learning that maximize the distinction between positive trajectories and negative trajectories.

### Phase 2b: Graph Search
**Goal:** Extract logical rules (subtasks) from the high-probability landmark states identified by the contrastive model.

**Code Location:** `Landmark_detection/Graph_search.py`
* **What it does:** Takes the labeled landmark candidates and builds a search tree (graph) of logical predicates (e.g., `closeby`, `pickup`, `reach`). It searches through combinations of these predicates to find the largest set of conditions that consistently appear in positive trajectories but are absent in negative ones. These consistent combinations are declared as the necessary "subtasks".
* **Paper Reference:** Section 2 (Algorithm 1), which details the tree graph exploration, softmax prioritization, and subtask validation based on logical predicates.

---

## Phase 3: Rule Generation for Attaining Landmarks
**Goal:** Use a Large Language Model to translate these subtasks into generalized rule templates that an Inductive Logic Programming (ILP) agent can use.

**Code Location:** `LLM_rules/NVIDIA.py`
* **What it does:** Connects to the NVIDIA API to prompt an LLM (LLAMA 3.1). It feeds the LLM the newly discovered subtasks and asks it to refine base rules by generalizing or specifying predicates (like `on_left`, `type`, `closeby`). It then uses regular expressions to extract valid logical clauses to be used by the rule-based policy.
* **Paper Reference:** Section 3 ("Rule Generation for Attaining Landmarks using LLM"), which describes employing few-shot learning with LLAMA 3.1 to generate and refine rule templates.
