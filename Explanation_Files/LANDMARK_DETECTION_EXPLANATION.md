# Explanation: Landmark Detection Folder

This folder contains the core logic for identifying **Landmarks**—critical states in the game environment that distinguish successful (positive) trajectories from unsuccessful (negative) ones. This is a key part of the **LLM-Landmark** paper's methodology.

## Overview of the Process

The landmark detection process happens in two main stages:
1.  **Contrastive Representation Learning**: Training a model to understand which features make a state "positive" (leading to success).
2.  **Symbolic Landmark Discovery**: Using the trained model and a graph search algorithm to find specific sets of logic predicates that are present in positive trajectories but absent in negative ones.

---

## 1. `Contrastive_learning.py`

### Purpose
This script trains a neural network (`ContrastiveModel`) to differentiate between logic states from successful games and failed games. It uses **Contrastive Loss**, which encourages the model to output high values for states that are important for winning and low values for states that are irrelevant or lead to failure.

### Inputs
*   **`.pkl` or `.pth` Trajectory Files**: These are the outputs from your data collection (like `train_1.py`).
    *   `PS.pth` / `P.pth`: Positive (Successful) States.
    *   `NS.pth` / `N.pth`: Negative (Failed/Timeout) States.
*   **Logic State Valuations (`V`)**: The raw symbolic probabilities for each predicate.

### Outputs
*   **Trained Model (`.pth`)**: A saved PyTorch model (e.g., `waste_my_life_without_repeat.pth`) that can "score" any logic state based on how much it looks like a landmark.
*   **`output_correct_closeby.txt`**: A text file containing specific logic explanations for states that the model identified as highly significant (landmarks).

---

## 2. `Graph_search.py`

### Purpose
Once the contrastive model has "scored" the states, `Graph_search.py` performs a search over the space of all possible predicate combinations. It looks for the **simplest set of predicates** that consistently appears in successful runs but is rare in failed ones.

### Purpose of the "Graph"
The "Graph" here is a hierarchy of logic predicates. The script explores subsets of predicates (e.g., first looking at `type` and `closeby`, then adding `on_left`, etc.) to find the most informative "bottleneck" state.

### Inputs
*   **`output_correct.txt`**: The scored explanations from the contrastive learning phase.
*   **`PS.pth` / `NS.pth`**: The original trajectory data to verify if a candidate landmark is actually unique to successful runs.

### Outputs
*   **Identified Landmarks**: It prints the final discovered landmarks to the console (e.g., `Landmark: [['type(obj1, agent)', 'closeby(obj1, key)']]`). These are then used to generate new logic rules via an LLM.

---

## Data Files in this Folder
*   **`NS.zip`**: A compressed archive likely containing a dataset of Negative States used for pre-training.
*   **`PS.pth`**: A saved tensor containing Positive States explanations.
*   **`output_correct.txt`**: A reference output file used by the graph search to find landmarks.

## Summary of the Goal
By running these two programs in sequence, you move from raw gameplay data to a **symbolic definition of success**. For example, instead of just knowing the agent won, the landmark detection might tell you: *"Winning usually involves being 'closeby' the 'key' while the 'enemy' is far away."* This symbolic insight is what the LLM then uses to write better game rules.
