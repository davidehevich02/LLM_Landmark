# Updated Explanation: `train_1.py` & Trajectory Collection

This project uses a Neuro-Symbolic Reinforcement Learning framework (**NUDGE**). The `train_1.py` script is the primary tool for collecting gameplay data used to train landmark detection models.

## Recent Improvements & Fixes

### 1. High-Performance GPU Support (RTX 5070 / Blackwell)
The program is now fully optimized for the NVIDIA RTX 50 series.
*   **Binary Compatibility**: We upgraded PyTorch to version `2.11.0+cu128` to support the Blackwell architecture (`sm_120`).
*   **Device Synchronization**: Fixed `valuation.py` to ensure all symbolic tensors are created directly on the GPU, preventing "device mismatch" crashes.

### 2. Logic Framework Extensions
The `NUDGE` library was missing several components required by this specific project. We added:
*   **`explaining_staet`**: A new attribute in the Reasoner that captures the "explanation" (which logic atoms are true) at every step.
*   **`actions_V`**: A buffer that stores the probability distribution across all possible logic-based actions.
*   **`type` Alias**: Added a logic mapping so the rules can use `type(Object, Class)` interchangeably with `obj_type`.

### 3. Log Optimization
*   The console no longer spams "Cursor here" or raw reward lists.
*   The script now uses a clean `tqdm` progress bar.
*   All `plt.show()` popups are disabled by default to allow for fast, headless data collection.

---

## How to Collect Human-Readable Trajectories

If you want to see exactly what the agent is "thinking" in plain English, use the specialized script: `train_trajectory_viewer.py`.

### Running the Viewer Script
1.  Navigate to `Games/`.
2.  Run: `python train_trajectory_viewer.py`.
3.  Enter a name for your log (e.g., `debug_session`).

### Output Format & Logic Notation
The script generates `[name]_human_readable.txt`. Here is how to interpret it:

*   **STEP**: The current frame index within the episode.
*   **ACTION**: The symbolic action chosen by the logic agent (e.g., `right_go_get_key`).
*   **PREDICATES**: The list of all "true" symbolic facts in that state.
*   **`(__T__)`**: This is a special logic constant used in the NSFR framework. It stands for **"True"** or **"Tautology"**. In many of the underlying logic operations, a fact is combined with this constant to indicate that the fact is fully satisfied (has a probability near 1.0). If you see `at(player, 5, 5)(__T__)`, it means the player is definitively at that position.

### Trajectory Length (The "200 Steps" Rule)
Each episode is limited to a maximum of **200 steps** (`trajectory_step = 200`).
*   **Early Termination**: If the agent reaches a terminal state (hits an enemy or reaches the goal) **before** 200 steps, the episode ends immediately.
*   **Timeout**: If the agent has not reached a terminal state by step 200, the program **stops the episode no matter what**. This is recorded as a "Timeout" in the log. This prevents the agent from getting stuck in an infinite loop (e.g., walking back and forth) and ensures data collection continues.

### Random Image Saving
The viewer script also includes a "Snapshot" feature. During training, there is a small random chance during every step that the program will capture the current game screen and save it as **`random_training_sample.png`**.
*   This happens only **once per run** to avoid spamming your hard drive.
*   It allows you to visually verify that the state descriptions in your text log match what was actually happening on the screen.

## Troubleshooting
*   **Slow performance?** Ensure your `.venv` has the CUDA 12.8 version of PyTorch installed.
*   **Missing files?** Data is saved in the `Games/` folder. `.pkl` files are for training, `.txt` files (from the viewer script) are for your own analysis.
