# Documentation: Contrastive Learning for Landmark Detection

This document explains the implementation details of `Landmark_detection/Contrastive_learning.py`.

## What This Code Does
The goal of this Python script is to find "landmarks." Landmarks are special, crucial states in an environment that an agent *must* visit to complete a task successfully. 

Because we don't know the environment rules in advance, we use a machine learning approach called **Contrastive Learning**. 
1. We give the model **Positive Trajectories** (paths where the agent won).
2. We give the model **Negative Trajectories** (paths where the agent lost or did the wrong thing).
3. The neural network learns to assign a high score (close to `1`) to states that consistently appear in positive paths but rarely in negative paths. These high-score states are our "landmarks".

## Code Breakdown for Beginners
If you haven't used Python in a while, here are the key components of the file:

* **`ContrastiveDataset` & `ContrastiveDataset_without_repeat` (Classes)**:
  These classes handle data formatting. They take raw trajectory arrays, remove duplicates, and pad them with zeros so all data has a uniform shape (necessary for training Neural Networks in PyTorch).
* **`ContrastiveModel` (Class)**:
  This is the architecture of the PyTorch neural network. It consists of three Linear (fully connected) layers (`fc1`, `fc2`, `fc3`). It processes the state features and squashes the final output between 0 and 1 using a `Sigmoid` activation function.
* **`train_cont_model` (Function)**:
  This is the main training loop. It sets up the model, the optimizer (`Adam`), and runs through batches of positive and negative samples. It tweaks the model weights to minimize the loss.
* **`contrastive_loss_cross` (Function)**:
  This is the custom mathematical loss function that drives the contrastive learning. It pushes the network to score positive trajectory states higher than negative trajectory states.
* **`pre_process_data` (Function)**:
  Reads `.pkl` (Pickle) files which contain raw game data. It splits them into positive, negative, and enemy-related datasets.

## Expected Input
The script expects serialized data files containing trajectories and logic states collected from the game.
* **`.pkl` Files** (e.g., `1.pkl`, `2.pkl`): Python Pickle files containing dictionary objects with:
  * `label`: `1` for negative, `2` for positive.
  * `V`: Vectorized numerical representation of the states.
  * `state_expl_agent`: The string/logical representation of the states (e.g., `closeby(agent, door)`).
* **`.pth` Files**: Alternatively, it loads pre-processed PyTorch tensors if they were saved in previous runs (e.g., `P.pth`, `N.pth`, `PS.pth`, `NS.pth`).

## Expected Output
* **Trained Model**: A PyTorch model file (e.g., `waste_my_life_without_repeat.pth`) containing the learned neural network weights.
* **Text Outputs**: Generates `.txt` files (e.g., `output_closeby.txt`, `output_correct_closeby.txt`) containing the original logical state strings mapped alongside the neural network's assigned score (e.g., `output: 0.992`).

## How to Run the Code
1. Open your terminal or command prompt.
2. Navigate to the `Landmark_detection` folder:
   ```bash
   cd Landmark_detection
   ```
3. Run the script:
   ```bash
   python Contrastive_learning.py
   ```
*Note: Depending on whether `file_saved_before` is set to `True` or `False` inside the script, it will either try to parse a `.pkl` file to generate `.pth` files, or directly load existing `.pth` tensor files.*
