# Documentation: ILP Text Files

This document explains the purpose of the `.txt` files located in the `Games/ILP/` directory.

In the context of the paper *"LLM-augmented symbolic RL with landmark-based task decomposition"*, **Inductive Logic Programming (ILP)** is used to learn rule-based policies. The ILP engine relies on logic programming structures, predicates, and rules, which are defined and configured through these text files.

## `Games/ILP/` Files Overview

### 1. `neural_preds.txt`
This file defines the **predicates** available in the environment. It acts as the "vocabulary" for both the ILP agent and the LLM (which verifies generated rules against this file).
* **Format**: `predicate_name : arity : argument_types`
* **Example**: `closeby:2:object,object` means the predicate `closeby` takes 2 arguments, both of which are objects. `have_key:1:image` means `have_key` takes 1 argument of type image (used as a global state flag).

### 2. `clauses.txt`
This file contains the **logic rules** (or clauses) that guide the agent's behavior. 
* **Role in the Algorithm**: During the Rule Generation phase (Phase 3 of the paper), the LLM generates rules to reach landmarks. These refined rules are verified and saved into `clauses.txt`. The ILP agent then reads this file to evaluate actions.
* **Format**: Standard Prolog/First-Order Logic rules (`head :- body.`). 
* **Example**: `right_go_to_coin(X):-on_left(O1,O2),type(O1,agent),type(O2,coin),not_have_all_coin(X).` This rule indicates the agent should go right to reach the coin if the agent is to the left of the coin and doesn't have all the coins yet.

### 3. `consts.txt`
This file defines the **constants** or entities that populate the logic space in the game environment.
* **Role**: ILP needs to know exactly what entities exist to ground its logic formulas. 
* **Format**: `type_name : entity1, entity2, ...`
* **Example**: It lists the variables representing objects (`obj1` through `obj8`), the valid categories for types (`agent`, `key`, `door`, `enemy`, `coin`, `flag`), and global references (`img`).

### 4. `bk.txt`
This file stands for **Background Knowledge**.
* **Role**: In ILP frameworks, background knowledge provides fixed, undeniable facts about the environment that don't change from state to state (like static geometry or fixed rules). 
* Currently, this file is empty in the repository, meaning the agent infers all necessary state dynamics from `clauses.txt` and the neural network environment observations, without needing hardcoded background assumptions.
