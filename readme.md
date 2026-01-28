# Stability Ablation Experiments for Decentralized SGD

This repository contains the experimental code used to verify the theoretical findings regarding the **Algorithmic Stability** of **Compressed Decentralized SGD (Choco-SGD)**.

The script performs **Coupled Simulations** to empirically measure the model divergence ($\mathbb{E}\|\theta - \theta'\|^2$) under various system configurations, validating the impact of compression fidelity, consensus step size, network topology, and system scale.

## 📂 Project Structure

The code is organized as follows:

```text
Decentralized-Learning-Project/
├── data/                     
├── logs/                     
├── src/                       # Core source code
│   ├── agent.py               # Choco-SGD agent logic (Local Step, Compression, Consensus)
│   ├── compression.py         # QSGD compression operator
│   ├── data_loader.py         # Coupled data generator (S and S')
│   ├── models.py              # ResNet-20 architecture
│   └── topology.py            # Graph topology generator (Ring, Grid, Exponential, etc.)
└── scripts/                   # Execution scripts
    └── run_stability_ablation.py  # [Main Entry] Stability verification script
```

## 🛠️ Key Features

The script `run_stability_ablation.py` is designed to isolate and verify the impact of four key parameters on algorithmic stability:

1.  **Compression Fidelity ($\omega$):** Validates how quantization levels (e.g., 2-bit vs. 8-bit) affect model divergence.
2.  **Consensus Step Size ($\gamma$):** Investigates the dual role of $\gamma$ in noise injection and consensus attraction.
3.  **Network Topology ($\rho$):** Compares stability across Ring, Grid, Exponential, and Fully Connected graphs.
4.  **Number of Agents ($m$):** Analyzes the scalability and averaging effects of the system size.

### Technical Highlight: Coupled Simulation
To accurately measure stability in a non-convex landscape, this code implements a **Strictly Coupled Simulation Protocol**:
*   Two parallel training worlds (World $S$ and World $S'$) are executed simultaneously.
*   The datasets for $S$ and $S'$ differ by **exactly one sample** on the first agent.
*   **Randomness Synchronization:** The code enforces identical random seeds for mini-batch sampling and quantization masks across both worlds at every step. This ensures that any observed divergence is caused solely by the data perturbation, not by intrinsic stochastic noise.

## 🚀 Usage

### Requirements
*   Python 3.8+
*   PyTorch, torchvision
*   NumPy, Matplotlib, Tqdm

### Running Experiments

Run the following commands from the project root directory. Use the `--mode` argument to select the specific ablation study.

#### 1. Verify Impact of Compression ($\omega$)
Compares Full Precision, QSGD-256 (8-bit), QSGD-16 (4-bit), and QSGD-4 (2-bit).
```bash
python scripts/run_stability_ablation.py --mode verify_omega
```

#### 2. Verify Impact of Consensus Step Size ($\gamma$)
Fixes compression to QSGD-4 and varies $\gamma \in \{0.01, 0.05, 0.1, 0.5\}$.
```bash
python scripts/run_stability_ablation.py --mode verify_gamma
```

#### 3. Verify Impact of Topology ($\rho$)
Compares Ring, Grid, Exponential, and Fully Connected topologies.
```bash
python scripts/run_stability_ablation.py --mode verify_topology
```

#### 4. Verify Impact of Number of Agents ($m$)
Compares system sizes of $m \in \{5, 10, 20, 50\}$.
```bash
python scripts/run_stability_ablation.py --mode verify_agents
```

## 📊 Output

Results are automatically saved in the `logs/` directory. A new folder named with the **current timestamp** is created for each run to prevent overwriting.

**Generated Files:**
*   `stability_{mode}.png`: The plotted stability divergence curves (log-scale).
*   `diff_{param}_{val}.npy`: Raw NumPy arrays containing the divergence history for each setting (useful for re-plotting).

## 📝 Configuration

To adjust hyperparameters (e.g., Learning Rate, Batch Size, Epochs), modify the `DEFAULT_ARGS` and `ABLATION_CONFIGS` dictionaries at the top of `scripts/run_stability_ablation.py`.

```python
DEFAULT_ARGS = {
    'lr': 0.05,
    'bs': 32,
    'epochs': 10,             # Short epochs are sufficient for stability divergence to manifest
    'samples_per_agent': 1000,
    # ...
}
```
```