import sys
import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import copy
from tqdm import tqdm
from datetime import datetime

# 确保能找到 src 目录
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import get_coupled_data
from src.agent import ChocoAgent
from src.topology import get_mixing_matrix

# ==========================================
# 1. 实验配置定义 (Configuration)
# ==========================================
DEFAULT_ARGS = {
    'lr': 0.05,
    'bs': 32,
    'epochs': 10,             # Stability 实验不需要跑太久，早期趋势明显即可
    'samples_per_agent': 1000,# 数据量不需太大
    'alpha': 100.0,           # 默认 IID
    'base_n_agents': 10,      # 默认节点数
    'base_topology': 'ring',  # 默认拓扑
    'base_gamma': 0.1,        # 默认共识步长
    'base_level': '4'         # 默认压缩 (QSGD-4/2-bit) 用来放大噪声以便观察
}

# 定义四种消融实验的参数网格
ABLATION_CONFIGS = {
    # 实验 1: 压缩保真度 (omega)
    'verify_omega': {
        'vary': 'levels',
        'values': ['full', 256, 16, 4], 
        'fixed': {'gamma': 0.1, 'topology': 'ring', 'n_agents': 10},
        'xlabel': 'Iterations',
        'title': r'Impact of Compression Fidelity ($\omega$)'
    },
    # 实验 2: 共识步长 (gamma)
    'verify_gamma': {
        'vary': 'gamma',
        'values': [0.01, 0.05, 0.1, 0.5],
        'fixed': {'levels': 4, 'topology': 'ring', 'n_agents': 10},
        'xlabel': 'Iterations',
        'title': r'Impact of Consensus Step Size ($\gamma$)'
    },
    # 实验 3: 拓扑结构 (rho)
    'verify_topology': {
        'vary': 'topology',
        'values': ['ring', 'grid', 'exponential', 'fully_connected'],
        'fixed': {'levels': 4, 'gamma': 0.1, 'n_agents': 16}, # 使用16以适配 Grid (4x4)
        'xlabel': 'Iterations',
        'title': r'Impact of Topology Spectral Gap ($\rho$)'
    },
    # 实验 4: 节点数量 (m)
    'verify_agents': {
        'vary': 'n_agents',
        'values': [5, 10, 20, 50],
        'fixed': {'levels': 4, 'gamma': 0.1, 'topology': 'ring'},
        'xlabel': 'Iterations',
        'title': r'Impact of Number of Agents ($m$)'
    }
}

# ==========================================
# 2. 核心仿真引擎 (Simulation Engine)
# ==========================================
def run_coupled_simulation(run_config, device):
    """
    运行单次耦合仿真 (Coupled Simulation)
    Args:
        run_config: 包含本次运行所有参数的字典
    Returns:
        diff_history: list of floats (stability divergence over time)
    """
    n_agents = run_config['n_agents']
    levels = run_config['levels']
    gamma = run_config['gamma']
    topology = run_config['topology']
    
    # A. 准备耦合数据 (Coupled Data)
    # data_S 和 data_S_prime 仅差 Agent 0 的一个样本
    data_S, data_S_prime = get_coupled_data(
        n_agents=n_agents, 
        samples_per_agent=DEFAULT_ARGS['samples_per_agent'], 
        alpha=DEFAULT_ARGS['alpha'],
        data_dir='../data'
    )
    
    # B. 初始化 Agents (共享初始模型)
    agents_S = [ChocoAgent(i, device) for i in range(n_agents)]
    agents_Sp = [ChocoAgent(i, device) for i in range(n_agents)]
    
    # 强制同步初始权重
    init_state = agents_S[0].model.state_dict()
    for i in range(n_agents):
        agents_S[i].model.load_state_dict(init_state)
        agents_Sp[i].model.load_state_dict(init_state)
        # 初始化 Choco Buffer
        agents_S[i].init_optimizer(DEFAULT_ARGS['lr'])
        agents_Sp[i].init_optimizer(DEFAULT_ARGS['lr'])

    # C. 生成拓扑矩阵
    W = get_mixing_matrix(topology, n_agents, device)
    
    # D. 训练循环 (Strictly Coupled Randomness)
    diff_history = []
    
    # 预生成随机种子，确保 S 和 S' 的 Mini-batch 和 压缩掩码 一致
    num_batches = DEFAULT_ARGS['samples_per_agent'] // DEFAULT_ARGS['bs']
    total_steps = DEFAULT_ARGS['epochs'] * num_batches
    step_seeds = torch.randint(0, 100000, (total_steps,)).tolist()
    global_step = 0
    
    # 进度条
    pbar_desc = f"Run: L={levels}, G={gamma}, N={n_agents}, T={topology}"
    
    for epoch in range(DEFAULT_ARGS['epochs']):
        for b in range(num_batches):
            seed = step_seeds[global_step]
            global_step += 1
            
            # --- 1. Local Step (Coupled Sampling) ---
            start = b * DEFAULT_ARGS['bs']
            end = min((b+1) * DEFAULT_ARGS['bs'], DEFAULT_ARGS['samples_per_agent'])
            
            for i in range(n_agents):
                # World S
                X, y = data_S[i]
                agents_S[i].local_step(X[start:end], y[start:end])
                
                # World S'
                X_p, y_p = data_S_prime[i]
                agents_Sp[i].local_step(X_p[start:end], y_p[start:end])
            
            # --- 2. Compression (Coupled Noise) ---
            # 关键：使用相同的随机种子生成压缩掩码
            for i in range(n_agents):
                rng_S = torch.Generator(device=device).manual_seed(seed + i)
                agents_S[i].compress_and_update_memory(levels, rng_S)
                
                rng_Sp = torch.Generator(device=device).manual_seed(seed + i)
                agents_Sp[i].compress_and_update_memory(levels, rng_Sp)
                
            # --- 3. Aggregation (Generic Topology) ---
            # 提取 hat_x 用于加权求和
            hats_S = [[p.detach() for p in a.hat_x] for a in agents_S]
            hats_Sp = [[p.detach() for p in a.hat_x] for a in agents_Sp]
            
            for i in range(n_agents):
                # 聚合 World S
                for j in range(n_agents):
                    w = W[i, j].item()
                    if w > 0:
                        for p_idx, t in enumerate(agents_S[i].w_sum):
                            t.add_(hats_S[j][p_idx], alpha=w)
                # 聚合 World S'
                for j in range(n_agents):
                    w = W[i, j].item()
                    if w > 0:
                        for p_idx, t in enumerate(agents_Sp[i].w_sum):
                            t.add_(hats_Sp[j][p_idx], alpha=w)
            
            # --- 4. Consensus Update ---
            for i in range(n_agents):
                agents_S[i].consensus_step(gamma)
                agents_Sp[i].consensus_step(gamma)
                
            # --- 5. Measure Stability Diff ---
            # Diff = 1/m * Sum ||x_i - x'_i||^2
            total_diff = 0.0
            for i in range(n_agents):
                for p1, p2 in zip(agents_S[i].model.parameters(), agents_Sp[i].model.parameters()):
                    total_diff += torch.sum((p1 - p2)**2).item()
            
            diff_history.append(total_diff / n_agents)
            
    return diff_history

# ==========================================
# 3. 主程序与绘图
# ==========================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, required=True, 
                        choices=ABLATION_CONFIGS.keys(),
                        help='Choose ablation mode')
    args = parser.parse_args()
    
    config = ABLATION_CONFIGS[args.mode]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建日志目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"../logs/{timestamp}_{args.mode}"
    os.makedirs(save_dir, exist_ok=True)
    print(f"=== Starting Ablation: {args.mode} ===")
    print(f"Results will be saved to: {save_dir}")
    
    results = {}
    
    # 遍历变量 (Iterate over variable parameter)
    vary_key = config['vary']
    fixed_params = config['fixed']
    
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(10, 6))
    
    for val in tqdm(config['values'], desc="Ablation Progress"):
        # 1. 构建本次运行的参数
        run_config = fixed_params.copy()
        run_config[vary_key] = val
        
        # 2. 运行仿真
        # 对于非变量参数，如果不在 fixed 里，使用默认值
        if 'levels' not in run_config: run_config['levels'] = DEFAULT_ARGS['base_level']
        if 'gamma' not in run_config: run_config['gamma'] = DEFAULT_ARGS['base_gamma']
        if 'topology' not in run_config: run_config['topology'] = DEFAULT_ARGS['base_topology']
        if 'n_agents' not in run_config: run_config['n_agents'] = DEFAULT_ARGS['base_n_agents']
        
        diffs = run_coupled_simulation(run_config, device)
        results[str(val)] = diffs
        
        # 3. 实时绘图添加
        label_str = f"{vary_key}={val}"
        if vary_key == 'levels': label_str = f"QSGD-{val}"
        plt.plot(diffs, label=label_str, linewidth=2)
        
        # 4. 保存中间数据
        np.save(os.path.join(save_dir, f"diff_{vary_key}_{val}.npy"), diffs)

    # Finalize Plot
    plt.title(config['title'], fontsize=14)
    plt.xlabel(config['xlabel'], fontsize=12)
    plt.ylabel(r"Stability Divergence $\mathbb{E}\|\theta - \theta'\|^2$", fontsize=12)
    plt.yscale('log') # 稳定性通常看对数坐标
    plt.legend(fontsize=12)
    plt.grid(True, which="both", ls="-", alpha=0.3)
    
    plot_path = os.path.join(save_dir, f"stability_{args.mode}.png")
    plt.savefig(plot_path, dpi=300)
    print(f"\nExperiment finished. Plot saved to {plot_path}")

if __name__ == '__main__':
    main()