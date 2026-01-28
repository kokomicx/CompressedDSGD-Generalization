import sys
import os
import argparse
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import get_cifar10_raw, partition_data, SimpleTensorDataset
from src.agent import ChocoAgent
from src.topology import get_mixing_matrix
from torch.utils.data import DataLoader

def main(args):
    # Setup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join('../logs', f"{timestamp}_perf_{args.levels}")
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Data
    trainset, testset = get_cifar10_raw('../data')
    subsets = partition_data(trainset, args.n_agents, alpha=100.0) # IID for main perf
    train_loaders = [DataLoader(SimpleTensorDataset(*d), batch_size=args.bs, shuffle=True) for d in subsets]
    test_loader = DataLoader(testset, batch_size=100, shuffle=False)
    
    # Init Agents
    agents = [ChocoAgent(i, device) for i in range(args.n_agents)]
    for agent in agents:
        agent.init_optimizer(args.lr)
        
    # Topology
    W = get_mixing_matrix('ring', args.n_agents, device)
    
    # Metrics
    history = {'train_loss': [], 'test_loss': [], 'test_acc': [], 'bits': []}
    total_bits = 0
    
    print(f"Start Training: QSGD-{args.levels}, Gamma={args.gamma}")
    
    for epoch in range(args.epochs):
        epoch_loss = 0
        steps = len(train_loaders[0])
        
        # Adjust LR
        if epoch in [100, 150]:
            for agent in agents:
                for param_group in agent.optimizer.param_groups:
                    param_group['lr'] *= 0.1

        with tqdm(total=steps, desc=f"Ep {epoch}") as pbar:
            iterators = [iter(loader) for loader in train_loaders]
            for _ in range(steps):
                # 1. Local Step
                for i, agent in enumerate(agents):
                    try:
                        x, y = next(iterators[i])
                    except StopIteration:
                        iterators[i] = iter(train_loaders[i])
                        x, y = next(iterators[i])
                    loss = agent.local_step(x, y)
                    epoch_loss += loss
                    
                # 2. Compress
                qs = []
                step_bits = 0
                for agent in agents:
                    q, b = agent.compress_and_update_memory(args.levels)
                    qs.append(q)
                    step_bits += b
                total_bits += step_bits
                
                # 3. Aggregate (All-gather simulation)
                # Need to extract hat_x values to avoid reference issues
                current_hats = [[p.detach() for p in a.hat_x] for a in agents]
                for i in range(args.n_agents):
                    for j in range(args.n_agents):
                        weight = W[i, j].item()
                        if weight > 0:
                            for p_idx, tensor in enumerate(agents[i].w_sum):
                                tensor.add_(current_hats[j][p_idx], alpha=weight)
                                
                # 4. Consensus
                for agent in agents:
                    agent.consensus_step(args.gamma)
                    
                pbar.update(1)
        
        # Evaluation (Consensus Model)
        avg_loss = epoch_loss / (steps * args.n_agents)
        
        # Create virtual average model for testing
        avg_model = copy.deepcopy(agents[0].model)
        for p in avg_model.parameters(): p.data.zero_()
        for agent in agents:
            for p_avg, p_agent in zip(avg_model.parameters(), agent.model.parameters()):
                p_avg.data.add_(p_agent.data, alpha=1.0/args.n_agents)
        
        avg_model.eval()
        test_loss, correct, total = 0, 0, 0
        loss_fn = torch.nn.CrossEntropyLoss()
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                out = avg_model(x)
                test_loss += loss_fn(out, y).item() * y.size(0)
                _, pred = out.max(1)
                correct += pred.eq(y).sum().item()
        
        test_loss /= total
        test_acc = 100. * correct / total
        
        history['train_loss'].append(avg_loss)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        history['bits'].append(total_bits)
        
        print(f" Loss: {avg_loss:.4f} | Test Acc: {test_acc:.2f}%")
        
    # Save
    np.savez(os.path.join(save_dir, 'results.npz'), **history)

import copy
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--levels', type=str, default='64', help='QSGD levels or full')
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--bs', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--n_agents', type=int, default=9)
    args = parser.parse_args()
    main(args)