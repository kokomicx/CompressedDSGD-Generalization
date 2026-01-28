import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
from torch.utils.data import Dataset, DataLoader

class SimpleTensorDataset(Dataset):
    def __init__(self, data, targets):
        self.data = data
        self.targets = targets
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]

def get_cifar10_raw(data_dir='./data'):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    trainset = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)
    testset = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform)
    return trainset, testset

def partition_data(trainset, n_agents, alpha=100.0, samples_per_agent=None):
    """Partitions data using Dirichlet distribution."""
    targets = np.array(trainset.targets)
    n_classes = 10
    label_dist = np.random.dirichlet([alpha] * n_agents, n_classes)
    class_indices = [np.where(targets == k)[0] for k in range(n_classes)]
    
    agent_indices = [[] for _ in range(n_agents)]
    for k in range(n_classes):
        np.random.shuffle(class_indices[k])
        proportions = label_dist[k]
        counts = (proportions * len(class_indices[k])).astype(int)
        counts[-1] = len(class_indices[k]) - counts[:-1].sum()
        curr = 0
        for i in range(n_agents):
            agent_indices[i].extend(class_indices[k][curr : curr + counts[i]])
            curr += counts[i]

    # Convert to Tensor Lists
    all_data = []
    # Note: Loading all to memory for speed in simulation
    print("Loading data into memory (this may take a moment)...")
    full_loader = DataLoader(trainset, batch_size=1000, shuffle=False)
    X_all, y_all = [], []
    for x, y in full_loader:
        X_all.append(x)
        y_all.append(y)
    X_all = torch.cat(X_all)
    y_all = torch.cat(y_all)

    final_subsets = []
    for i in range(n_agents):
        indices = np.array(agent_indices[i])
        np.random.shuffle(indices)
        
        # Padding logic for small alpha
        required_size = samples_per_agent if samples_per_agent else len(indices)
        if len(indices) < required_size:
            extra = np.random.choice(indices, required_size - len(indices), replace=True)
            indices = np.concatenate([indices, extra])
        else:
            indices = indices[:required_size]
            
        final_subsets.append((X_all[indices], y_all[indices]))
        
    return final_subsets

def get_coupled_data(n_agents, samples_per_agent, alpha=100.0, data_dir='./data'):
    """Generates S and S' differing by exactly one sample."""
    trainset, _ = get_cifar10_raw(data_dir)
    subsets = partition_data(trainset, n_agents, alpha, samples_per_agent)
    
    data_S = []
    data_S_prime = []
    
    for i in range(n_agents):
        X, y = subsets[i]
        data_S.append((X.clone(), y.clone()))
        
        X_p, y_p = X.clone(), y.clone()
        if i == 0: # Perturb agent 0
            X_p[0] = torch.randn_like(X_p[0])
            y_p[0] = (y_p[0] + 1) % 10
        data_S_prime.append((X_p, y_p))
        
    return data_S, data_S_prime