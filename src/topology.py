import torch
import numpy as np

def get_mixing_matrix(topology: str, n: int, device='cpu') -> torch.Tensor:
    """Generates a doubly stochastic mixing matrix W."""
    W = torch.zeros((n, n))
    
    if topology == 'ring':
        for i in range(n):
            W[i, i] = 1/3
            W[i, (i - 1) % n] = 1/3
            W[i, (i + 1) % n] = 1/3
            
    elif topology == 'fully_connected':
        W = torch.ones((n, n)) / n
        
    elif topology == 'grid':
        side = int(np.sqrt(n))
        weight = 1.0 / 5.0
        for i in range(n):
            r, c = divmod(i, side)
            neighbors = [
                ((r - 1) % side) * side + c, ((r + 1) % side) * side + c,
                r * side + ((c - 1) % side), r * side + ((c + 1) % side)
            ]
            W[i, i] = weight
            for neighbor in neighbors:
                if neighbor < n: W[i, neighbor] += weight
            W[i, :] = W[i, :] / W[i, :].sum() # Normalize
            
    elif topology == 'exponential':
        adj = {i: set([i]) for i in range(n)}
        for i in range(n):
            k = 0
            while (1 << k) < n:
                target = (i + (1 << k)) % n
                adj[i].add(target)
                adj[target].add(i)
                k += 1
        max_degree = max([len(adj[i]) for i in range(n)])
        for i in range(n):
            for neighbor in adj[i]:
                W[i, neighbor] = 1.0 / max_degree
            W[i, i] += 1.0 - torch.sum(W[i, :])
    else:
        raise ValueError(f"Unknown topology: {topology}")
        
    return W.to(device)