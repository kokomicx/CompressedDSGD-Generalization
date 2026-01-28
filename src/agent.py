import torch
import torch.nn as nn
import torch.optim as optim
import copy
from .compression import qsgd_compress
from .models import ResNet20

class ChocoAgent:
    def __init__(self, agent_id, device):
        self.id = agent_id
        self.device = device
        self.model = ResNet20().to(device)
        # Choco Buffers
        self.hat_x = [p.data.clone().detach() for p in self.model.parameters()]
        self.w_sum = [torch.zeros_like(p) for p in self.model.parameters()]
        
        # Optimizer (SGD)
        self.optimizer = None # Initialized later
        
    def init_optimizer(self, lr, momentum=0.9, weight_decay=1e-4):
        self.optimizer = optim.SGD(self.model.parameters(), lr=lr, 
                                   momentum=momentum, weight_decay=weight_decay)

    def local_step(self, X_batch, y_batch):
        """Standard SGD update on local data."""
        self.model.train()
        X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
        
        self.optimizer.zero_grad()
        output = self.model(X_batch)
        loss = nn.CrossEntropyLoss()(output, y_batch)
        loss.backward()
        
        # Gradient Clipping (Crucial for low-bit stability)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        return loss.item()

    def compress_and_update_memory(self, levels, rng_gen=None):
        """Generates q = C(x - hat_x) and updates hat_x."""
        q_list = []
        bits = 0
        with torch.no_grad():
            for i, p in enumerate(self.model.parameters()):
                diff = p.data - self.hat_x[i]
                q, b = qsgd_compress(diff, levels, rng_gen)
                self.hat_x[i].add_(q)
                q_list.append(q)
                bits += b
        return q_list, bits

    def consensus_step(self, gamma):
        """x <- x + gamma * (w_sum - hat_x)"""
        with torch.no_grad():
            for i, p in enumerate(self.model.parameters()):
                consensus_update = self.w_sum[i] - self.hat_x[i]
                # Stability Check
                if torch.isnan(consensus_update).any():
                     consensus_update.zero_()
                torch.clamp_(consensus_update, -0.1, 0.1)
                
                p.data.add_(consensus_update, alpha=gamma)
                self.w_sum[i].zero_() # Reset for next round