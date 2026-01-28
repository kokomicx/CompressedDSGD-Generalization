import torch
import numpy as np

def qsgd_compress(tensor: torch.Tensor, levels: int, rng_gen: torch.Generator = None) -> tuple[torch.Tensor, float]:
    """
    QSGD Compression Operator.
    Args:
        tensor: Input tensor.
        levels: Number of quantization levels. If 'full', returns identity.
        rng_gen: Torch generator for reproducible noise (crucial for stability analysis).
    Returns:
        compressed_tensor: The compressed tensor.
        bits: Estimated communication cost in bits.
    """
    # Handle 'full' precision case
    if str(levels) == 'full':
        return tensor.clone(), tensor.numel() * 32

    norm = torch.norm(tensor)
    if norm < 1e-9:
        return torch.zeros_like(tensor), 0
    
    abs_tensor = tensor.abs()
    scaled_tensor = abs_tensor / (norm + 1e-16) * levels
    floor_val = torch.floor(scaled_tensor)
    prob = scaled_tensor - floor_val
    
    # Generate mask using specific generator if provided (for coupled simulation)
    if rng_gen is not None:
        rand_val = torch.rand(tensor.shape, generator=rng_gen, device=tensor.device)
    else:
        rand_val = torch.rand_like(tensor)
        
    mask = rand_val < prob
    quantized_int = floor_val + mask.float()
    
    sign = torch.sign(tensor)
    compressed = norm * sign * (quantized_int / levels)
    
    # Estimate bits: 32 (norm) + d * (1 (sign) + log2(s) (level))
    bits = 32 + tensor.numel() * (1 + np.log2(levels + 1))
    
    return compressed, bits