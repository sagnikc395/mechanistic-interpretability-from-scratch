"""
Mechanistic Interpretability from Scratch: Find the Induction Circuit in a Tiny GPT

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - make_batch
import torch


def make_batch(B, gen, V=32, T=48, nmin=6, nmax=24):
    # TODO: random tokens, random repeat length per row, copy the prefix once
    tokens = torch.randint(0,V,(B,T),generator=gen)

    n = torch.randint(nmin,nmax+1,(B,),generator=gen)

    for i in range(B):
        ni = int(n[i].item())
        tokens[i,ni:2*ni] = tokens[i,:ni]
    
    return tokens,n

