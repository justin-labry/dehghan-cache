#!/usr/bin/env python3
"""
Create sample NPZ file for testing analyze_npz.py
"""

import numpy as np

# Create sample data
n_contents = 100
np.random.seed(42)

# Content IDs (1-100)
content_ids = np.arange(1, n_contents + 1, dtype=np.int32)

# Cache hit ratios (following Zipf-like distribution)
hit_ratios = 1.0 / (content_ids ** 0.8)
hit_ratios = hit_ratios / np.max(hit_ratios) * 0.9  # Normalize to max 0.9
hit_ratios += np.random.normal(0, 0.05, n_contents)  # Add some noise
hit_ratios = np.clip(hit_ratios, 0.01, 0.99)  # Keep in valid range

# Request counts (Zipf distribution)
request_counts = (1000 / (content_ids ** 0.8)).astype(np.int32)

# Hit counts
hit_counts = (request_counts * hit_ratios).astype(np.int32)

# Utilities (simple LRU-like utility: w * log(1-h))
weights = 1.0 / content_ids  # Simple weight distribution
sizes = np.ones(n_contents)  # All size 1
utilities = -weights * sizes / np.log(1 - hit_ratios + 1e-9)

# Calculate summary statistics
mean_cache_hit_ratio = np.mean(hit_ratios)
total_utility = np.sum(utilities)

# Save to NPZ file
np.savez('sample_results.npz',
         is_=content_ids,
         hit_probs=hit_ratios,
         hit_probs_utility=utilities,
         request_counts=request_counts,
         hit_counts=hit_counts,
         mean_cache_hit_ratio=mean_cache_hit_ratio,
         total_utility=total_utility)

print("Sample NPZ file created: sample_results.npz")
print(f"Contents: {n_contents}")
print(f"Mean cache hit ratio: {mean_cache_hit_ratio:.4f}")
print(f"Total utility: {total_utility:.4f}")

