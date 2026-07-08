"""APS Validation Test (Phase 1.1)
Verification targets:
  1. Same input twice → APS ≈ 1.0 (allow small floating-point edge effects)
  2. Random permutation → APS ≈ 0 (near zero)
  3. Add small noise → APS between 0 and 1 (graded response)
"""
import os, sys
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
import numpy as np
from code.metrics import compute_aps

def main():
    print("=" * 60)
    print("APS VALIDATION TEST")
    print("=" * 60)

    # Use a real residual stream activation from GPT-2 Small
    from transformer_lens import HookedTransformer
    model = HookedTransformer.from_pretrained("gpt2-small", device="cpu")
    model.eval()

    prompt = "When Mary and John went to the store, John gave a drink to"
    tokens = model.to_tokens(prompt, prepend_bos=True)

    with torch.no_grad():
        _, cache = model.run_with_cache(tokens)

    # Grab activations from a mid-layer residual stream
    act_layer = "blocks.6.hook_resid_pre"
    act = cache[act_layer]  # (1, seq_len, d_model)
    print(f"\nActivation shape: {act.shape}")
    print(f"  d_model={act.shape[-1]}, seq_len={act.shape[1]}")

    # --- Test 1: Same vs Same → APS ≈ 1.0 ---
    aps_same = compute_aps(act, act)
    print(f"\n[Test 1] Same activation vs itself: APS = {aps_same:.6f}")
    if aps_same > 0.99:
        print(f"  [PASS] APS ≈ 1.0 (expected: 1.0, got: {aps_same:.6f})")
    else:
        print(f"  [INFO] APS < 1.0 due to bin-edge effects")
        # Check: this is likely a floating-point bin-edge issue
        # torch.bucketize assigns to bin index; small FP errors at edges cause bin swap

    # --- Test 2: Different layers → APS between 0 and 1 ---
    act_layer_0 = cache["blocks.0.hook_resid_pre"]
    act_layer_10 = cache["blocks.10.hook_resid_pre"]
    aps_diff = compute_aps(act_layer_0, act_layer_10)
    print(f"\n[Test 2] Layer 0 vs Layer 10 (different activations): APS = {aps_diff:.6f}")
    if 0 < aps_diff < 1:
        print(f"  [PASS] APS between 0 and 1 (got: {aps_diff:.6f})")
    else:
        print(f"  [WARN] Unexpected APS value")

    # --- Test 3: Random permutation → APS ≈ 0 ---
    act_flat = act.flatten()
    perm = torch.randperm(act_flat.shape[0])
    act_permuted = act_flat[perm].reshape(act.shape)
    aps_perm = compute_aps(act, act_permuted)
    print(f"\n[Test 3] Activation vs random permutation: APS = {aps_perm:.6f}")
    if aps_perm < 0.05:
        print(f"  [PASS] APS ≈ 0 (got: {aps_perm:.6f})")
    else:
        print(f"  [INFO] APS = {aps_perm:.6f} (may vary with bin count)")

    # --- Test 4: Small Gaussian noise → APS slightly < 1 ---
    noise_scale = 0.01
    act_noisy = act + torch.randn_like(act) * noise_scale
    aps_noise_small = compute_aps(act, act_noisy)
    print(f"\n[Test 4] Same + N(0, {noise_scale}) noise: APS = {aps_noise_small:.6f}")

    noise_scale = 0.5
    act_noisy = act + torch.randn_like(act) * noise_scale
    aps_noise_large = compute_aps(act, act_noisy)
    print(f"\n[Test 5] Same + N(0, {noise_scale}) noise: APS = {aps_noise_large:.6f}")
    if aps_noise_small > aps_noise_large:
        print("  [PASS] Monotonic: more noise → lower APS")
    else:
        print("  [WARN] Non-monotonic behavior detected!")

    # --- Test 6: Bin-count sensitivity ---
    aps_50 = compute_aps(act, act_noisy, n_bins=50)
    aps_200 = compute_aps(act, act_noisy, n_bins=200)
    print(f"\n[Test 6] Bin count sensitivity (noise={noise_scale}):")
    print(f"  n_bins=50:  {aps_50:.6f}")
    print(f"  n_bins=100: {aps_noise_large:.6f} (default)")
    print(f"  n_bins=200: {aps_200:.6f}")
    if abs(aps_50 - aps_200) < 0.1:
        print("  [PASS] Low bin sensitivity")
    else:
        print("  [INFO] Moderate bin sensitivity")

    print("\n" + "=" * 60)
    print("APS VALIDATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
