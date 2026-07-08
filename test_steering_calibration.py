"""
Steering Strength Calibration (Phase 1.2)
Sweep steering_strength across layers to find effective range.
Hypothesis: unit-norm steering (strength=1.0) is too small relative
to residual stream norms (typical values: 10-100) -> no effect.

Tests: strength in {1, 5, 10, 50, 100, 200} at early/mid/late layers.
"""
import os, sys, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
import numpy as np
from code.circuits import get_circuit
from code.metrics import compute_behavioral_drop, compute_aps
from code.experiment import ExperimentRunner


def main():
    print("=" * 60)
    print("STEERING STRENGTH CALIBRATION")
    print("=" * 60)

    runner = ExperimentRunner(model_name="gpt2-small", device="cpu", seed=42)
    n_layers = runner.model.cfg.n_layers

    # Test at 3 representative layers + sweep strengths
    test_layers = [2, 6, 10]
    strengths = [1, 5, 10, 50, 100, 200]

    # Load IOI circuit
    prompts = get_circuit("ioi")
    n_prompts = len(prompts)

    # Precompute caches
    clean_cache_list, corrupt_cache_list = [], []
    clean_logits_list, corrupt_logits_list = [], []
    target_tokens = []

    for clean_prompt, corrupt_prompt, answer in prompts:
        ct = runner.model.to_tokens(clean_prompt, prepend_bos=True)
        xt = runner.model.to_tokens(corrupt_prompt, prepend_bos=True)
        aid = runner.model.to_tokens(answer, prepend_bos=False)[0]
        target_tokens.append(aid[0].item())
        with torch.no_grad():
            lc, cc = runner.model.run_with_cache(ct)
            lx, cx = runner.model.run_with_cache(xt)
            clean_logits_list.append(lc)
            corrupt_logits_list.append(lx)
            clean_cache_list.append(cc)
            corrupt_cache_list.append(cx)

    print(f"\n  {len(prompts)} prompts, {n_layers} layers")
    print(f"  Steering strengths: {strengths}")
    print(f"  Test layers: {test_layers}")

    # Per layer: compute steering direction then test at each strength
    results = {}
    for layer in test_layers:
        hook_name = f"blocks.{layer}.hook_resid_pre"
        print(f"\n--- Layer {layer} ---")

        # Compute steering direction (difference-in-means)
        all_clean = torch.stack([
            clean_cache_list[j][hook_name][0, -1, :] for j in range(n_prompts)
        ])
        all_corrupt = torch.stack([
            corrupt_cache_list[j][hook_name][0, -1, :] for j in range(n_prompts)
        ])
        steer_dir = all_corrupt.mean(dim=0) - all_clean.mean(dim=0)
        steer_norm = steer_dir.norm().item()
        print(f"  Steering direction norm: {steer_norm:.4f}")
        print(f"  Residual stream avg norm: {all_clean.norm(dim=1).mean().item():.2f}")

        layer_results = {}
        for strength in strengths:
            drops = []
            for p_idx in range(n_prompts):
                ct = runner.model.to_tokens(prompts[p_idx][0], prepend_bos=True)
                ti = target_tokens[p_idx]
                clean_act = clean_cache_list[p_idx][hook_name]
                corrupt_act = corrupt_cache_list[p_idx][hook_name]

                dir_normed = steer_dir / (steer_dir.norm() + 1e-8)

                def _steer_hook(a, d=dir_normed, s=strength, **kw):
                    a[0, -1, :] += s * d.to(a.device)
                    return a

                runner.model.reset_hooks()
                runner.model.add_hook(hook_name, _steer_hook)
                with torch.no_grad():
                    int_logits = runner.model(ct)
                runner.model.reset_hooks()

                bdrop = compute_behavioral_drop(
                    clean_logits_list[p_idx], int_logits, ti
                )
                drops.append(bdrop)

            mean_drop = np.mean(drops)
            std_drop = np.std(drops)
            layer_results[str(strength)] = {
                "behavioral_drop_mean": float(mean_drop),
                "behavioral_drop_std": float(std_drop),
                "n_samples": len(drops),
            }
            print(f"  strength={strength:4d}: drop={mean_drop:.6f} +/- {std_drop:.6f}")

        results[str(layer)] = layer_results

    # Save results
    out_path = "results/steering_calibration.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY: Effective range")
    print("=" * 60)
    for layer in test_layers:
        lr = results[str(layer)]
        ok = False
        for s in strengths:
            d = lr[str(s)]["behavioral_drop_mean"]
            if d > 0.1:
                print(f"  Layer {layer}: strength={s} -> drop={d:.4f} [EFFECTIVE]")
                ok = True
                break
        if not ok:
            print(f"  Layer {layer}: NO strength produced measurable effect")
    print("\n[DONE]")


if __name__ == "__main__":
    main()
