"""
Small-scale logic verification test.
Runs GPT-2 Small on IOI circuit with 1 seed, 2 prompts.
Verifies:
  1. Mean ablation != activation patching (bug fix confirmed)
  2. All 6 methods produce valid outputs
  3. No NaN/inf values
"""
import os, sys, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from code.experiment import ExperimentRunner

def main():
    print("=" * 60)
    print("SMALL-SCALE VERIFICATION TEST")
    print("=" * 60)

    # Use GPT-2 Small (12 layers, fast on CPU)
    runner = ExperimentRunner(
        model_name="gpt2-small",
        device="cpu",
        seed=42,
        data_dir="results",
    )
    print(f"\nModel: {runner.model_name}")
    print(f"Layers: {runner.model.cfg.n_layers}")
    print(f"d_model: {runner.model.cfg.d_model}")

    # Run just IOI circuit with 1 seed, 2 prompts (minimal test)
    print("\n--- Running IOI circuit (2 prompts, 1 seed) ---")
    result = runner.run_circuit(
        circuit_name="ioi",
        seeds=[42],
    )

    # Verify structure
    layers = sorted(result.keys(), key=int)
    print(f"\nLayers computed: {len(layers)}")
    if len(layers) == runner.model.cfg.n_layers:
        print("  [PASS] All layers computed")
    else:
        print(f"  [FAIL] Expected {runner.model.cfg.n_layers}, got {len(layers)}")

    # Verify mean ablation != activation patching
    print("\n--- Verification: Mean Ablation vs Activation Patching ---")
    diffs = []
    for l in layers:
        m_drop = result[l]["mean_ablation"]["behavioral_drop"]
        p_drop = result[l]["activation_patching"]["behavioral_drop"]
        diff = abs(m_drop - p_drop)
        diffs.append(diff)
        if diff > 0.001:
            print(f"  Layer {l}: mean={m_drop:.6f} vs patch={p_drop:.6f}  diff={diff:.6f} [DIFFERENT - OK]")

    max_diff = max(diffs)
    mean_diff = sum(diffs) / len(diffs)
    if max_diff > 0.001:
        print(f"\n  [PASS] Bug fix confirmed: max diff = {max_diff:.6f}, mean diff = {mean_diff:.6f}")
    else:
        print(f"\n  [WARN] Bug may persist: max diff = {max_diff:.6f}")
        print("  Check mean computation in experiment.py")

    # Verify zero ablation saturation
    print("\n--- Verification: Zero Ablation Saturation ---")
    for l in layers:
        z_drop = result[l]["zero_ablation"]["behavioral_drop"]
        if z_drop < 0.99:
            print(f"  Layer {l}: zero_ablation drop = {z_drop:.6f} [NOT saturated]")
        else:
            pass  # expected saturation

    # Verify no NaN/inf
    print("\n--- Verification: Data Integrity ---")
    all_clean = True
    for l in layers:
        for m in ExperimentRunner.METHODS:
            for metric in ["behavioral_drop", "aps"]:
                val = result[l][m][metric]
                if val is None or val != val or abs(val) == float("inf"):
                    print(f"  [FAIL] Layer {l}, {m}, {metric} = {val}")
                    all_clean = False
    if all_clean:
        print("  [PASS] No NaN, None, or inf values found")

    # Print summary for all methods
    print("\n--- Summary ---")
    for method in ExperimentRunner.METHODS:
        drops = [result[l][method]["behavioral_drop"] for l in layers]
        aps = [result[l][method]["aps"] for l in layers]
        n_imp = sum(1 for d in drops if d > 0.3)
        print(f"  {method:22s}  drop={sum(drops)/len(drops):.3f}  aps={sum(aps)/len(aps):.3f}  important={n_imp}/{len(layers)}")

    print("\n[TEST COMPLETE]")

if __name__ == "__main__":
    main()
