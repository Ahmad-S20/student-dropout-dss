"""Run every step in order:  python run_all.py"""
import runpy
import time

STEPS = ["01_eda.py", "02_models.py", "03_knn_scratch.py", "04_exp1_scaling.py", "05_exp2_features.py",
         "06_exp3_tuning.py", "07_exp4_threshold.py", "08_final_test_robustness.py"]

for s in STEPS:
    print(f"\n{'=' * 70}\n>>> {s}\n{'=' * 70}")
    t = time.time()
    runpy.run_path(s, run_name="__main__")
    print(f"<<< {s} finished in {time.time() - t:.1f}s")