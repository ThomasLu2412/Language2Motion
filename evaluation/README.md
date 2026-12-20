# Experimental evidence

The historical experiment records are preserved here. The separate [release verification](release-validation.json) records the portable checkout smoke test.

- `nlp-training-curves.csv` has the recorded development progression. T0 did not log per-epoch loss. T1/T2 have their own loss fields and should not be used to fill the gap in T0.
- `nlp-fair-ablation.csv` compares rule-only, neural path and hybrid at fixed T0 + E-final. The five regression sets were used during development.
- `raw/independent-40-before.json` is the original 40-command independent diagnostic on E-final. Its recurrence with the numeric enhancement is a regression result in `raw/numeric-freeze.json`.
- `motion-fusion-seams.csv` and `raw/fusion-24.json` retain source, unfused and fused comparisons across 24 generations. `fusion-windows-144.csv` contains all six window settings for each of these trials. No new diffusion run was used to compare the windows.
- `raw/adaptive-13-raw.json`, `raw/adaptive-13-quality.json` and `ending-turn-heading.csv` report the Interactive endpoint study, and `raw/chairs-geometry.json` stores the method-specific geometric collision proxy.
- The [motion-library index](../configs/motion-index.json) is the canonical copy of the library inventory.
- `fixtures/` contains frozen prompt and plan data for the direct and replace-dispatch regression evaluator. `evaluate_plans.py` uses runtime assets through explicit options and does not run diffusion.

Rates use the denominators described in [the experiment report](../docs/07-experiments.md). A generated edit can fail to match its text, and kinematic clearance is not evidence of dynamic feasibility.
