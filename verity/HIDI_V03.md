# Synthesis Hidi 0.3 — cautious critic

Experimental local 24,674-parameter Lumina exact-operation/context-binding classifier. Same previous heldout family definitions, trained V15–V18 only on train groups (373 rows/12 families), V19 dev65/4, V20 audit84/5. No normalized prompt overlap between split groups. Later-version audit, not prospective new family. Higher loss penalty on false passes; epoch4 selected on dev. Raw same V20 accuracy 67/84=79.8% vs v0.2 62/84=73.8% and always-fail65/84=77.4%; false-pass raw17 vs22. Dev-only thresholds: failure0.8, pass-like>1; 38 true failures flagged, 46 abstain, zero false certification observed. No pass certification and no calibrated probability guarantee. Real tests mandatory. Same policy applied to v0.2 accepted48/84, including3 false passes. 0.70 earlier threshold accepted75/84,14 false pass-like. Small data, overfit after epoch4; don't claim 100% accuracy.

## Paired audit

`verify_counterfactual.py <directory_with_verified_reports>` reads independent reports only, does not execute generated code. Lexia stage1 same code and integer inputs checked 32/32, original exact32, swapped-language exact0, paired exact0. Lumina V20 input-swap test37 pairs, original1, swapped0, both exact0, rank-only3. Ranking and original prompt success must not be used as evidence of general reasoning. RuBQ96 direct/followup rows 1 exact, outside learned task scope.

Private archive contains actual weights, dataset, metrics and graph. Use `predict_hidi_v03.py` stdin JSON with operation or binding prompt/context/output. Unverified reference/label does not influence score or create explanation. Existing Lexia head and guard remain; no deployment or changes to main/training jobs.
