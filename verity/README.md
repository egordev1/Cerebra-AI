# Synthesis Hidi 0.1

Formerly named Synthesis Verity 0.1. Historical branch and weights preserved; `verity/` folder and CLI filenames remain stable for compatibility. No metrics changed merely because of the name.

Isolated experimental critic, NOT a production model. Rules inspect verified report structure for Lumina/Uria/Lexia; no execution or edits. A separately learned 24,707-parameter Lexia triage MLP estimates compile/semantic failure or nominal pass from prompt+raw code only. Its genuine V13 heldout 60 examples/21 disjoint families yielded 48/60 accuracy (80%) vs 25/60 majority (41.7%). 4 bad results were mistakenly predicted as passes. Native compiler and stronger tests remain mandatory. No learned image/dialogue critic yet.

## Run

```
node test.cjs
node verity.cjs < corpus.json
```

Full archived evidence, compact row dataset, trained weights and measured learning curves are provided separately in the project owner's private archive. To use the learned critic, put `lexia_critic_weights.npz` next to `predict_lexia.py` and feed JSON `{prompt,output,language}` via stdin. To train, `python train_lexia_critic.py` with the archived `lexia_rows.json`; NumPy only. All data from verified historical run logs, prompt-family and version-disjoint splits. No model output is executed. Do not autodeploy based on these classifications.

## Supervision and calibration

Predictions require separate evidence and real native tests; no automatic promotion. A temporary nested calibration experiment (216 fit rows/39 families,30 calibration/8,36 unused audit/6) selected a pass-score threshold 0.50 on calibration only. All 36 unused audit cases were failures; no predicted passes before or after thresholding, and 29/36 correct error labels. This demonstrates no threshold improvement and cannot measure true-pass sensitivity. Do not compare this score as a new overall accuracy against prior V13. Keep original saved weights pending a balanced independent test.
