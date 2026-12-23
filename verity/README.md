# Synthesis Verity 0.1

Isolated experimental critic, NOT a production model. Rules inspect verified report structure for Lumina/Uria/Lexia; no execution or edits. A separately learned 24,707-parameter Lexia triage MLP estimates compile/semantic failure or nominal pass from prompt+raw code only. Its genuine V13 heldout 60 examples/21 disjoint families yielded 48/60 accuracy (80%) vs 25/60 majority (41.7%). 4 bad results were mistakenly predicted as passes. Native compiler and stronger tests remain mandatory. No learned image/dialogue critic yet.

## Run

```
node test.cjs
node verity.cjs < corpus.json
```

Full archived evidence, compact row dataset, trained weights and measured learning curves are provided separately in the project owner's private archive. To use the learned critic, put `lexia_critic_weights.npz` next to `predict_lexia.py` and feed JSON `{prompt,output,language}` via stdin. To train, `python train_lexia_critic.py` with the archived `lexia_rows.json`; NumPy only. All data from verified historical run logs, prompt-family and version-disjoint splits. No model output is executed. Do not autodeploy based on these classifications.
