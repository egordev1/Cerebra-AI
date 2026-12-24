# Synthesis Uria Origin — bilingual prompt controls
Diagnostic only. Narrow fixed-grammar prompt control passed on initial and fresh seeds; this is not open-language text-to-image, a photo generator, or a release. Own learned plan GRU (51,215 parameters) and continuous flow (716,104 parameters), conventional deterministic 128×128 renderer, no output forcing/repair/retrieval. Synthetic training scenes 5,504; 20,000 optimizer updates, 124.74 optimizer seconds. Fresh test performed zero optimization.

Initial: 32/32 both attributes, 28/32 correct subtype, 28/32 physical, 28/32 visually coherent, 29/32 both attributes visible. Fresh: 32/32 both attributes (16/16 unseen combinations and 16/16 seen), 29/32 subtype, 27/32 physical, 24/32 visually coherent, 31/32 both attributes visible; zero numeric near flags, not proof of no memorization. Fresh test uses the same fixed prompt families with new seeds.

Python, PyTorch 2.4.1 CPU, NumPy, Pillow. Example:
 
    python infer.py --prompt "домик с плоской крышей и пристройкой" --plan-seed 942228 --continuous-seed 842228 --out sample

English grammar: cabin/townhouse/tower/pavilion with flat/gable roof without/with annex. Russian grammar: домик/таунхаус/башня/павильон с плоской/двускатной крышей без пристройки/и пристройкой. Pavilion with annex unsupported and rejected; other out-of-grammar prompts rejected. The tested building types were cabin, townhouse and tower. Every output preserved; no retry or repair.

Local verification on exact original 32-scene batches (initial and fresh): all plans, continuous parameters and both rendered views exactly matched (128 images). The displayed single-seed command reproduced both pixel arrays exactly; continuous parameter max abs difference 2.09e-7 from batch arithmetic. No test manifests, training data, generated arrays/images or held records published.
