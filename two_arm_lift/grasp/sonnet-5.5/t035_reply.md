HYPOTHESIS: Robot0's gripper is force-limited in the target environment (fingers about 1.8x slower). The policy uses robot0's finger velocity as a "gripper busy, hold the arm" signal, so the slower target fingers under-signal "busy" and robot0 lifts during closing before it has clamped the handle.

This is the key offline check, and A passes it. The test set is late-closing states (gap 0.025-0.050, still closing, arm momentum taken from 5 steps earlier). On these, the original policy gives target lift intents clearly above its training behaviour: mean +0.46 vs -0.04 mm/step, positive in 66% vs 43% of states. Under A the target distribution matches the training reference almost exactly: mean -0.03, median -0.15, positive in 45%, above +1 in 21% (training: 29%). F overshoots, giving more inhibition than the policy ever had in training. So A restores the policy's own training-time computation in the target, while F is a stronger override. I am saving A (W0 columns 67-68 × 1.8 with the matching b0 correction) as the working edit and backing it up to /work/best_1. One concern remains: target closing lasts about twice as long as in training. So even a training-level per-step lift tendency could add up to more rise over the window, and I will check that next.

```python
import shutil
save_edit('W0', WA['W0']); save_edit('b0', WA['b0'])
print(edited())
Wcur = current_weights()
print('check saved == WA:', all(np.array_equal(Wcur[n], WA[n]) for n in NAMES))
os.makedirs('/work/best_1', exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f), '/work/best_1/')
print(os.listdir('/work/best_1'))
notes += """
- F (fallback override; repurposed units L0#129 + L1#150 as robot0-closing gate -> push robot0 arm down 1.5mm/step):
  late-closing L0 mean target -0.31 (overshoots train ref -0.04); held-phase action shift 0.04; a7 flips 4.7% in target grasp_low. Rejected vs A.
- KEY CHECK late-closing states (gap .025-.05, closing, momentum from t-5): L0 mean / frac>0:
  train orig -0.04/0.43 ; target orig +0.46/0.66 ; target A -0.03/0.45 (matches train) ; target F -0.31/0.37
- SAVED A (k=1.8, W0 cols 67,68 + b0) -> /work/edited, copy /work/best_1. k from measured speed ratio (1.74 close, 1.83 open), not tuned.
"""
open('/work/notes.md','w').write(notes)
```