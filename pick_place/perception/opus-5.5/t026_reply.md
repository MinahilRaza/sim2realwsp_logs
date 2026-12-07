HYPOTHESIS: The only change in the target environment is a corrupted carton-position sensor: a constant world-frame bias b = (0.015, 0.015, 0) m plus about 3 mm white noise on milk_pos, propagated into milk_to_eef_pos. The policy follows the perceived carton position, so it misplaces the hand and fails or delays the grasp. Fix B (saved) cancels the bias inside the first layer.

The comparison on simulated target conditions (training states with bias and noise) favours Fix B: pre-grasp arm/grip error 0.018/0.021, grasp-window gripper-sign agreement 99.1%. The constant correction (A) gives 0.029/0.038 and 98.4%. Re-routing m2e through world-frame milk − eef with a fixed rotation (D) is poor (0.094/0.105) because the rotation error scales with the hand–carton distance. Correcting milk_pos only barely helps (0.088/0.062), which confirms that the m2e pathway is the cause. Fix B's added eef_quat weights are modest (median norm 0.044 vs 0.24 for the existing quat columns). The residual error is now the noise floor, so I want to see whether that noise could still flip decisions. I will measure where the gripper-sign disagreements under noise happen (by phase) and how long they last. If they are isolated single steps, the slow gripper filters them out and they are harmless. Long runs of disagreement would point to a residual risk worth addressing. I will also verify the saved tensors and update the notes.

```python
A_B_tgt = act(results['B'], Otr_tgt)
dis = np.sign(A_B_tgt[:,:,7]) != np.sign(A_clean[:,:,7])
A_o_noise = act(Wbase, corrupt(Otr, bias=np.zeros(3), noise=0.0031, rng=np.random.default_rng(2)))
dis_o = np.sign(A_o_noise[:,:,7]) != np.sign(A_clean[:,:,7])
def runlens(D):
    L=[]
    for e in range(D.shape[0]):
        r=0
        for v in D[e]:
            if v: r+=1
            elif r: L.append(r); r=0
        if r: L.append(r)
    return np.array(L)
for nm_,D in [('fixB on bias+noise',dis),('orig on noise only (train env + noise)',dis_o)]:
    L=runlens(D)
    print(nm_, 'disagree frac all', D.mean().round(4), 'pre', D[pre].mean().round(4), 'hold', D[hold].mean().round(4), 'post', D[post].mean().round(4),
          '| runs n', len(L), 'len>=3:', (L>=3).sum(), 'max run', L.max() if len(L) else 0)
# magnitude of gripper command at disagreement steps
print('clean |grip| at fixB disagreements median', np.median(np.abs(A_clean[:,:,7][dis])).round(3))
# verify saved tensors
for k in NAMES:
    same = np.array_equal(load(k), load_original(k))
    print(k, 'unchanged' if same else 'EDITED', end='; ')
print()
print('saved W0 == W0B', np.allclose(load('W0'), W0B.astype(np.float32)), ' b0 == b0B', np.allclose(load('b0'), b0B.astype(np.float32)))
open('/work/notes.md','a').write("""
## Runs 22-26
- Dynamics unchanged: one-step linear model of joints/fingers fitted on train predicts target free-motion (steps 1-30) equally (finger resid std 0.0004 both); larger residuals only near carton (contact).
- Harm distributed across units (top10=17%, top80=62% of effect); partial unit-level fix insufficient -> input-pathway correction is the right level.
- Comparison on train obs + target corruption (bias+noise) [pre arm/grip, win sign]: none .096/.072 96.9%; milk_only .088/.062 97.4%; A const .029/.038 98.4%; B taylor .018/.021 99.1%; D reroute .094/.105 97.5%.
- Train-env cost (pre arm): A .086, B .095, D .120 (inherent: correct fix makes policy see -b in train env).
- CURRENT BEST: Fix B saved (W0,b0), copy in /work/best_1.
""")
```