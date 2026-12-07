HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton, and the release takes about 20 steps instead of 7, so the hand carries the carton 3-7 cm further toward the far edge of the compartment before it drops.

The clean phase units behave as needed for carrying an approach-only offset: they switch within about 2 steps of the arm reversal (seven of them, 139, 130, 237, 19, 58, 70, 25, almost never earlier than 4 steps before), they ignore the finger state completely (forcing the fingers to 48-60 mm and moving leaves their mean at 0.97-0.99 until 8 steps before the reversal), and after failed grasps in the target they return to the approach state, so a retry would get the same help. I will first record all of this in the notes. Then I build the first real weight edit, the approach offset: a small gripper weight on the phase units that stay switched after release (139, 130, 19, 58, 70, 25, 102) plus half the offset in the bias, so the gripper output rises by delta in start/approach and is unchanged in hold, carry and after release. I test it in the slow-gripper replay for delta 0.6, 0.8 and 1.0, alongside the arm-action deviation, and with the fast-gripper model to see the cost in the training environment. The check is that the replay reproduces the idealised offset results and that arm actions before the reversal are essentially unchanged.

```python
with open('/work/notes.md', 'a') as f:
    f.write('''
## Runs 52-67 (after restart 2)
- Gripper model fit (data only): target s=0.059, lag gamma=0.246 (RMS 0.93mm); train s=0.183, beta .064, gamma .302. Ratio 3.1. Free closing 2.36 mm/step target.
- Closed-loop replay (policy a7 + slow gripper model on recorded TRAIN arm states) reproduces recorded target opening at reversal: MAE 3.9mm, corr .77 (bias ~+3mm).
- TRAIN coordination (opening at k=20/15/10/5/0 steps before reversal): 78/73/70/60/48 mm; first contact (<60mm) k=6 median. Arrival within -3..+6 steps of reversal; early arrival 1-6 steps harmless.
- Replay slow gripper, original: 80/78/74/68/60; gap to grasp opening at reversal median 13.8mm (far 17), only 14% within 5mm (fast model: 83%).
- Idealised offsets on a7 in approach: +0.6 -> 75/70/65/60/52, gap 3.3, ok10 80%, k60 5.5; +1.0 -> 65/62/58/53/48, gap 0, ok5 89% but k60=16 (too early).
  Weakening width feedback is worse (closes far too early). Keep regulator, lower its set point: delta 0.6-0.8.
- Closing drive g (a7 with open fingers) by carton x: turns positive k~21 near, ~18 mid, ~10 far. Decomposition over h1 units is distributed (40 units = 91%).
- Release: lag open cmd -> let go: train 7 (6-8), target 20 (18-22) = 1.15/0.059. Hand 11 mm/step at open cmd; in target hand drifts on in -x, releases at x=-0.02..-0.07
  (edge -0.095); end x median -0.027 vs -0.004 train. Seeds 4,17: tilted carton in hand (15-25deg), slow carry, open cmd itself late.
- Lowering a7 by kappa in carry advances open cmd: kappa 2.5 -> median 12.5 steps (7-16); 3.0 -> 14 (9-18). Needed ~13.
- After release a7 hovers ~-0.65 (dithers) -> leave post-release unchanged.
- Clean phase units (approach vs hold/carry, saturated, same in target): + in approach: 139,130,214,52,88,237 ; - in approach: 53,129,19,102,70,58,25.
  Flip within ~2 steps of arm reversal, independent of finger state. Stay flipped after release: 139,130,19,58,70,25,102 (214,52 too but flip early in 20%).
  After failed grasps in target they return to approach state (retries get the offset too).
- Carry-progress units (flip 13-17 steps before open cmd, in early-hold state during approach): 2 (-> +), 76 (-> +), 74 (-> -), 180 (-> -). Others (59,238,124,120,241..) mixed in approach.
- PLAN: gripper-row edit: (A) +delta in approach via phase units + bias; (B) -kappa in late carry via carry-progress units + bias. Compare with plain bias shift,
  input-side (qvel/qpos) edits, arm slow-down (check saturation). Evaluate with replay + open-advance.
''')
A_units = [139, 130, 19, 58, 70, 25, 102]
sA = np.sign(M.loc[A_units, 'app'].values)
def edit_approach(Wd, delta, units=A_units, signs=sA):
    Wn = {k: np.array(v, copy=True) for k, v in Wd.items()}
    for u, s in zip(units, signs): Wn['W2'][7, u] += s*delta/(2*len(units))
    Wn['b2'][7] += delta/2
    return Wn
def eval_real(Wd, label, s=S_TG, beta=B_TG, gamma=G_TG):
    Ws, A7s, ARMs = replay(Wd, D['tr'], eps_v, TMAX, s=s, beta=beta, gamma=gamma, w_floor=None)
    # carton stop: apply floor only in the last 18 steps (re-run with floor through hook-free path)
    n = len(eps_v)
    for i in range(n):
        seg = slice(trev_v[i]-18, TMAX+1); Ws[i, seg] = np.maximum(Ws[i, seg], gw_v[i])
    res = summarize(Ws, label)
    dev = []; flips = []
    for i in range(n):
        rec = np.clip(D['tr']['PRE'][eps_v[i], trev_v[i]-30:trev_v[i]-3, :7], -1, 1); new = np.clip(ARMs[i, trev_v[i]-30:trev_v[i]-3], -1, 1)
        dev.append(np.abs(new - rec).mean()); flips.append((np.sign(ARMs[i, trev_v[i]-30:trev_v[i]-3][:, [1, 3]]) != np.sign(D['tr']['PRE'][eps_v[i], trev_v[i]-30:trev_v[i]-3][:, [1, 3]])).mean())
    print('    arm side effect before reversal (k=30..3): mean |change of clipped arm action| %.3f; share of a1/a3 sign changes vs recorded %.3f' % (np.mean(dev), np.mean(flips)))
    return res
_ = eval_real(W, 'REAL WEIGHTS: original, slow gripper')
for delta in [0.6, 0.8, 1.0]:
    _ = eval_real(edit_approach(W, delta), f'REAL WEIGHTS: approach offset +{delta} via phase units, slow gripper')
_ = eval_real(W, 'original, FAST gripper model', s=S_TR, beta=B_TR, gamma=G_TR)
_ = eval_real(edit_approach(W, 0.8), 'approach offset +0.8, FAST gripper model (training environment)', s=S_TR, beta=B_TR, gamma=G_TR)
```