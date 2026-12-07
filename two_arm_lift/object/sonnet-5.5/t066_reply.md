HYPOTHESIS: The 1.2x larger target pot raises the handle bar by 2.8 cm. The policy's feedforward early descent (about 4 cm in the first 20 steps, regardless of clearance) brings the fingers to bar-top height while still 3-5 cm inward. Separately, its configuration-based height set point (approach endpoint and hold) stays 2.8 cm too low for the larger pot.

Run 65 did not support "pressing harder" as the reason arms get stuck. Robot0's downward command in the on-bar zone is only 25% larger in target than in training, and robot1's is the same. What differs is the path shape: in target the fingers reach bar height early in the transient, before the radial approach has finished.

Two gated ingredients are physically motivated:
- an upward drive proportional to the extra handle height, which slows the early descent and also raises the hold set point (about +1 cm per 0.15 of bias);
- a joint-configuration perception shift of the extra handle height, which raises the regulated endpoint and hold set point but not the early transient.

Next, in the model I'll compare bias-only (0.3/0.45/0.6) against the q-shift combined with smaller biases on the target seeds. The goal is training-like approach statistics:
- height over the bar of about 3 / 2 cm;
- step-40 height near bar level;
- little hovering.

If one ingredient alone can't produce both a good transient and a correct endpoint, the combination should.

```python
def eval_combo(D, eps, qshift=0.0, amp=0.0, T=61):
    tf = (lambda o: perceive_parts(o, qshift, ('q','eef'))) if qshift else (lambda o: o)
    pa = policy_act
    def pa2(W_, obs_):
        a = pa(W_, tf(obs_)).copy()
        if amp:
            a[...,0:7] = np.clip(a[...,0:7] + amp*Jz[0]/np.abs(Jz[0]).max(), -1, 1)
            a[...,8:15] = np.clip(a[...,8:15] + amp*Jz[1]/np.abs(Jz[1]).max(), -1, 1)
        return a
    globals()['policy_act'] = pa2
    try:
        P = {0:[],1:[]}
        for ep in eps:
            trj,_ = model_rollout(Wc, D, ep, T=T); d0,d1 = handle_frame_path(trj); P[0].append(d0); P[1].append(d1)
    finally: globals()['policy_act'] = pa
    m = approach_metrics(P)
    zend = [np.mean([p[-1,2] for p in P[r]]) for r in (0,1)]
    return ' | '.join(f'r{r}: zover {m[r][0]:+.3f} clean {m[r][2]:.2f} hover {m[r][3]:.2f} z40 {m[r][4]:+.3f} z60 {zend[r]:+.3f}' for r in (0,1))
print('TRAIN orig             ', eval_combo(tr, range(20)))
for qs,amp in [(0,0),(0,0.3),(0,0.45),(0,0.6),(0.028,0),(0.028,0.15),(0.028,0.3),(0.028,0.45)]:
    print(f'TARGET q{qs:.3f} bias{amp:.2f}', eval_combo(tg, range(20), qs, amp))
```