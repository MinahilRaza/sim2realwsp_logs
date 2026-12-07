HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

The calibrated prediction gives base target P^ = 0.64 (the seed-based estimate is about 0.75, so the surrogate is somewhat pessimistic). F2 at the geometric 3.7 cm gives P^ = 0.68, but it moves the first close only 2.1 cm deeper, so about 60-75% of a perceived shift reaches the actual close depth. At 5.5 cm the target close-depth distribution relative to the carton top nearly matches the base policy in the training environment:

| Condition | above top | <1.5 cm | 1.5-2 cm | 2-4 cm | 4-7 cm | >7 cm | P^ |
|---|---|---|---|---|---|---|---|
| F2, 5.5 cm, target | 0.05 | 0.12 | 0.04 | 0.32 | 0.36 | 0.11 | 0.80 |
| Base, training | 0.01 | 0.16 | 0.08 | 0.36 | 0.28 | 0.11 | 0.79 |

That gives a non-arbitrary criterion for the set point: restore the training grasp behaviour relative to the object. Training-environment P^ stays at 0.78-0.81 for all shifts. In training the carton bottom crosses between bins about 8.8 cm above the floor (p5 7.8). The edits should lower it by only about 1 cm, because the deeper grasp offsets the lower hand.

Next I check what each candidate does after the grasp: release-timing shifts on recorded post-lift frames, and per-phase action changes on all recorded train and target frames. I also compute the grip-bias alternative F1 in the same calibrated metric, so I can compare two fundamentally different fixes.

```python
def tfD(Dh, s=0.0185): return (lambda o: remap_meandir(o, Dh, s))
P_tr, P_tg = tr['phases'], tg['phases']
def phase_da(Wc, D):
    O = D['obs'].reshape(-1,64); P = D['phases'].reshape(-1,6)
    da = np.abs(policy_act(Wc, O) - policy_act(W_orig, O))
    pre = ~P[:,1] & ~P[:,4]; held = P[:,1] & ~P[:,4]; placed = P[:,4]
    return ' '.join(f"{n}: j{da[m,:7].mean():.3f} g{np.mean(np.sign(policy_act(Wc,O[m])[:,7])!=np.sign(policy_act(W_orig,O[m])[:,7])):.2f}" for n, m in [('pregrasp',pre),('held',held),('placed',placed)])
Worig = W_orig
for Dh in [0.037, 0.055, 0.065]:
    Wc = build_F2(W_orig, dq=dq_mn.mean(0)*Dh/0.01, dzh=Dh, dzm=0.0185)
    print(f'--- F2 dzh={Dh}'); print(' train frames |da|, grip-sign flips:', phase_da(Wc, tr)); print(' target frames:', phase_da(Wc, tg))
    release_analysis2(tr, tf=tfD(Dh), label=f' rel train F2 {Dh}'); release_analysis2(tg, tf=tfD(Dh), label=f' rel target F2 {Dh}')
def make_F1(sh):
    Wn = {k: v.copy() for k, v in W_orig.items()}; Wn['b2'][7] += sh; return Wn
for sh in [-0.6, -1.0]:
    print(f'--- F1 grip bias {sh}'); sweep_line(make_F1(sh), f'F1 {sh}')
    print(' train frames:', phase_da(make_F1(sh), tr))
    release_analysis2(tr, shift=sh, label=f' rel train F1 {sh}'); release_analysis2(tg, shift=sh, label=f' rel target F1 {sh}')
```