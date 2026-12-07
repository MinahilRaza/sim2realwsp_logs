In the target, success tracks how close the eef stays to the handle during the push. The correlation with mean distance is -0.80, with `h2e_y` +0.85, and with arm effort `|a|` +0.70. The two clear successes (episodes 19 and 1) have d≈0.025 m and the failures 0.035-0.042 m. The training failure, episode 11, behaves the same way: d≈0.04 m and the handle stalls at about 0.78 rad. So the policy's push is highly state-sensitive: it pushes hard only when the eef is within about 2.5 cm, and the target dynamics keep the eef about 1-1.5 cm further out. This matches a handle that resists enough to deflect the compliant arm (PD-held), after which the policy under-pushes. I'll now test candidate fix A, an arm-output gain on rows 0-6 of W2 and b2 (the gripper row is untouched). The offline checks are the target turn and pull action levels against training, and the side effects on training reach-phase actions. The unedited weights are kept for reference.

```python
Worig = {n: load_original(n).copy() for n in NAMES}
def make_gain(g, scale_bias=True, rows=range(7)):
    Wc = {n: Worig[n].copy() for n in NAMES}
    for r in rows:
        Wc['W2'][r] *= g
        if scale_bias: Wc['b2'][r] *= g
    return Wc
def clipped(Wc, O): return np.clip(policy_forward(Wc, O.reshape(-1,64))[-1].reshape(O.shape[:-1]+(8,)), -1, 1)
Otr_s = O_tr[succ_tr]; 
def report(Wc, tag):
    a_tr0 = clipped(Worig, Otr_s); a_tr1 = clipped(Wc, Otr_s)
    a_tg0 = clipped(Worig, O_tg);  a_tg1 = clipped(Wc, O_tg)
    s=f'{tag:22s}'
    for lo,hi,pn in [(0,60,'reach'),(60,130,'turn'),(130,250,'pull')]:
        s+=f' | {pn}: TG|a| {np.abs(a_tg1[:,lo:hi,:7]).mean():.3f} (orig {np.abs(a_tg0[:,lo:hi,:7]).mean():.3f}) TR|a| {np.abs(a_tr1[:,lo:hi,:7]).mean():.3f} (orig {np.abs(a_tr0[:,lo:hi,:7]).mean():.3f}) dTR {np.abs(a_tr1[:,lo:hi,:7]-a_tr0[:,lo:hi,:7]).mean():.3f}'
    print(s)
for g in [1.25,1.5,1.75,2.0,2.5,3.0]:
    report(make_gain(g), f'gain {g} (W2+b2)')
# turn-phase per-joint mean (clipped) for train / target / g=2
for g in [1.0,2.0]:
    Wc=make_gain(g); print('g',g,'TG turn mean',clipped(Wc,O_tg)[:,100:160,:7].mean((0,1)).round(2),' TR turn mean',clipped(Wc,Otr_s)[:,100:160,:7].mean((0,1)).round(2))
```