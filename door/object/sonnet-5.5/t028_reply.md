HYPOTHESIS: The target handle resists turning enough to deflect the compliant arm away from the handle, and the policy pushes hard only when the eef is within about 2.5 cm, so it under-pushes and the handle stalls near 0.9 rad.

Run 14 showed target success tracks closeness to the handle during the push (distance correlation -0.80 with peak hinge, `h2e_y` +0.85), and the same state sensitivity appears in training failure 11. I'll test candidate fix A, an arm-output gain on rows 0-6 of W2 and b2 with the gripper row untouched. The offline checks are the clipped action levels in the target turn and pull windows against the training level, and the side effects on training reach-phase actions. The target pull and turn actions should move toward the training level, and the training reach actions should change little.

```python
Worig = {n: load_original(n).copy() for n in NAMES}
def make_gain(g, scale_bias=True, rows=range(7)):
    Wc = {n: Worig[n].copy() for n in NAMES}
    for r in rows:
        Wc['W2'][r] *= g
        if scale_bias: Wc['b2'][r] *= g
    return Wc
def clipped(Wc, O): return np.clip(policy_forward(Wc, O.reshape(-1,64))[-1].reshape(O.shape[:-1]+(8,)), -1, 1)
Otr_s = O_tr[succ_tr]
def report(Wc, tag):
    a_tr0 = clipped(Worig, Otr_s); a_tr1 = clipped(Wc, Otr_s)
    a_tg0 = clipped(Worig, O_tg);  a_tg1 = clipped(Wc, O_tg)
    s=f'{tag:20s}'
    for lo,hi,pn in [(0,60,'reach'),(60,130,'turn'),(130,250,'pull')]:
        s+=f' | {pn}: TG {np.abs(a_tg1[:,lo:hi,:7]).mean():.2f}(o {np.abs(a_tg0[:,lo:hi,:7]).mean():.2f}) TR {np.abs(a_tr1[:,lo:hi,:7]).mean():.2f}(o {np.abs(a_tr0[:,lo:hi,:7]).mean():.2f}) dTR {np.abs(a_tr1[:,lo:hi,:7]-a_tr0[:,lo:hi,:7]).mean():.2f}'
    print(s)
for g in [1.25,1.5,1.75,2.0,2.5,3.0]:
    report(make_gain(g), f'gain {g}')
for g in [1.0,2.0]:
    Wc=make_gain(g); print('g',g,'TG turn mean',clipped(Wc,O_tg)[:,100:160,:7].mean((0,1)).round(2),' TR turn mean',clipped(Wc,Otr_s)[:,100:160,:7].mean((0,1)).round(2))
```