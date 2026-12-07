HYPOTHESIS: The target handle has a much stronger return spring or resistance, which pushes the compliant arm back, so the policy's learned push, already near full strength in training, falls well short and must be made stronger during turning and pulling.

Run 17 showed the hidden units are not phase-specific: their reach and push energy shares are almost identical (w≈0.5). Selective unit scaling therefore gives no leverage, and only an arm-wide gain acts on the push. I'll now check the remaining "what it reads" candidates by counterfactual forward passes. These are scaling the handle-angle reading, and shifting the finger-opening and `h2e` readings by the target-minus-train offsets measured at 0.4-0.6 rad. The metric is how close the target's turn-window mean arm action gets to the training mean (0.81, 0.94, 0.66, 0.80, -0.11, 0.45, 0.13), with side effects measured on the training rollouts.

```python
std = np.sqrt(NORM['obs_var'] + NORM['epsilon'])
def shift_read(shifts):
    Wc = {n: Worig[n].copy() for n in NAMES}
    for j,d in shifts.items():
        Wc['b0'] = Wc['b0'] + Wc['W0'][:, j] * (d/std[j])
    return Wc
def scale_read(cols, c):
    Wc = {n: Worig[n].copy() for n in NAMES}
    for j in cols: Wc['W0'][:, j] *= c
    return Wc
ref = clipped(Worig, Otr_s)[:,100:160,:7].mean((0,1))
def score(Wc, tag):
    a_tg = clipped(Wc, O_tg)[:,100:160,:7].mean((0,1))
    a_tr = clipped(Wc, Otr_s); a_tr0 = clipped(Worig, Otr_s)
    d_reach = np.abs(a_tr[:,:60,:7]-a_tr0[:,:60,:7]).mean(); d_turn=np.abs(a_tr[:,60:250,:7]-a_tr0[:,60:250,:7]).mean()
    print(f'{tag:28s} TGturn {a_tg.round(2)} L1 to train {np.abs(a_tg-ref).sum():.2f} | TG|a|pull {np.abs(clipped(Wc,O_tg)[:,130:250,:7]).mean():.2f} | dTR reach {d_reach:.3f} push {d_turn:.3f}')
print('train turn ref', ref.round(2))
score(Worig,'original')
score(scale_read([13],0.7),'handle_qpos x0.7')
score(scale_read([13],1.3),'handle_qpos x1.3')
score(shift_read({60:0.013,61:-0.013}),'fingers read more open')
score(shift_read({60:0.013}),'finger60 only')
score(shift_read({10:0.005,11:0.010,12:-0.006}),'h2e read nearer')
score(shift_read({10:0.005,11:0.010,12:-0.006,60:0.013,61:-0.013}),'h2e + fingers')
score(make_gain(2.0),'arm gain 2.0')
score(make_gain(2.5),'arm gain 2.5')
```