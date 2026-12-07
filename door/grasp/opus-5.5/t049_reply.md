HYPOTHESIS: The weaker target gripper leaves the policy with misleading finger-2 readings in two phases. During approach, finger 1 is pinned by the lever while finger 2 reads "open", so the policy keeps pushing sideways and the jam persists (ep5, ep7, ep16, ep9). During hold, the lever forces finger 1 fully open and finger 2 fully closed; the policy reads q2 ≈ 0 as "nothing grasped" and roughly halves its pull, so ep1's door sags.

ep1 confirms the hold mechanism. From t200 to t250, finger 2 drifts from -6.7 mm to -0.3 mm while finger 1 sits at 40 mm, and the pull effort falls from +53 to +21-24. The training twin, holding at [15, -4] mm, keeps pulling at +30-38 and the door keeps opening. A1 lifts the ep1 pull to +47, overshooting the training level. The mean-aperture reading (alpha = 0.5) gives +37-38, close to the training level. Physically, alpha = 0.5 means "read the true half-aperture (q1 - q2)/2, ignore the lateral offset", while alpha = 1 means "read the handle-side finger". Next I will write the general alpha input remap and confirm that alpha = 1 reproduces the saved W_A1 exactly. Then I will report jam pushes (xyz), hold/pull effort in both environments, and side effects by phase for alpha = 0.5, 0.75 and 1. This is a small, fixed set of physically meaningful variants, judged by hand rather than by an automated keep-best loop. If alpha = 0.5 matches the training hold effort but leaves large positive jam pushes (≥ +30), then the jam pathway and the hold pathway need different treatment.

```python
s1, s2 = np.sqrt(NORM['obs_var'][60]+NORM['epsilon']), np.sqrt(NORM['obs_var'][61]+NORM['epsilon'])
m1_, m2_ = NORM['obs_mean'][60], NORM['obs_mean'][61]
def build_alpha(alpha, W=Wor):
    Wd = {k: v.copy() for k, v in W.items()}
    w61 = W['W0'][:, 61].copy()
    Wd['W0'][:, 61] = (1 - alpha) * w61
    Wd['W0'][:, 60] = W['W0'][:, 60] - alpha * (s1 / s2) * w61
    Wd['b0'] = W['b0'] - alpha * (m1_ + m2_) / s2 * w61
    return Wd
W_a = {al_: build_alpha(al_) for al_ in [0.5, 0.75, 1.0]}
print('alpha=1 equals W_A1:', all(np.allclose(W_a[1.0][k], W_A1[k], atol=1e-6) for k in ['W0','b0']),
      '| clip check: max |x60|,|x61| train', np.abs(normalize(Otr.reshape(-1,64))[:,60:62]).max().round(2), 'target', np.abs(normalize(Otg.reshape(-1,64))[:,60:62]).max().round(2))
jam_report(Wor, 'orig     ')
for al_ in [0.5, 0.75, 1.0]: jam_report(W_a[al_], f'alpha {al_:.2f}')
for nm_, Ob_, ph_ in [('train', Otr, ph_tr), ('target', Otg, ph_tg)]:
    print(nm_, 'orig ', phase_metrics(Ob_, ph_, Wor))
    for al_ in [0.5, 0.75, 1.0]: print(nm_, f'a{al_:.2f}', phase_metrics(Ob_, ph_, W_a[al_]))
for al_ in [0.5, 1.0]: side_report(W_a[al_], f'alpha{al_}')
```