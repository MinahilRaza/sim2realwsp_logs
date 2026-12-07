HYPOTHESIS: The target pot is ~20% larger: bar, rim and wall sit 2.8 cm higher and 1.4 cm further out relative to the robots. (1) The policy's far-approach descent is feedforward and does not read handle height, so it reaches bar/rim level while still ~5 cm inward and wedges. (2) Its hold height is a soft set-point in its own proprioceptive frame (plus a slightly heavier load), which leaves the larger pot's bottom only ~11.5 cm up.

Run 59 makes mode (2) clean. During the hold the vertical command is a restoring set-point in perceived scene height (d v_up/dz = −0.25/−0.32 for the whole scene, −0.66/−0.53 for the robots alone). It barely depends on pot_pos (0.01), and the target needs a slightly larger upward command (r0 22.6 vs 18.9 mm/step), consistent with a heavier pot. Translating the perceived robots and handles down by 2.8 cm (g2h unchanged) therefore shifts the hold equilibrium up by 2.8 cm, independent of the gain magnitude. That restores the training bottom height and is a principled "what it reads" edit.

For mode (1), run 58 showed that the out-equilibrium needs the out translation while the descent needs to be slower, and only during approach, since slowing it in hold would collapse the hold. So I need phase-specific structure. I will decompose the vertical command into layer-2 unit contributions (via J_z·W2) for the far approach (t 0-15), late approach (t 15-30) and hold. The goal is units that drive the early descent but contribute little in the hold, and what they read.

```python
Wc = current_weights() if callable(current_weights) else Wo
W2o, b2o = Wo['W2'], Wo['b2']
def unit_vz_contrib(O, r):
    x, pre0, h0, pre1, h1, out = policy_forward(Wo, O)
    h1 = np.asarray(h1); q = O[:, cs[r][0]]; Jz = jac6(q, r)[:, 2, :]          # (n,7)
    wz = np.einsum('nj,jk->nk', Jz, W2o[8*r:8*r+7])*0.05                    # (n,256) per-unit vertical weight
    return wz*h1, np.einsum('nj,j->n', Jz, b2o[8*r:8*r+7])*0.05, h1
sets = {'far(t0-15)': Otr[:, 0:15].reshape(-1,119), 'late(t15-30)': Otr[:, 15:30].reshape(-1,119), 'hold': Oh}
C = {}
for r in (0,1):
    for nm, O in sets.items():
        c, cb, h1 = unit_vz_contrib(O, r); C[(r,nm)] = (c.mean(0), cb.mean(), h1.mean(0), h1.std(0))
    far = C[(r,'far(t0-15)')][0]; hold = C[(r,'hold')][0]; late = C[(r,'late(t15-30)')][0]
    print(f"robot{r}: total v_up far {far.sum()*1000+C[(r,'far(t0-15)')][1]*1000:.1f}  late {late.sum()*1000+C[(r,'late(t15-30)')][1]*1000:.1f}  hold {hold.sum()*1000+C[(r,'hold')][1]*1000:.1f} mm/step; bias part far {C[(r,'far(t0-15)')][1]*1000:.1f} hold {C[(r,'hold')][1]*1000:.1f}")
    idx = np.argsort(far)[:12]
    print("   most descent-driving units (far): unit, far, late, hold contrib (mm/step), h1 mean far/hold")
    for k in idx:
        print(f"     {k:3d}  {far[k]*1000:6.2f} {late[k]*1000:6.2f} {hold[k]*1000:6.2f}   {C[(r,'far(t0-15)')][2][k]:5.2f}/{C[(r,'hold')][2][k]:5.2f}")
    # concentration: how many units account for 80% of far descent
    srt = np.sort(far); cum = np.cumsum(srt)/srt[srt<0].sum()
    print("   units for 50/80% of negative far contribution:", int(np.searchsorted(cum, 0.5))+1, int(np.searchsorted(cum, 0.8))+1)
```