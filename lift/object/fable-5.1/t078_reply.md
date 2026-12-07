HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.5 cm constant bias along the finger axis because its lateral command blends a relative (gripper-to-cube) term with an absolute pull toward y ≈ −1.5 cm; the pull also anchors the arm while holding, so the robust fix is to rebalance the two pathways and centre the set point through a perceived-cube shift that keeps the downstream closing logic in its familiar configuration.

The gripper-closing logic reads the lateral configuration (+0.20 a7 per cm of g2c_y, −0.32 per cm of arm y), which explains why any set-point change nudges a7 — but my early-closing estimates were computed on the recorded (uncentred) approach trajectories where g2c_y is 1–2.4 cm for +y cubes; along the candidate's own trajectory the arm tracks the cube (fast loop) so g2c_y is near its new settle value and the perceived shift δ restores the familiar ≈+0.5 cm the closing logic was trained on. To evaluate properly I will move the arm in each approach state to the candidate's own quasi-static lateral settle (so g2c_y equals what the candidate would actually produce) and recompute the gripper command and the early positive-a7 integral there; for the base this "self-consistent" evaluation should reproduce the recorded a7 (sanity check), and for the centred candidate it tells the true early-closing risk.

```python
def self_consistent_a7(Wd, O, sub=5):
    """Move arm laterally so that g2c_y equals the candidate's own settle value at each (subsampled) state, return a7 there and the states' indices."""
    idx = np.arange(0, len(O), sub); Os = O[idx]
    f=lambda O_: act_w(Wd,O_)
    dy = settle_dy(f, Os, grid=np.linspace(-0.04,0.04,41))
    dy = np.where(np.isnan(dy), 0.0, dy)
    Oc = move_arm(Os, (0,0)); 
    Oc = np.stack([move_arm(Os[n:n+1],(0,dy[n]))[0] for n in range(len(Os))])
    return act_w(Wd,Oc)[:,7], idx, Os[:,8]-dy
ep_ap = np.repeat(tr.ep.values, [int(t)-25 for t in tr.t])
Wcand = gated_cube_shift_y(Wld, 0.0044)
for lab,Wd in [('base',Wbase),('Wld (uncentred)',Wld),('Wld+gate4.4',Wcand),('M1 (hover ref)',M1)]:
    a7c, idx, g2c_new = self_consistent_a7(Wd, Oap, 5)
    rec_a7 = act(Oap[idx])[:,7]
    # early positive integral per episode on the corrected states (x sub to approximate full count), only >8 steps before onset
    early = tt_ap[idx]>8
    S = pd.Series(np.clip(a7c,0,None)*early).groupby(ep_ap[idx]).sum()*5
    print('%-17s self-consistent a7: mean %+.3f (recorded orig %+.3f) | frac a7>0 (>8 steps before onset) %.3f | early pos integral max %.2f eps>0.5 %d | g2c_y at corrected states mean %+.4f' % (
        lab, a7c.mean(), rec_a7.mean(), (a7c[early]>0).mean(), S.max(), (S>0.5).sum(), g2c_new.mean()))
```