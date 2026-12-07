HYPOTHESIS: The target pot is about 20% larger and heavier, with handles 2.8 cm higher and 1.4 cm further out. Starting only about 5.3 cm above the bar, the policy's roughly straight approach reaches bar height about 5 cm inward, so robot0's (and often robot1's) inner finger lands on the raised rim and the grasp never forms. A secondary problem is that the hold height is 2-4 cm lower than in training, which is marginal.

The failure table settles the priority. Nine of the 10 target failures never achieve a robot0 grasp (g0 = -1), and robot1 also fails to grasp in 5 of them. Only seed 11 grasped and lifted but ended at 9.7 cm, just below the 10 cm threshold. Successful target holds end at 10.4-15.4 cm versus 12.2-18.2 cm in training, so the hold is a real but secondary margin problem (E1 targets it). The main fix must change the approach so the fingers clear the rim. I'll compare idealised gate rules on top of E1 in the surrogate. One is the stored gate: push up when low, over the pot and open. The other is a variant that uses only horizontal distance to the handle ("don't descend below bar+zc until horizontally within d0 of the bar"); it is easier to build from units because it reads g2h directly. If either clearly raises the crossing position and the clean-reach rate without delaying the grasp too much, it is a candidate; if neither does, the gate idea is refuted.

```python
def make_gate_hd(k2=3.0, k4=0.5, zc=0.035, d0=0.03, ramp=0.01, gopen=0.03):
    def gate(O, r):
        v = O[:, sl('gripper%d_to_handle%d'%(r,r))]
        rel_up = -v[:, 2]; hd_ = np.linalg.norm(v[:, :2], axis=1)
        g = O[:, sl('robot%d_gripper_qpos'%r)][:, 0]
        return np.clip((zc - rel_up)/ramp + 0.5, 0, 1) * np.clip((hd_ - d0)/ramp + 0.5, 0, 1) * (g > gopen)
    return gate, k2, k4
variants86 = {
  'E1': None,
  'E1+gate rh (stored)': make_gate_tf_pre(),
  'E1+gate hd d0=3': make_gate_hd(d0=0.03),
  'E1+gate hd d0=2': make_gate_hd(d0=0.02),
  'E1+gate hd d0=3 k2=2': make_gate_hd(k2=2.0, d0=0.03),
}
res86 = {}
for nm_, gs_ in variants86.items():
    TR_, AC_ = surrogate_pre(WV, O0_tg, T=61, gate_spec=gs_)
    res86[nm_] = (TR_, AC_); summarize4('TG '+nm_, TR_); summarize2('TG '+nm_, TR_, AC_)
for nm_ in ['E1+gate rh (stored)', 'E1+gate hd d0=3']:
    TR_, AC_ = surrogate_pre(WV, O0_tr, T=61, gate_spec=variants86[nm_])
    summarize4('TR '+nm_, TR_); summarize2('TR '+nm_, TR_, AC_)
```