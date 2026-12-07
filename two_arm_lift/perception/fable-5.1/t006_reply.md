HYPOTHESIS: the target environment adds a constant +1 cm world-x bias and ~3 mm white noise to the observed pot position (propagated to handle positions and gripper-to-handle vectors), so the policy steers robot0 to a point 1 cm off the handle and/or reacts to the noise, and robot0 then fails to get both finger pads on the handle.

The static-phase comparison shows a bias of (+0.0099, −0.0002, −0.0001) m with per-episode means tightly between 0.0084 and 0.0116, white noise of std ≈2.9 mm per axis (lag-1 autocorrelation ≈0), an exactly unchanged quaternion and exactly unchanged handle-to-centre offsets: a pure observation perturbation of the pot position. Because the matched training episode has the same true initial state, I can reconstruct the true handle position in the target episodes before contact (= training step-0 value) and compare where robot0's gripper actually ends up relative to the true handle when it closes, in training vs target. I will inspect the failing seeds (5, 7, 37, 43) around the grasp attempt: true gripper-to-handle offset, gripper command a[7], finger qpos, and phases, to see whether the miss is a 1 cm lateral offset (bias effect) or erratic behaviour (noise effect).

```python
def ep_summary(k, s, rob=0, t0=20, t1=70, step=4):
    g2h = slice(13,16) if rob==0 else slice(16,19)
    hx = slice(7,10) if rob==0 else slice(10,13)
    gq = slice(65,67) if rob==0 else slice(115,117)
    ga = 7 if rob==0 else 15
    true_h = tr['obs'][s][0, hx]  # true handle pos before contact
    eef = slice(54,57) if rob==0 else slice(104,107)
    print(f"--- seed {s} robot{rob}  target succ {tg['success'][k]}  phases first {tg['phase_first_step'][k]}  train first {tr['phase_first_step'][s]}")
    for t in range(t0,t1,step):
        o=tg['obs'][k][t]; ot=tr['obs'][s][t]
        true_rel = true_h - o[eef]
        print(f"t{t:3d} TG obs g2h {o[g2h].round(3)} true g2h {true_rel.round(3)} grip a {tg['actions'][k][t,ga]:+.2f} fq {o[gq].round(3)} ph {tg['phases'][k][t].astype(int)} | TR g2h {ot[g2h].round(3)} a {tr['actions'][s][t,ga]:+.2f} fq {ot[gq].round(3)} ph {tr['phases'][s][t].astype(int)}")
ep_summary(5, 5)
ep_summary(7, 7)
```