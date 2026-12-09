HYPOTHESIS: The real robot caps the base velocity command at ±0.15 per component, half the trained ±0.3 range, which bends the commanded direction. Its velocity path also reacts about 2–4x slower than training (most for vy). The arm-control stage adds a forward drift of about +0.012 m/s at zero vx command. Together these make pushes overshoot and latch, so the box over-rotates and oscillates near the goal.

Run 57 showed the arm-control network's vx output at zero command is offset by +0.013 m/s on the robot (median over rollouts, range 0.008–0.019). The training value is +0.0035. The offset is the same near and far from the box, with the arm out or not, and while turning. The measured base velocity at zero command shows a similar gap: +0.010 vs −0.003, or 0.0138 vs 0.002 by regression.

So there is an extra forward drift of about 0.012 m/s that the policy never saw in training. It matters most when the policy commands near-zero vx: while holding the box at the goal, a constant forward creep can push it out of the 0.08 m corner tolerance.

Now I implement Fix C on top of Fix A+B. I set b3[0] −= 0.04, which with the halved vx output means 0.3 × 0.04 = 0.012 m/s backwards. I also add b0 += 0.04 × W0_edited[:,34], so the network's internal reading of its own last vx action is unchanged by the bias shift.

The offline check: with the recorded observations transformed to the edited policy's feedback, the edited outputs should be exactly the original arm outputs and 0.5 × the original velocity outputs, minus 0.04 on vx only. If they are, the only change is a small backward bias. I will also report how often the compensation is active (vx not saturated). Then I save the edit, copy it to /work/best_3 and update the notes.

```python
import numpy as np, shutil, os, pandas as pd
Wo = {n: np.array(load_original(n), dtype=np.float64).copy() for n in NAMES}
WE = {n: Wo[n].copy() for n in NAMES}
# Fix A: exact half-speed velocity outputs with compensated last_action feedback
WE['W3'][0:3] *= 0.5; WE['b3'][0:3] *= 0.5
WE['W0'][:, 34:37] *= 2.0
# Fix B: velocity readings scaled to half-speed world
WE['W0'][:, [0,1,5]] *= 2.0
# Fix C: forward-drift compensation (extra +0.012 m/s on robot), internal feedback compensated
dc = 0.04
WE['b3'][0] -= dc
WE['b0'] += dc * WE['W0'][:, 34]

def raw_out(W, X):
    r = policy_forward({k: v.astype(np.float32) for k, v in W.items()}, X.astype(np.float32))
    h2 = np.asarray(r[6], dtype=np.float64)
    return h2 @ W['W3'].T + W['b3']

res = {}
for fn in ['target', 'train']:
    D = np.load(f'/data/{fn}_rollouts.npz', allow_pickle=True)
    O = D['obs']; L = D['length']; PH = D['phases']
    X = np.concatenate([O[e, :L[e]] for e in range(len(L))])
    ag = np.concatenate([PH[e, :L[e], 2] for e in range(len(L))])
    Xp = X.copy()
    Xp[:, [0,1,5]] *= 0.5
    Xp[:, 35:37] *= 0.5
    Xp[:, 34] = 0.5 * X[:, 34] - dc
    ao = raw_out(Wo, X); ae = raw_out(WE, Xp)
    exp_ = ao.copy(); exp_[:, 0:3] *= 0.5; exp_[:, 0] -= dc
    err = np.abs(ae - exp_).max(0)
    act = (np.abs(ae[:, 0]) < 0.5).mean()   # vx unsaturated under 0.15 cap -> compensation acts
    # executed vx (m/s) with robot cap, + drift model 0.0118 m/s
    exA = np.clip(0.3*np.clip(0.5*ao[:,0],-1,1), -.15, .15) + 0.0118
    exC = np.clip(0.3*np.clip(ae[:,0],-1,1), -.15, .15) + 0.0118
    trainlike = 0.5*np.clip(0.3*np.clip(ao[:,0],-1,1), -.3, .3) + 0.5*0.002   # half-speed training equivalent
    res[fn] = dict(n=len(X), max_err=np.round(err, 6).tolist(), vx_unsat=round(act,3),
                   atgoal_n=int(ag.sum()),
                   atgoal_exec_A=round(exA[ag].mean(),4), atgoal_exec_C=round(exC[ag].mean(),4),
                   atgoal_trainlike=round(trainlike[ag].mean(),4),
                   all_exec_A=round(exA.mean(),4), all_exec_C=round(exC.mean(),4), all_trainlike=round(trainlike.mean(),4))
for k, v in res.items(): print(k, v)

# save and verify
for n in ['W0', 'b0', 'W3', 'b3']:
    save_edit(n, WE[n].astype(np.asarray(load_original(n)).dtype))
cw = current_weights()
diff = {n: int((np.abs(np.asarray(cw[n], np.float64) - Wo[n]) > 1e-9).sum()) for n in NAMES}
print('edited:', edited(), 'changed entries:', diff)
print('W0 changed cols:', np.where((np.abs(np.asarray(cw['W0'],np.float64)-Wo['W0'])>1e-9).any(0))[0].tolist())
if os.path.exists('/work/best_3'): shutil.rmtree('/work/best_3')
shutil.copytree('/work/edited', '/work/best_3')
with open('/work/notes.md', 'a') as f:
    f.write("\n- Fix C SAVED (run 58): on top of A+B, b3[0]-=0.04 (=-0.012 m/s, cancels extra fwd drift 0.0118 regression / 0.013 measured), "
            "b0+=0.04*W0_ed[:,34] (internal last_action unchanged). Exactness check: edited raw = arms orig, vel 0.5*orig, vx -0.04; "
            f"max err target {max(res['target']['max_err']):.2e}, train {max(res['train']['max_err']):.2e}. vx unsaturated (comp. active) "
            f"target {res['target']['vx_unsat']}. at_goal exec vx (+drift) A {res['target']['atgoal_exec_A']} -> C {res['target']['atgoal_exec_C']} "
            f"vs half-speed train-equivalent {res['target']['atgoal_trainlike']}.\n## CURRENT BEST: A+B+C in /work/edited and /work/best_3 (W0 cols 0,1,5,34,35,36; b0; W3 rows 0-2; b3[0:3]).\n")
```