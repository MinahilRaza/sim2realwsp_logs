HYPOTHESIS: The target cube is about 17% larger and 4.8 times heavier; three effects of modest size add up to a hover about 1 cm lower (load against the policy's finite-gain height feedback, posture following the wider finger opening, cube sitting lower in the fingers), which leaves the cube at the edge of the 0.84 m success height, most of all in corner-to-corner grasps; in addition the policy's alignment over the cube keeps an offset proportional to the cube's displacement (0.35 in y, 0.47 in x), a weakness that exists in training too and that the larger, heavier cube makes more costly through finger collisions and edge grasps.

The two late lifts are explained. In target episode 3 the fingers stop at 6.8 cm on a corner-to-corner grasp at step 86, but unit 125 stays off until about step 98, so the policy does not treat the wide grasp as complete and slides the cube along the table for 12 steps; with the saved edit the lift command is 0.15-0.26 higher from the moment the unit turns on. In target episode 5 the grip site is 2 cm short of the cube in x, so the first two attempts catch only the near edge of the heavier cube and lose it, and the third succeeds. So the same proportional alignment offset exists in x. The offset comes from a pull toward an absolute hand position competing with the pull toward the cube. One input-side idea that would not disturb the grasp is to weaken the absolute reference in the reach by removing or reducing the end-effector y reading, since the hand-to-cube vector and the joints remain. I will test that with forward passes: the predicted sideways offset per episode in the reach, and the side effects on the hold posture, lift-off and gripper command. I will only consider it if the offset shrinks clearly and the hold and lift-off are essentially unchanged; otherwise the approach stays as it is.

```python
def lat_shift(obs, d):
    o = obs.copy()
    dq = np.linalg.pinv(Jp_r) @ np.array([0, d, 0])
    o[:, 10:17] += dq; o[:, 17:24] = np.cos(o[:, 10:17]); o[:, 24:31] = np.sin(o[:, 10:17]); o[:, 46] += d; o[:, 8] -= d
    return o

def reach_lateral_eval(Wn, label):
    out = {}
    for nm, o, ct in [('train', tr['obs'], ct_tr), ('target', tg['obs'], ct_tg)]:
        rows = []
        for e in range(o.shape[0]):
            tm = min(int(ct.t_move[e]), int(ct.t_close[e]) if ct.t_close[e] > 0 else 499)
            if tm < 45: continue
            S = o[e, tm - 12:tm - 2]
            c0 = (np.clip(policy_forward(W, S)[-1], -1, 1)[:, :7] @ Jy_r).mean()
            d = 0.0
            for _ in range(8):
                c = (np.clip(policy_forward(Wn, lat_shift(S, d))[-1], -1, 1)[:, :7] @ Jy_r).mean()
                d = d + (c - c0) / 80.0
                d = float(np.clip(d, -0.03, 0.03))
            a_o = np.clip(policy_forward(W, S)[-1], -1, 1); a_n = np.clip(policy_forward(Wn, lat_shift(S, d))[-1], -1, 1)
            rows.append(dict(ep=e, cube_y=ct.cube_y[e], r0=S[:, 8].mean(), r1=S[:, 8].mean() - d, d=d, resid=(a_n[:, :7] @ Jy_r).mean() - c0,
                             dcx=((a_n - a_o)[:, :7] @ Jx_r).mean(), dcz=((a_n - a_o)[:, :7] @ Jz_r).mean(), da7=(a_n - a_o)[:, 7].mean()))
        out[nm] = pd.DataFrame(rows)
    t, r = out['target'], out['train']
    print('%-40s | TRAIN r_y slope vs cube_y %.3f -> %.3f, intercept %.4f -> %.4f, max|r| %.4f -> %.4f, n(|r|>0.012) %d -> %d | TARGET slope %.3f -> %.3f, max|r| %.4f -> %.4f, n(|r|>0.0105) %d -> %d | side: d c_x %+.3f d c_z %+.3f d a7 %+.3f, solver resid %.3f' % (
        label, np.polyfit(r.cube_y, r.r0, 1)[0], np.polyfit(r.cube_y, r.r1, 1)[0], np.polyfit(r.cube_y, r.r0, 1)[1], np.polyfit(r.cube_y, r.r1, 1)[1], r.r0.abs().max(), r.r1.abs().max(), (r.r0.abs() > 0.012).sum(), (r.r1.abs() > 0.012).sum(),
        np.polyfit(t.cube_y, t.r0, 1)[0], np.polyfit(t.cube_y, t.r1, 1)[0], t.r0.abs().max(), t.r1.abs().max(), (t.r0.abs() > 0.0105).sum(), (t.r1.abs() > 0.0105).sum(), r.dcx.mean(), r.dcz.mean(), r.da7.mean(), max(r.resid.abs().max(), t.resid.abs().max())))
    return out

def hold_side(Wn, label):
    s = '%-40s |' % label
    for nm, S, Kinv, S_lo in [('train', obs_h_tr, Kinv_tr, S_lo_tr), ('target', obs_h_tg, Kinv_tg, S_lo_tg)]:
        a0 = np.clip(policy_forward(W, S)[-1], -1, 1); a1 = np.clip(policy_forward(Wn, S)[-1], -1, 1)
        dq = Kinv @ (a1[:, :7].mean(0) - a0[:, :7].mean(0))
        b0_ = np.clip(policy_forward(W, S_lo)[-1], -1, 1); b1_ = np.clip(policy_forward(Wn, S_lo)[-1], -1, 1)
        s += ' %s hold shift (x,y,z) mm %s, a7<0 frac %.3f->%.3f, lift-off lift cmd %.3f->%.3f a7 %.3f->%.3f |' % (nm, (Jp @ dq * 1000).round(1), (a0[:, 7] < 0).mean(), (a1[:, 7] < 0).mean(), (b0_[:, :7] @ Jz).mean(), (b1_[:, :7] @ Jz).mean(), b0_[:, 7].mean(), b1_[:, 7].mean())
    print(s)

def scale_col_about_mean(Wd, idx, c):
    # reduce (c<1) or amplify (c>1) how strongly input idx is read, about its training mean (normalised input 0)
    Wn = {k: v.copy() for k, v in Wd.items()}
    Wn['W0'][:, idx] = Wn['W0'][:, idx] * c
    return Wn

print('reference:'); _ = reach_lateral_eval(W, 'original')
print('\nL-a: weaken the absolute end-effector y reading (obs 46)')
for c in [0.5, 0.0]:
    Wn = scale_col_about_mean(W, 46, c); _ = reach_lateral_eval(Wn, 'eef_y column x %.1f' % c); hold_side(Wn, '   side effects')
print('\nL-b: strengthen the cube y reading (obs 1)')
for c in [2.0, 3.0]:
    Wn = scale_col_about_mean(W, 1, c); _ = reach_lateral_eval(Wn, 'cube_y column x %.1f' % c); hold_side(Wn, '   side effects')
print('\nL-c: strengthen the gripper-to-cube y reading (obs 8), scaled about zero')
for c in [1.5, 2.0]:
    Wn = {k: v.copy() for k, v in W.items()}
    Wn['b0'] = Wn['b0'] + Wn['W0'][:, 8] * (c - 1) * mu[8] / sd[8]; Wn['W0'][:, 8] = Wn['W0'][:, 8] * c
    _ = reach_lateral_eval(Wn, 'g2c_y column x %.1f' % c); hold_side(Wn, '   side effects')
```