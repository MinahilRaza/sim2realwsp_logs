HYPOTHESIS: The target controller is about 0.56× as stiff and delays actions by 2 steps, so the handle turns slowly under a force limit and the arm drifts into a pull-phase posture; the policy reads that posture as "pull now" and stops pushing the handle while it is still at about 1.1 rad.

The matched-episode timeline supports this. The handle turns at about 0.57× the training rate, matching kp′/kp. The stalled arm sits in the end-of-pull posture (q0 ≈ 0.65), and the policy outputs the pull-phase pattern with j1 ≈ −0.2. I'm resending the causal test unchanged. It replaces one input group at a time in the stalled target frames with matched training values at handle angle 1.0–1.2 and measures the change in pre-clip actions. It also sweeps `handle_qpos` itself. If the posture groups restore push-phase actions (j1 back to about +0.9) while `handle_qpos` has little effect, the policy is relying on posture as its phase cue. That would make the cue weights the right place to edit, in addition to compensating the dynamics.

```python
groups = {'door/handle pos(0-5)':slice(0,6),'hinge(6)':slice(6,7),'door2eef(7-9)':slice(7,10),'h2e(10-12)':slice(10,13),'handle_q(13)':slice(13,14),
          'joint_pos(14-20)':slice(14,21),'cos(21-27)':slice(21,28),'sin(28-34)':slice(28,35),'jvel(35-41)':slice(35,42),'jacc(42-48)':slice(42,49),
          'eef_pos(49-51)':slice(49,52),'eef_quat(52-55)':slice(52,56),'quat_site(56-59)':slice(56,60),'grip_q(60-61)':slice(60,62),'grip_v(62-63)':slice(62,64)}
Wc = {n: load(n) for n in NAMES}
def pre(o): return np.asarray(policy_forward(Wc, o)[5])
fails2 = [2,4,5,11,12,13,14,15]
S, R = [], []
for e in fails2:
    ot = tg['obs'][e, -50:]                      # stalled frames
    otr = tr['obs'][e]
    m = (otr[:,13] > 1.0) & (otr[:,13] < 1.2)
    if m.sum() == 0: m = (otr[:,13] > 0.9) & (otr[:,13] < 1.3)
    if m.sum() == 0: continue
    ref = otr[m].mean(0)
    S.append(ot); R.append(np.tile(ref, (ot.shape[0],1)))
S = np.concatenate(S); R = np.concatenate(R)
base = pre(S)
print('n stalled frames', len(S), ' mean pre-clip out (stall):', np.round(base.mean(0),2))
print('policy intent at train frames h in [1,1.2] (pre-clip):', np.round(pre(R).mean(0),2))
print('\nreplace group by train-matched values -> mean change in pre-clip output j0..j7')
for g, sl_ in groups.items():
    X = S.copy(); X[:, sl_] = R[:, sl_]
    print(f'{g:20s}', np.round((pre(X)-base).mean(0),2))
# swap everything except task variables
X = S.copy()
for g in ['joint_pos(14-20)','cos(21-27)','sin(28-34)','jvel(35-41)','jacc(42-48)','eef_quat(52-55)','quat_site(56-59)','eef_pos(49-51)']:
    X[:, groups[g]] = R[:, groups[g]]
print('all posture groups     ', np.round((pre(X)-base).mean(0),2))
# sensitivity of the output to handle_qpos itself at the stall
print('\nsweep handle_qpos at stall frames (others fixed), mean pre-clip out:')
for hv in [0.0, 0.5, 1.1, 1.4, 1.57]:
    X = S.copy(); X[:,13] = hv
    print(f' h={hv:4.2f}', np.round(pre(X).mean(0),2))
```