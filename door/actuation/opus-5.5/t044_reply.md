The time courses separate force from decision.

In training episode 4, through the latch region (handle 1.0 to 1.2) the policy holds about +0.85/+1/+0.7/+1 on joints 0–3. It only lowers a1 toward 0 (the pulling phase) once the handle is past about 1.4 and the hinge is moving. Target success episode 3 does the same, only slower.

In failing target episode 4, the pattern breaks at about t=218, at handle 1.03. During one trough of the slow oscillation, a7 hits −1 and the fingers open fully (gripper_qpos 0.035 to 0.040). The end effector shifts about 4 mm down and sideways relative to the handle (handle_to_eef z 0.009 to 0.018). After that a1 decays to about 0 while a2 and a3 stay saturated at +1, and everything freezes at handle 1.09, just below the 1.13 latch.

So the stall looks like a policy decision: it stops pushing with the shoulder (joint 1) as if the turn were finished, rather than pushing at full effort and failing. Next I will check this causally. In the stalled states of all 8 failing target episodes, I will swap each observation group for its value in the matched training episode at the same handle angle and see which inputs move a1 back toward the pushing value. If the gripper opening or the end-effector offset relative to the handle restores a1, the cause is a state shift driven by the oscillation. If only joint positions do, it is the posture deflection of the soft servo.

```python
W = current_weights()
fails = [e for e in range(20) if S_tg[e]==0 and e!=9]
groups = {'door_pos':range(0,3),'handle_pos':range(3,6),'hinge':[6],'d2e':range(7,10),'h2e':range(10,13),'hq':[13],
          'qpos(+cos,sin)':list(range(14,35)),'qvel':range(35,42),'qacc':range(42,49),'eef_pos':range(49,52),
          'eef_quat':range(52,60),'grip_q':[60,61],'grip_v':[62,63]}
res = {g:[] for g in groups}; base=[]; refa=[]
for e in fails:
    ts = np.arange(400,500)                     # stalled phase
    stall = O_tg[e, ts]
    hq_s = stall[:,13].mean()
    tref = int(np.argmin(np.abs(O_tr[e,:200,13]-hq_s)))  # matched train ep at same handle angle (pre-latch push)
    ref = O_tr[e, max(tref-3,0):tref+4].mean(0)
    a0 = policy_act(W, stall); base.append(a0.mean(0)); refa.append(policy_act(W, ref[None])[0])
    for g, ix in groups.items():
        o = stall.copy(); o[:, list(ix)] = ref[list(ix)]
        res[g].append(policy_act(W, o).mean(0))
base=np.array(base); refa=np.array(refa)
np.set_printoptions(precision=2, suppress=True)
print('fail eps', fails)
print('stall actions mean      ', base.mean(0))
print('train ref (same hq) mean', refa.mean(0))
for g in groups:
    print(f'{g:15s}', np.array(res[g]).mean(0), ' a1 per ep:', np.array(res[g])[:,1])
print('stall vs ref obs differences (mean over eps):')
for g, ix in groups.items():
    d = np.array([O_tg[e,400:500][:, list(ix)].mean(0) - O_tr[e, int(np.argmin(np.abs(O_tr[e,:200,13]-O_tg[e,400:500,13].mean()))), list(ix)] for e in fails])
    if g in ('qpos(+cos,sin)',): d = d[:, :7]
    print(f'  {g:15s}', d.mean(0)[:8])
```