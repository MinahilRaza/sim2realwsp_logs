HYPOTHESIS: cause (1) velocity-feedback instability (fixed by low-passing the velocity readout, edit B); cause (2) a systematic steady-state offset, largest for goal 0 (5.6 cm short, 4.7 cm high), where the policy appears to run against an action/joint limit or relies on body motion that is frozen

Scaling the err5 input columns shrinks the residual error proportionally (goals 1–3: 0.041 → 0.032 m at k=1.5) but goal 0 stays at 0.062 m even at k=1.5, and k=2 destabilizes one sim case, so error gain alone cannot rescue goal 0. I now look at what limits the arm at goal 0: the final joint angles vs. the soft limits, which actions saturate beyond ±1 (the controller clips to ±1, so the policy is asking for more than it can get), the body commands, and the geometric reach (FK of candidate configurations near the final pose to see whether the goal is reachable by moving unsaturated joints). Confirmation: one or more arm actions saturated at the limit in the direction of the goal, or a configuration where the remaining error is in the null-space of the unsaturated joints; this decides whether an output-side edit (e.g. the body-command pathway or the saturated joint) can close the gap.

```python
for e in [0,4,8]:
    d=logs[e]; L=tg['length'][e]
    qf = np.array([d[f'arm_q[{j}]'][L-50:L].mean() for j in range(7)]); af = tg['actions'][e,L-50:L].mean(0)
    des = CENTER + np.clip(af[:6],-1,1)*HALF
    print(f"target r{e} g0: final q {np.round(qf[:6],3)}\n   actions {np.round(af,2)}  (clipped des {np.round(des,3)})  limits low {LOW} up {UP}")
L=400; qf_tr = tr['arm_q'][0,L-50:L].mean(0); af_tr = tr['actions'][0,L-50:L].mean(0)
print(f"train r0 g0: final q {np.round(qf_tr,3)} actions {np.round(af_tr,2)}")
# reachability: fingertip x extent from FK when fully extended in the direction of the goal
goal_b = tg['obs'][0,0,OBS_FIELDS['hist5_target_b']]; print("goal in base frame:", goal_b)
q7 = np.concatenate([qf_tr,[0]]); tip,_ = FK(q7); print("train final tip:", tip.round(3), " err", (goal_b-tip).round(3))
# try sweeping sh1 and el0 to see max reach along goal direction, with wr0 to keep tip orientation; brute force small grid near final pose
best=None
for sh1 in np.linspace(LOW[1], UP[1], 60):
    for el0 in np.linspace(LOW[2], UP[2], 60):
        for wr0 in np.linspace(LOW[4], UP[4], 15):
            q = np.array([qf_tr[0], sh1, el0, qf_tr[3], wr0, qf_tr[5], 0.0]); t,_ = FK(q); dd = np.linalg.norm(goal_b-t)
            if best is None or dd<best[0]: best=(dd,q.copy(),t)
print("best reachable (grid over sh1, el0, wr0): dist %.3f at q %s tip %s" % (best[0], np.round(best[1][:6],3), np.round(best[2],3)))
# how about the Jacobian at the final pose: which joint motion reduces the error, and are those joints saturated?
tip,Jc = FK(q7); err = goal_b - tip
dq_ls = np.linalg.lstsq(Jc[:,:6], err, rcond=None)[0]
print("least-squares joint step to cancel error (rad):", np.round(dq_ls,3), " -> in action units:", np.round(dq_ls/HALF,3))
print("final action (train r0) arm:", np.round(af_tr[:6],3), " + needed =", np.round(af_tr[:6] + dq_ls/HALF,3))
```