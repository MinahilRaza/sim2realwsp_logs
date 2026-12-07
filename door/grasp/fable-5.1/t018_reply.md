HYPOTHESIS: in the target the grasp cannot carry the pulling load—finger 1 is pushed from ~0.024 to its 0.040 limit while the handle shifts 1.5–2 cm sideways—so either the gripper is weaker (lower finger force) or the handle load/friction changed; the policy's gripper command dithering (open commands during the pull) makes this worse

The phase table confirms it is systematic: in the open phase 75% of target episodes have finger 1 at its limit (mean 0.0394, handle offset −0.020 m) against 0% in training (mean 0.024, offset −0.007), and the eef is already displaced during the pull (−0.0167 vs −0.0096). The door's response to the first pull steps is identical in matched episodes (ep 4: Δhinge 0.073 vs 0.077 for Δy_eef 0.029 vs 0.030), so the door itself is not heavier; the difference arises when the pinch has to carry load. I will now look at the slip onset in all target episodes—when finger 1 starts moving toward 0.040—and list the gripper commands in the preceding steps and the eef–handle displacement, to decide whether the finger is pushed open despite closing commands (weaker gripper) or opens because the policy commanded open.

```python
for e in range(20):
    o=tg['obs'][e]; a=tg['actions'][e]; hq=o[:,13]
    t_turn=np.argmax(hq>1.5) if (hq>1.5).any() else None
    if t_turn is None: print(e,'no turn'); continue
    q0=o[:,60]
    # slip onset: first t>=t_turn-10 with q0 >= 0.038 and staying
    cand=np.where((q0>=0.038)&(np.arange(500)>=t_turn-15))[0]
    if len(cand)==0: print(e,'no slip to limit'); continue
    ts=cand[0]
    # find start of rise: last t before ts where q0 < 0.03
    below=np.where((q0<0.030)&(np.arange(500)<ts))[0]
    t0=below[-1] if len(below) else ts-10
    print(f'ep {e}: t_turn={t_turn} rise {t0}->{ts} | q0 {q0[t0]:.4f}->{q0[ts]:.4f} q1 {o[t0,61]:+.4f}->{o[ts,61]:+.4f} | hy {o[t0,11]:+.3f}->{o[ts,11]:+.3f} hz {o[t0,12]:+.3f}->{o[ts,12]:+.3f} | hinge {o[t0,6]:.3f}->{o[ts,6]:.3f} | a7 during rise: {np.round(a[t0:ts,7],2)}')
```