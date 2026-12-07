HYPOTHESIS: the target door resists opening more than the policy expects (the hinge slows or stalls at 0.16–0.18 rad during the early pull while the arm keeps going). The hand therefore drifts about 2.4 cm in y against the lever and drags finger 1 open. That would also explain the lagging hinge and the slip. The data does not yet separate "door resists more" from "grip is weaker".

Overall a7 statistics in the early pull window are similar between environments (mean 0.094 against 0.113, about 70% positive), so a7 dithering does not explain the slip. A cleaner reading of the zoomed data, with finger 1 on the −y side of the hand, is that the finger-1 pad stays fixed relative to the handle while the hand translates +y at about 1.6 mm per step, with the door nearly stopped. I need to check whether that hand drift (h2e_y changing during the early pull) is larger in the target across episodes, and what the door does then. I'll compare the hinge velocity and the y-drift in aligned windows, and look at the failing target episode 1 in the late phase.

```python
# aligned at t_h (handle>1.5): trajectories of h2e_y, hinge, hinge vel for train(all, successful) vs target
def aligned_mean(O,S,field_idx,offs,eps):
    M=[]
    for i in eps:
        if S[i,1]>=0 and S[i,1]+offs[-1]<500 and S[i,1]+offs[0]>=0:
            M.append(O[i,S[i,1]+np.array(offs),field_idx])
    return np.array(M)
offs=list(range(-10,61,10))
ok_tr_eps=[i for i in range(100) if S_tr[i,1]>=0 and gm_tr[i]>0.3]; ok_tg_eps=[i for i in range(20) if S_tg[i,1]>=0 and gm_tg[i]>0.3]
print("offsets",offs)
for nm,fi in [('h2e_y',11),('h2e_z',12),('h2e_x',10),('hinge',6),('q1',60),('q2',61)]:
    a=aligned_mean(O_tr,S_tr,fi,offs,ok_tr_eps).mean(0); b=aligned_mean(O_tg,S_tg,fi,offs,ok_tg_eps).mean(0)
    print(f"{nm:6s} train",np.round(a,4)); print(f"{nm:6s} targt",np.round(b,4))
# per-step hinge velocity in 0..40 after t_h
def hv(O,S,eps,lo,hi):
    return np.array([ (O[i,S[i,1]+hi,6]-O[i,S[i,1]+lo,6])/(hi-lo) for i in eps if S[i,1]+hi<500])
for lo,hi in [(0,10),(10,20),(20,30),(30,40),(40,60)]:
    print(f"hinge vel {lo}-{hi}: train {hv(O_tr,S_tr,ok_tr_eps,lo,hi).mean():.4f} target {hv(O_tg,S_tg,ok_tg_eps,lo,hi).mean():.4f}")
# target ep1 late phase
ts=np.arange(200,500,20)
print("ep1 target t",ts); print(" hinge",O_tg[1,ts,6].round(3)); print(" handle",O_tg[1,ts,13].round(3)); print(" q1",O_tg[1,ts,60].round(3)); print(" q2",O_tg[1,ts,61].round(3))
print(" d2e",np.round(O_tg[1,ts,7:10],3).T); print(" a7",A_tg[1,ts,7].round(2)); print(" |a|",np.linalg.norm(A_tg[1,ts,:7],axis=1).round(2))
```