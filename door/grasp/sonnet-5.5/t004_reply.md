HYPOTHESIS: the target door or handle has different dynamics (e.g. extra hinge friction or damping, or a return spring), so the door opens later and sometimes not far enough by the last step.

The matched episodes diverge slowly from tiny differences, which is consistent with chaotic contact. The phase table shows two things. First, the successful target episodes open the door later (for example 1: 226→242, 7: 171→238, 6: 168→181, and 9 only at step 497) and sometimes reach a lower hinge angle at the end (ep 1: peak 0.303, final 0.271). Second, the failures look like the same kind in both environments: the gripper stalls about 3 cm from the handle. I'll look at hinge and handle trajectories after the opening starts to see whether the door falls back, and compare opening speed.

```python
def summarize(O, A, idxs, name):
    for i in idxs:
        g=O[i,:,hg]; h=O[i,:,hq]
        ts=np.arange(60,500,40)
        print(name,i,"hinge",np.round(g[ts],2))
        print(name,i,"handle",np.round(h[ts],2), "grip a7", np.round(A[i,ts,7],1))
summarize(O_tr,A_tr,[0,1,3],'tr'); summarize(O_tg,A_tg,[0,1,3],'tg')

# opening speed: mean hinge velocity while hinge in (0.05,0.3) for matched successful
def open_speed(O):
    sp=[]
    for i in range(O.shape[0]):
        g=O[i,:,hg]; m=(g[:-1]>0.05)&(g[:-1]<0.3)
        if m.sum()>3: sp.append(np.diff(g)[m].mean()*20)
        else: sp.append(np.nan)
    return np.array(sp)
sp_tr=open_speed(O_tr[:20]); sp_tg=open_speed(O_tg)
print("speed train", np.round(sp_tr,3)); print("speed target", np.round(sp_tg,3))
print("mean", np.nanmean(sp_tr), np.nanmean(sp_tg))
print("t_open mean (both success)", P_tr.t_open[(P_tr.t_open>0)&(P_tg.t_open>0)].mean(), P_tg.t_open[(P_tr.t_open>0)&(P_tg.t_open>0)].mean())
```