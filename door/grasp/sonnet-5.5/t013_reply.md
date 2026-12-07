HYPOTHESIS: in the target the gripper closes about 9% less effectively (a weaker closing actuator). The grasp on the handle therefore breaks at the end of the turn, when finger 1 is pushed to its open limit. This happens in all successful target episodes, so it is systematic.

The step-2 comparison is clean. With identical states and identical a7 sign, the finger closes by 0.00249 per step in training and 0.00229 in the target (about 9% less), while the non-closing cases are identical. The response is the same for a7 = 0.024 and a7 = 0.215, which confirms that only the sign of a7 matters, i.e. the gripper command is a sign-integrator. Next I'll check how universal the "slip" event is (q1 jumping to its limit during the pull) in the target against training, when it occurs relative to the turn and pull, and whether a7 is negative or hovering at those moments.

```python
def slip_events(O, thr=0.0385):
    out=[]
    for i in range(O.shape[0]):
        q1=O[i,:,60]; h=np.abs(O[i,:,hq])
        # first time after handle>1.0 that q1>thr
        idx=np.where((h>1.0)&(q1>thr))[0]
        t_slip = idx[0] if len(idx) else -1
        t_h = np.argmax(h>1.5) if (h>1.5).any() else -1
        t_h1 = np.argmax(h>1.0) if (h>1.0).any() else -1
        out.append((t_h1,t_h,t_slip))
    return np.array(out)
S_tr=slip_events(O_tr); S_tg=slip_events(O_tg)
print("train: frac eps with slip", (S_tr[:,2]>=0).mean(), " (among those with handle>1.5:", ((S_tr[:,2]>=0)&(S_tr[:,1]>=0)).sum(), "/", (S_tr[:,1]>=0).sum(),")")
print("target: frac eps with slip", (S_tg[:,2]>=0).mean(), ((S_tg[:,2]>=0)&(S_tg[:,1]>=0)).sum(), "/", (S_tg[:,1]>=0).sum())
print("target t(handle>1.0), t(handle>1.5), t_slip:\n", S_tg.T)
print("train first 20:\n", S_tr[:20].T)
# mean a7 in window [t_h1, t_h1+40] relative
def a7win(A,S,lo,hi):
    return np.array([A[i,max(S[i,0]+lo,0):S[i,0]+hi,7].mean() if S[i,0]>=0 else np.nan for i in range(len(S))])
print("mean a7 window [t_h1-20,t_h1+20] train", np.nanmean(a7win(A_tr,S_tr,-20,20)), "target", np.nanmean(a7win(A_tg,S_tg,-20,20)))
print("mean frac a7>0 in window train", np.nanmean([ (A_tr[i,S_tr[i,0]-20:S_tr[i,0]+20,7]>0).mean() for i in range(100) if S_tr[i,0]>=20]),
      "target", np.nanmean([ (A_tg[i,S_tg[i,0]-20:S_tg[i,0]+20,7]>0).mean() for i in range(20) if S_tg[i,0]>=20]))
```