HYPOTHESIS: The target cube is about 3x heavier. The policy's torque-like commands supply payload support sized for the light training cube (about 0.9 mm/step-equivalent against the 2.6 now needed). With the heavy cube, held cubes therefore sag, and marginal grasps never start lifting, so they stall on the table (3 of 20 target episodes, 0 of 100 in training). A gripper-closed payload feed-forward is the physically matched correction.

The gate check supports Fix A's choice of h1[191]. Its gate value (h+1)/2 is 0.99 in normal lift-off, 0.95 in the target stalls, 0.98-0.99 in holds, and 0.00 in open reach. The holding units would be poor gates: h1[125] gives only 0.58 and h1[64] 0.25 in stalls, exactly where support is needed most. The only false positive of h191 is closed-empty states (0.99), where the extra +1.6 mm/step merely raises the hover by about 3 mm. Before finalising, I want the feed-forward's size and direction to rest on a robust estimate, not a single median. I will look at the stored per-pair hold differences, bootstrap the per-joint median over pairs, and cross-check with an unmatched estimate: the mean held action of all 100 training episodes against all 20 target episodes. If the bootstrap interval is tight around (j1 -0.046, j3 +0.027, j5 +0.022) and the two estimates agree, I keep the physical magnitude rather than enlarging it to fit the stall episodes.

```python
print("dff:",np.round(dff,4)); print("dff_med",np.round(dff_med,4)); print("dff_mean",np.round(dff_mean,4))
print("D shape", getattr(D,'shape',None), type(D))
Dm=np.array(D) if not isinstance(D,dict) else None
if Dm is not None and Dm.ndim==2:
    rng_=np.random.default_rng(0)
    bs=np.array([np.median(Dm[rng_.integers(0,len(Dm),len(Dm))],0) for _ in range(2000)])
    print("bootstrap median per joint: 5%",np.round(np.percentile(bs,5,0),4)," 95%",np.round(np.percentile(bs,95,0),4))
    print("per-pair uz of difference (mm/step):", np.round((0.05*Dm[:,:7]@Jz)*1e3,2))
# unmatched estimate: mean held action, late hold t>=200, steady cube
def held_mean_action(O,A,E):
    out=[]
    for i in E:
        m=(O[i,:,2]>0.845)&(np.arange(500)>=200)
        if m.sum()>100: out.append(A[i,m].mean(0))
    return np.array(out)
ht_=held_mean_action(Otr,Atr,range(100)); hg_=held_mean_action(Otg,Atg,range(20))
print("unmatched held-mean diff (tg-tr):", np.round(hg_.mean(0)-ht_.mean(0),4), " n",len(ht_),len(hg_))
print("uz of unmatched diff %.2f mm/step; uz of dff %.2f; train held uz %.2f target held uz %.2f"%(0.05*(hg_.mean(0)-ht_.mean(0))[:7]@Jz*1e3, 0.05*dff[:7]@Jz*1e3, 0.05*ht_.mean(0)[:7]@Jz*1e3, 0.05*hg_.mean(0)[:7]@Jz*1e3))
```