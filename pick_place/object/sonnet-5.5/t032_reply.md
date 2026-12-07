HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor). The policy's anticipatory close is effectively timed in absolute height for the training carton's top, and the network has no carton-height pathway, so it closes at or above the shorter carton's tapered top and the grasps pinch, miss or slip.

The gate signal s = ez - (2·mz - 0.80) (hand height above the estimated carton top) separates the cases well. While holding, lifting or carrying, s ≤ -0.005 (grasp), ≤ -0.048 (lift) and ≤ -0.085 (carry) at the 99th-100th percentile in both environments, so a gate that only acts for s above about -0.01 never touches the hold. In the target, every fatal clamp happened at s = -0.012…+0.003 and every successful first clamp at s = -0.018…-0.035. Training shows the same physics: clamps at s ∈ [-0.036, -0.021] succeed 96% of the time, while those at s ∈ [-0.021, -0.006] succeed only 60%. So the gate midpoint belongs at s0 ≈ -0.01 (close allowed only once the hand is ≥1 cm below the top), a threshold set by the training carton's own outcome statistics, not by target episodes. To choose the penalty strength K, I'll measure the gripper pre-activation in grasp-approach windows (onset-15 to clamp+3) of both environments, split by s above the gate (s > -0.005) and below. K should push nearly all above-gate closing drive below 0, including stop-reflex values if the hand is blocked on top of the carton.

```python
def g_by_s(ob, cl, sg):
    above=[]; below=[]
    for _,r in cl.iterrows():
        t=int(r.tclamp)
        if t<0: continue
        e=int(r.ep)
        X = ob[e, max(t-15,0):t+4]; g = preout(X)[:,7]; s = sg[e, max(t-15,0):t+4]
        above.append(g[s>-0.005]); below.append(g[s<=-0.015])
    return np.concatenate(above), np.concatenate(below)
for name,ob,cl,sg in [('train',otr,cltr,str_),('target',otg,cltg,stg_)]:
    A,B = g_by_s(ob,cl,sg)
    print(name,'above gate n=%d g pct 50/90/95/99/max:'%len(A), np.round(np.percentile(A,[50,90,95,99,100]),2), '| frac>0 %.2f'%(A>0).mean())
    print(name,'below gate n=%d g pct 50/90/95/99:'%len(B), np.round(np.percentile(B,[50,90,95,99]),2), '| frac>0 %.2f'%(B>0).mean())
# also all target steps 30-200 with s>-0.005 (any situation)
m = np.zeros_like(stg_,bool); m[:,30:200]=True; m &= stg_>-0.005
gA = preout(otg[m])[:,7]
print('target all steps 30-200 above gate: n',m.sum(),'g pct 90/95/99/max', np.round(np.percentile(gA,[90,95,99,100]),2))
```