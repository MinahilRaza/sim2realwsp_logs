HYPOTHESIS: The target cube is about 3× heavier: the matched sustained hold command ratio has median 2.93 across 16 episode pairs. The policy's implicit payload compensation, gated by its "holding" units, is sized for the light cube, so lifts stall in marginal grasps and holds sag/slip lower.

The within-training size dependence is too weak to read (1.33× mass range, corr 0.13). The matched comparison is consistent, though: 15 of 16 pairs show a 2.3-3.3× larger vertical hold command in the target, median 2.93. That fits the target needing about 2× the training payload compensation on top of what the policy learned. The measured action difference (j1 −0.057, j3 +0.016, j5 +0.020) is indeed ≈ 2× the training hold actions. The feed-forward needs a gate that is on whenever the gripper is carrying the cube, including marginal grasps like ep 6, and off during reach and empty-handed regrasps. I will tabulate candidate gate units (125, 64, 191, 218 and the combination (h125−h64)/2) over finer phases in both datasets: reach, open near cube, closing on cube on table, lifted/held, closed empty-handed, and the ep-6 stall. A combination that is ≈0 in reach/empty and ≈1 in held and stall states would be the right gate; otherwise I need a different signal.

```python
def phases(O):
    X=O.reshape(-1,60); cz=X[:,2]; d=np.linalg.norm(X[:,7:10],axis=1); w=X[:,56]-X[:,57]
    E=O.shape[0]; tt=np.tile(np.arange(500),E); ep=np.repeat(np.arange(E),500)
    P={}
    P['reach far']=(d>0.05)&(cz<0.825)&(tt>5)
    P['open near cube']=(d<0.02)&(cz<0.825)&(w>0.065)
    P['closing, cube on table']=(d<0.025)&(cz<0.823)&(w<0.06)&(w>0.035)
    P['lifted held']=(cz>0.845)&(w<0.06)&(d<0.04)
    P['low held 0.823-0.84']=(cz>0.823)&(cz<0.84)&(w<0.06)&(w>0.035)&(d<0.025)
    P['closed empty']=(w<0.03)&(d>0.03)&(cz<0.83)
    return X,P,ep,tt
for nm,O in [('train',Otr),('target',Otg)]:
    X,P,ep,tt=phases(O); _,_,_,_,hh,_=policy_forward(W0,X)
    print(nm)
    for k,m in P.items():
        if m.sum()==0: print('  ',k,'n=0'); continue
        g=(hh[m,125]-hh[m,64])/2
        print(f"   {k:26s} n={m.sum():6d} u125 {hh[m,125].mean():+.2f} u64 {hh[m,64].mean():+.2f} u191 {hh[m,191].mean():+.2f} u218 {hh[m,218].mean():+.2f} g {g.mean():+.2f} (sd {g.std():.2f}, p10 {np.percentile(g,10):+.2f} p90 {np.percentile(g,90):+.2f})")
X6=Otg[6,140:500]; _,_,_,_,hh6,_=policy_forward(W0,X6); g6=(hh6[:,125]-hh6[:,64])/2
print('ep6 target stall t140-500: u125 %.2f u64 %.2f u191 %.2f g %.2f'%(hh6[:,125].mean(),hh6[:,64].mean(),hh6[:,191].mean(),g6.mean()))
```