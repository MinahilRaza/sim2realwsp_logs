HYPOTHESIS: the policy's gripper regulator reads mainly finger 2 (J(a7)/∂x61 = −0.39 vs small for x60), so in the target's one-sided grasp — lever pushing finger 1 to its limit while finger 2 closes freely — the policy sees a "closed" gripper and does not clamp, letting the lever slide; firmer clamping is known to reduce slip (frac_close vs f1max: r = −0.57 train, −0.78 target).

The correlations show within both environments that more closing during the pull keeps finger 1 from being pushed open and reduces slip, so strengthening the clamp is the right direction. Now I check the gripper-reading asymmetry causally: for contact-phase states from both environments I compute the policy's a7 (i) as is, (ii) with finger 1's observations replaced by mirrored finger 2 (x60←−x61, x62←−x63), (iii) with finger 2 replaced by mirrored finger 1, and (iv) both fingers replaced by their mean. If a7 changes strongly in (iii) but little in (ii), the policy indeed reads finger 2, and a symmetrised reading ("W0 reads the mean finger") would make it respond to finger 1 being forced open. I also check normalisation symmetry (obs_mean/var of 60 vs 61, 62 vs 63) which such an edit relies on.

```python
mu=NORM['obs_mean']; var=NORM['obs_var']
print("mean 60,61:",mu[60],mu[61]," sd:",np.sqrt(var[60]),np.sqrt(var[61]))
print("mean 62,63:",mu[62],mu[63]," sd:",np.sqrt(var[62]),np.sqrt(var[63]))
print("W0 col norms 60..63:",np.linalg.norm(W['W0'][:,60:64],axis=0).round(3))
def a7_variants(O):
    o0=O.copy()
    oA=O.copy(); oA[:,60]=-O[:,61]; oA[:,62]=-O[:,63]      # finger1 := mirrored finger2
    oB=O.copy(); oB[:,61]=-O[:,60]; oB[:,63]=-O[:,62]      # finger2 := mirrored finger1
    oC=O.copy(); m=(O[:,60]-O[:,61])/2; mv=(O[:,62]-O[:,63])/2; oC[:,60]=m; oC[:,61]=-m; oC[:,62]=mv; oC[:,63]=-mv
    return [policy_act(W,o)[:,7] for o in (o0,oA,oB,oC)]
for O,lab_ in [(tr['obs'],'train'),(tg['obs'],'target')]:
    hz=O[:,:,6]; hq=O[:,:,13]; d=np.linalg.norm(O[:,:,10:13],axis=2)
    for name,m in [('turn',(np.abs(hq)>0.3)&(np.abs(hq)<1.3)),('pull',(hz>0.05)&(hz<0.3)),('hold',hz>0.3)]:
        X=O[m][::5]
        r=a7_variants(X)
        print(f"{lab_} {name}: n={len(X)} a7 orig {r[0].mean():+.3f} | f1:=f2 {r[1].mean():+.3f} (mean|Δ| {np.abs(r[1]-r[0]).mean():.3f}) | f2:=f1 {r[2].mean():+.3f} (mean|Δ| {np.abs(r[2]-r[0]).mean():.3f}) | both:=mean {r[3].mean():+.3f} (|Δ| {np.abs(r[3]-r[0]).mean():.3f})  f1 {X[:,60].mean():.3f} f2 {-X[:,61].mean():.3f}")
```