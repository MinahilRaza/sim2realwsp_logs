HYPOTHESIS: The pot body is 1.2x larger, so each handle sits 2.8 cm higher and 1.4 cm farther out. The policy's approach path (descend while moving outward over the loop) therefore brings the fingers to bar height too early and about 2-3 cm too far inward. The outer finger lands on top of the handle bar and the gripper gets stuck above it, so it never straddles and grasps the bar.

Run 44 showed this clearly in seed 0:
- Training robot0 descends from 6 cm above the handle, moves outward over the bar, and grasps at an offset of about (0, 0, 0).
- In target, both arms stall within about 10-20 steps at roughly 2 cm above the bar.
- Robot0 stalls at y -3.8 cm and robot1 at +8.6 cm inward. Joint velocity is near zero and the fingers stay open, so they never close around the bar.

With about 7.5 cm finger opening, a gripper centred 3.8 cm inward puts the outer finger right on the bar.

Next I'll test this across all episodes and both arms. For each arm I'll record:
- the radial (y) offset when the grip site first comes within 3 cm above bar height;
- whether it then gets stuck above the bar;
- whether it grasps.

If landing is explained by this entry offset in both environments, with a threshold around -2.5 cm, the fix should make the policy move farther outward, or approach higher, before it descends.

```python
def approach_stats(D, d0, d1):
    rows=[]
    for e in range(D['obs'].shape[0]):
        for r,(d) in enumerate((d0,d1)):
            dd = d[e]; ph = D['phases'][e]
            sgn = 1.0  # pot-frame y: + is outward for handle0; for handle1 outward is -y
            y = dd[:,1] if r==0 else -dd[:,1]   # radial offset, + = outward of bar
            z = dd[:,2]
            ent = np.argmax(z[:150] < 0.03) if (z[:150]<0.03).any() else -1
            # stuck: z stays in [0.012, 0.035] for 40 steps within steps 20-150
            above = (z[20:150] > 0.012) & (z[20:150] < 0.035)
            run=0; mx=0
            for v in above:
                run = run+1 if v else 0; mx=max(mx,run)
            g = ph[:,2+r]
            rows.append(dict(r=r, ent=ent, y_ent=y[ent] if ent>=0 else np.nan, z0=z[0], y0=y[0],
                             stuck=mx>=40, gfirst=int(np.argmax(g)) if g.any() else -1, gfrac=g.mean()))
    return pd.DataFrame(rows)
A_tr = approach_stats(tr,d0r,d1r); A_tg = approach_stats(tg,d0t,d1t)
for nm,A in [('TRAIN',A_tr),('TARGET',A_tg)]:
    for r in (0,1):
        a = A[A.r==r]
        print(nm,'robot',r,'z0 %.3f y0 %.3f | y_ent mean %.3f | stuck %.2f | grasp-ever %.2f | gfrac %.2f' %
              (a.z0.mean(), a.y0.mean(), a.y_ent.mean(), a.stuck.mean(), (a.gfirst>=0).mean(), a.gfrac.mean()))
# relation y_ent vs stuck (pooled)
P = pd.concat([A_tr.assign(env='tr'),A_tg.assign(env='tg')])
P['ybin']=pd.cut(P.y_ent,[-0.2,-0.06,-0.04,-0.03,-0.02,-0.01,0,0.1])
print(P.groupby(['ybin','env'],observed=True).agg(n=('stuck','size'),stuck=('stuck','mean'),gfrac=('gfrac','mean')).round(2))
```