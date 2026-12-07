HYPOTHESIS: in the target environment the cube's contact behaviour differs (fingers penetrate less / stop at the cube surface, possibly because the cube is heavier or stiffer), so the grip has less margin: brief gripper-opening commands release it, off-centre grasps push it out, and in ep6 the arm fails to lift high enough.

In training the fingers keep sinking into the cube while holding (ep0 separation 0.052 → 0.040 → 0.015 while still lifted), i.e. very soft, deep contact; in the target the separation stays near the cube width or the cube is lost (ep0 held 258 vs 395 steps, ep8 263 vs 352, ep6/15/16 never or barely held). A heavier cube would both stiffen the contact in MuJoCo (stiffness scales with effective mass) and load the arm. I will test the load hypothesis directly: compare the joint-tracking residual q[t+1] − (q[t] + 0.05·a[t]) during the hold phase in both environments (same policy, same controller; a heavier payload should bias the residual against gravity-loaded joints 2/4/6 in the target), and also check the relation of eef height to commanded motion.

```python
def tracking_residual(R, i, mask):
    O=R['obs'][i]; A=R['actions'][i]
    q=O[:,10:17]; res = q[1:]-(q[:-1]+0.05*A[:-1,:7])
    return res[mask[:-1]]
# free-motion phase (steps 10-70, before contact) and hold phase (is_success True)
for name,R in [('train',tr),('target',tg)]:
    free=[]; hold=[]
    for i in range(20):
        m = np.zeros(500,bool); m[10:70]=True; free.append(tracking_residual(R,i,m))
        h = R['is_success'][i].astype(bool); 
        if h.sum()>20: hold.append(tracking_residual(R,i,h))
    free=np.concatenate(free); hold=np.concatenate(hold)
    print(name,'free mean res', free.mean(0).round(4),'\n      hold mean res', hold.mean(0).round(4), ' n_hold', len(hold))
# also per-episode mean residual on joints during hold for matched eps
for i in [0,1,2,6,8]:
    for name,R in [('tr',tr),('tg',tg)]:
        h = R['is_success'][i].astype(bool)
        if h.sum()>20:
            print(i,name, tracking_residual(R,i,h).mean(0).round(4))
```