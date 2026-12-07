HYPOTHESIS: The only difference in the target is the corrupted cube-position observation (cube_pos and gripper_to_cube_pos): a constant bias (+0.0100, 0, 0) m plus white noise (σ ≈ 3 mm). The bias shifts grasps about 1 cm toward the cube's −x edge, which makes them prone to slipping or missing. Fix A removes the bias at the first layer.

Run 16 confirmed that every other observation channel is uncorrupted and behaves the same in both environments:
- cos/sin are consistent with joint_pos to 1e-7.
- Joint and gripper velocities match finite differences equally well.
- cube_quat is identical at rest.
- Arm states diverge only gradually, through the differing actions.

So input corruption of the cube position is the complete explanation. To predict how much Fix A should help, I'll use the 100 training episodes to measure how failures and drops depend on the true grasp x-offset at first lift. I'll then compare that offset distribution with the target's (shifted ≈ −0.5 cm). If grasps beyond about −2 cm are where drops and failures concentrate in training too, then the bias-induced shift explains the target's excess failures. In that case restoring the training offset distribution (Fix A) should bring the success rate back near the training ~90%.

```python
def first_lift_offsets(D, bx, n):
    o=D['obs']; iss=D['is_success'].astype(bool); rows=[]
    for e in range(n):
        if not iss[e].any(): rows.append((e,np.nan,np.nan,0,int(D['success'][e]))); continue
        t=np.argmax(iss[e]); off=o[e,t:t+10,7].mean()-bx; gqv=o[e,t+5,56]
        drops=((iss[e,:-1]==1)&(iss[e,1:]==0)).sum()
        rows.append((e,off,gqv,drops,int(D['success'][e])))
    return pd.DataFrame(rows,columns=['ep','off_x','gq','drops','succ'])
ftr=first_lift_offsets(tr,0.0,100); ftg=first_lift_offsets(tg,0.0100,20)
bins=[-0.05,-0.02,-0.01,0.0,0.03]
ftr['bin']=pd.cut(ftr.off_x,bins); ftg['bin']=pd.cut(ftg.off_x,bins)
print('TRAIN by first-lift offset bin:\n', ftr.groupby('bin',observed=False).agg(n=('ep','size'),succ=('succ','mean'),anydrop=('drops',lambda d:(d>0).mean()),gq=('gq','median')))
print('TARGET by first-lift offset bin:\n', ftg.groupby('bin',observed=False).agg(n=('ep','size'),succ=('succ','mean'),anydrop=('drops',lambda d:(d>0).mean()),gq=('gq','median')))
print('train never lifted:', ftr.off_x.isna().sum(), ' offset pct', np.nanpercentile(ftr.off_x,[10,50,90]).round(4), ' target pct', np.nanpercentile(ftg.off_x,[10,50,90]).round(4))
print('train failures:', ftr[ftr.succ==0].round(4).to_string())
```