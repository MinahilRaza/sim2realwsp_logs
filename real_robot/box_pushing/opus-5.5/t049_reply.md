HYPOTHESIS: The main cause is the target's ±0.15 velocity cap (with the base's longer lag). The base becomes slow relative to the arm, which is not slowed, so arm sweeps that in training happen once the base has moved into position now meet the box early and knock it the wrong way. Fix A removes the direction distortion but not this arm/base timing mismatch.

The side-by-side of rollout 15 makes this concrete. In training, the robot backs off and side-steps around the box for 1.7 s, then makes contact (40 N) and pushes e from 20° to 3° in about 1 s. In the target, the robot makes the same manoeuvre at half speed. Then at t ≈ 2.0-2.5 s the box is knocked the wrong way (e from 19° to 29°, corner error from 0.38 to 0.45) while the robot is backing away (rx 0.87 → 1.02). Since the base was moving away, something other than a base push must have struck the box, probably the arm. I will compare the arm commands and the measured arm joints over the first 3 s of the two rollouts (sh0, el0, el1, wr0 targets and positions), together with ee_to_box, to see whether an arm sweep happens at the same moment in the target, relative to the base progress, as in training. If the target's arm sweep starts while the robot is still closer to the box (the base lagging behind its training trajectory), the arm/base timing mismatch is confirmed as a separate mechanism, which Fix A cannot fix.

```python
def arm_tl(src,k,t_end,every):
    if src=='tr':
        n=int(tr['length'][k]); o=tr['obs'][k,:n]; a=tr['actions'][k,:n]; tt=np.arange(n)*0.02; F=tr['forearm_force'][k,:n,0]
    else:
        p=P[k]; o=arr(p,'obs',46); a=arr(p,'raw',8); tt=p['t'].values-p['t'].values[0]; F=np.full(len(tt),np.nan)
    rows=[]
    for t0 in np.arange(0,t_end,every):
        i=np.searchsorted(tt,t0)
        rows.append(dict(t=round(tt[i],2), e=np.rad2deg(np.arctan2(o[i,44],o[i,45])).round(0), arm_cmd=np.round(np.clip(a[i,3:8],-1,1),1).tolist(), arm_q=np.round(o[i,9:14],2).tolist(),
                         e2b=np.round(o[i,19:22],2).tolist(), vmeas=np.round(o[i,[0,1,5]],2).tolist(), F=F[i]))
    return pd.DataFrame(rows)
print('TRAIN 15'); print(arm_tl('tr',15,2.6,0.12).to_string())
print('TARGET 15'); print(arm_tl('tg',15,3.6,0.2).to_string())
```