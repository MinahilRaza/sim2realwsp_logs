HYPOTHESIS: the only change in the target environment is a faulty pot-position sensor: +9.8 mm constant x bias plus about 3 mm per-axis white noise on pot_pos, handle0/1_xpos and gripper0/1_to_handle0/1. The policy, which reproduces the recorded target actions exactly, follows these corrupted handle positions and fails to grasp or hold.

The recorded target actions equal the policy's output on the recorded target observations (max error 3e-8). There is no action-side corruption, and the arm dynamics are unchanged. Next I will look at how the failures end, to see which mechanism of the sensor fault does the damage. The categories are: never grasped (the bias or noise during the approach), grasped and lifted but dropped (noise during the hold, e.g. gripper opening or arm jitter), and lifted tilted. For every target and matched training episode I will compute the time spent in each phase, the last step with success, the final pot height, and the number of grasp on/off switches. If failures are dominated by drops during holding, the noise matters most; if by missed grasps, the bias.

```python
def summary(D, idx):
    rows=[]
    for e in idx:
        ph = D['phases'][e]; O=D['obs'][e]
        last_succ = np.where(ph[:,5])[0]; last_succ = last_succ[-1] if len(last_succ) else -1
        on0 = np.sum(np.diff(ph[:,2].astype(int))==1); on1=np.sum(np.diff(ph[:,3].astype(int))==1)
        # tilt from quat
        q=O[-1,3:7]; zz = 1-2*(q[0]**2+q[1]**2); tilt=np.degrees(np.arccos(np.clip(zz,-1,1)))
        rows.append([e, D['success'][e], ph[:,2].mean().round(2), ph[:,3].mean().round(2), ph[:,4].mean().round(2), ph[:,5].mean().round(2), last_succ, round(O[-1,2]-0.87,3), on0, on1, round(tilt,1)])
    return pd.DataFrame(rows, columns=['ep','succ','g0frac','g1frac','liftfrac','succfrac','lastsucc','dz_end','on0','on1','tilt_end'])
s_tg = summary(tg, range(20)); s_tg.insert(0,'seed',seeds)
s_tr = summary(tr, seeds); 
print(pd.concat([s_tg, s_tr.add_prefix('tr_')],axis=1).to_string())
```