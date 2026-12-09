HYPOTHESIS: The policy starts reversing the base motion (lateral velocity sign flip) only when the box yaw error is a few degrees. That is correct for training dynamics (velocity response ≈ 0.1 s). In the target the reversal takes effect about 0.5 s later (measured vy follows the command with ~0.45 s lag) and the base keeps pushing, so the box over-rotates by 10-30° and the policy has to correct in reverse repeatedly.

In target 0 the raw lateral command flips from -11 to +3 between e = +5° and e = 0°. The measured vy only turns positive about 0.6 s later, by which time e has reached -14°. In target 2 the policy similarly reverses vx at e ≈ 0, with the measured response trailing. The box-yaw-rate column is dominated by mocap jitter (spikes of ~100°/s), so I will judge rotation from e itself. To confirm that this is a target-specific overshoot and not something the policy also does in training, I will look at training windows around the moment e first drops below 5°. The comparison covers what the policy commands, how quickly the measured velocity follows, and how far e overshoots below 0. If training shows the same command reversal near e ≈ 0-5° but the velocity follows within about 0.1 s and e stays ≥ -5°, delay-induced overshoot is confirmed as the mechanism.

```python
def window_tr(k, center, before=60, after=90, every=6):
    n=int(tr['length'][k]); o=tr['obs'][k,:n]; e=np.rad2deg(np.arctan2(o[:,44],o[:,45]))
    raw=tr['actions'][k,:n]; cv=tr['vel_command'][k,:n]; lv=tr['base_lin_vel_b'][k,:n]; av=tr['base_ang_vel_b'][k,:n]; ph=tr['phases'][k,:n]
    ff=tr['forearm_force'][k,:n,0]
    idx=np.arange(max(0,center-before), min(n,center+after), every)
    return pd.DataFrame({'t':(idx*0.02).round(2),'e':e[idx].round(1),'near':ph[idx,0].astype(int),'F':ff[idx].round(0),
        'gx':o[idx,31].round(2),'gy':o[idx,32].round(2),'r0':raw[idx,0].round(1),'r1':raw[idx,1].round(1),'r2':raw[idx,2].round(1),'cvx':cv[idx,0].round(2),'cvy':cv[idx,1].round(2),'cwz':cv[idx,2].round(2),
        'mvx':lv[idx,0].round(2),'mvy':lv[idx,1].round(2),'mwz':av[idx,2].round(2),'r3':raw[idx,3].round(1),'r4':raw[idx,4].round(1),'r5':raw[idx,5].round(1),'r6':raw[idx,6].round(1),'r7':raw[idx,7].round(1),
        'ex':o[idx,19].round(2),'ey':o[idx,20].round(2)})
for k in [3,9]:
    n=int(tr['length'][k]); o=tr['obs'][k,:n]; e=np.arctan2(o[:,44],o[:,45]); i0=np.where(e<np.deg2rad(5))[0][0]
    print('train',k,'first e<5deg at step',i0, 'min e after', np.rad2deg(e[i0:].min()).round(1)); print(window_tr(k,i0).to_string())
```