HYPOTHESIS: the stiff target contact converts imprecise approaches into failures: when the gripper descends with a lateral offset of ~1–1.5 cm on a diagonally yawed cube, a finger lands on the cube's corner and tips it into a wedged, tilted state (the policy keeps pushing down and never lifts or releases), and off-centre squeezes push the cube out; the soft training contact used to absorb these errors.

The wedge mechanism is now clear: in target ep16 the gripper descends with a 1.4 cm y-offset while the cube is yawed 38°, so finger 2's path intersects the cube corner; the cube tilts progressively (2°→34°) as the eef descends from 0.848 to 0.840, finger 2 stays blocked at −0.040, finger 1 closes to 0.018, and the policy dithers for 400 steps. To decide whether a better lateral centring before the descent is a worthwhile and feasible lever, I will quantify over all 100 training and 20 target episodes the lateral offset |gripper_to_cube_xy| when the eef first crosses z = 0.85 and at the close onset, together with the first-attempt outcome (lift within 40 steps, cube loss, or wedge), to see how outcome correlates with offset and how precise the policy's centring is.

```python
def first_attempt(R,i):
    O=R['obs'][i]; A=R['actions'][i]; s=R['is_success'][i]
    z=O[:,47]; t85 = np.argmax(z<0.85)
    off85 = np.linalg.norm(O[t85,7:9])
    # close onset: first t>60 where finger sep < 0.075
    sep=O[:,56]-O[:,57]; tc = np.argmax((sep<0.075)&(np.arange(500)>60))
    offc = np.linalg.norm(O[tc,7:9]); dzc = O[tc,9]
    yaw = np.degrees((yaw_of(O[tc,3:7])-yaw_of(O[tc,48:52]))%(np.pi/2))
    lifted = s[tc:tc+40].any()
    tiltmax = max(tilt_of(O[t,3:7]) for t in range(t85, tc+5))
    return dict(t85=t85, off85=round(off85,4), tc=tc, offc=round(offc,4), dzc=round(dzc,3), relyaw=round(yaw,0), tilt_pre=round(tiltmax,0), lifted40=lifted, succ=R['success'][i], nlift=s.sum())
def yaw_of(q): return Rot.from_quat(q).as_euler('zyx')[0]
rows=[dict(env='tr',ep=i,**first_attempt(tr,i)) for i in range(100)]+[dict(env='tg',ep=i,**first_attempt(tg,i)) for i in range(20)]
fa=pd.DataFrame(rows)
print(fa[fa.env=='tg'].to_string(index=False))
print('TRAIN: lifted within 40 steps of close:', fa[fa.env=='tr'].lifted40.mean(), ' offset at z=0.85 mean', fa[fa.env=='tr'].off85.mean().round(4), ' offset at close mean', fa[fa.env=='tr'].offc.mean().round(4))
print(fa[fa.env=='tr'].groupby('lifted40')[['off85','offc','relyaw','tilt_pre']].mean().round(3))
print(fa[fa.env=='tr'].groupby(pd.cut(fa[fa.env=='tr'].off85,[0,0.005,0.01,0.015,0.02,0.05]))['lifted40'].agg(['mean','count']))
```