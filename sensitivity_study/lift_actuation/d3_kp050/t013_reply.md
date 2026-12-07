HYPOTHESIS: The target delays every action (arm and gripper) by 3 steps (150 ms) and halves the joint controller stiffness (kp about 25 instead of 50, still critically damped). The loop gain of the lateral/wrist joints (j0, j2, j4, j6) is too high for that delay, so they enter a limit cycle (period 13–16 steps) that ruins alignment and gripper timing.

Other physical changes are ruled out. The gripper opening profile is identical apart from a 3-step shift, held payload residuals are about 0 in both environments, and free-motion parameters match a pure kp and delay change. On chatter-averaged training states a7 is cleanly negative in approach and positive (+0.87 to +0.95) when held, so a calm loop should fix the gripper timing by itself. One further delay effect remains, which is the overshoot of the sagittal descent: 3 steps plus lag at about 2 mm/step. I will compare grasp offsets (g2c at gripper closure and at lift) between environments, and relate training success to the offset, to decide whether anticipation is also needed for the sagittal plane or gripper.

```python
def grasp_info(D,e):
    o=D['obs'][e];a=D['actions'][e,:,7]; r=D['rewards'][e]
    d=np.linalg.norm(o[:,7:10],axis=1); near=np.where((d<0.06)&(a>0))[0]
    tc=int(near[0]) if len(near) else -1
    lift=np.where(o[:,2]>0.84)[0]; tl=int(lift[0]) if len(lift) else -1
    return tc,tl
rows=[]
for nm,D in [('train',tr),('target',tg)]:
    for e in range(len(D['success'])):
        tc,tl=grasp_info(D,e); o=D['obs'][e]
        rows.append(dict(env=nm,seed=int(D['seed'][e]),succ=bool(D['success'][e]),tc=tc,tl=tl,cx=o[tc,7]*1e3,cy=o[tc,8]*1e3,cz=o[tc,9]*1e3,cw=(o[tc,56]-o[tc,57])*1e3,
             lx=o[tl,7]*1e3 if tl>0 else np.nan,ly=o[tl,8]*1e3 if tl>0 else np.nan,lz=o[tl,9]*1e3 if tl>0 else np.nan,lw=(o[tl,56]-o[tl,57])*1e3 if tl>0 else np.nan))
df=pd.DataFrame(rows); pd.set_option('display.width',200)
print(df.groupby('env')[['tc','tl','cx','cy','cz','cw','lx','ly','lz','lw']].describe().T.loc[(slice(None),['mean','std','min','max']),:].unstack().round(1).to_string())
t=df[df.env=='train']; print('train failures:\n',t[~t.succ].round(1).to_string()); print(t[t.succ][['cx','cy','cz','lx','ly','lz','lw']].describe().round(1).to_string())
print(df[df.env=='target'].round(1).to_string())
```