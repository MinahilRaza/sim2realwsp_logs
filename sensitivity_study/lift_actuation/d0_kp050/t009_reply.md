HYPOTHESIS: The joint controller stiffness is halved (kp about 25, critically damped), slowing the arm by sqrt(2); this makes the gripper close at the wrong height and the arm sink too little while the fingers close, but the early closing is not (or only weakly) caused by the velocity and acceleration inputs, so another part of the state that differs at the same height must explain it.

The validation refuted part of my previous idea. Converting training descents into target-like velocities and accelerations hardly changes the closing height (0.0121 to 0.0119), so input scaling of velocity and acceleration does not explain the 0.0235 seen in the target. The training median of 0.0121 is over all 100 seeds; on the 20 matched seeds it is 0.020, and the matched seeds show a spread of differences of -11 to +11 mm, so the sign differs by seed. I will therefore patch each observation group from the target state at the same height into the matched training state (and the reverse), one group at a time, to see which group moves the gripper command and the closing height. The group that closes the gap causally is the next thing to understand; if no single group does, it is a combination and I will look at pairs.

```python
def at_relz(d,e,C,level):
    o=d['obs'][e]; t0=int(C[e][0]); rz=o[:,47]-o[:,2]
    ks=[k for k in range(1,t0+1) if rz[k]<=level+0.004 and rz[k]>=level-0.004]
    return ks[0] if ks else None
levels=[0.035,0.028]
groups=list(F.keys())
out=[]
for e in range(20):
    for lv in levels:
        k=at_relz(tg,e,ctg,lv); kt=at_relz(tr,idx[e],ctr,lv)
        if k is None or kt is None: continue
        og=tg['obs'][e][k].astype(float); ot=tr['obs'][idx[e]][kt].astype(float)
        b=run(W,og[None])[0]; bt=run(W,ot[None])[0]
        row=dict(seed=int(tg['seed'][e]),lv=lv,succ=bool(tg['success'][e]),a7_tg=b[7],a7_tr=bt[7],dcross=ctg[e][1]-ctr[idx[e]][1])
        for gname in groups:
            p_=og.copy(); p_[F[gname]]=ot[F[gname]]
            row[gname[:12]]=run(W,p_[None])[0][7]-b[7]
        out.append(row)
D_=pd.DataFrame(out); pd.set_option('display.width',260); pd.set_option('display.max_columns',30)
print(D_.round(2).to_string())
print(D_.groupby('lv').mean(numeric_only=True).round(3).T)
# also which raw obs differ: max |diff| in normalised units at relz 0.028, by field
diffs=[]
for e in range(20):
    k=at_relz(tg,e,ctg,0.028); kt=at_relz(tr,idx[e],ctr,0.028)
    if k is None or kt is None: continue
    diffs.append((tg['obs'][e][k]-tr['obs'][idx[e]][kt])/sd_)
diffs=np.array(diffs); print('n',len(diffs)); 
for gname in groups: print('%-20s mean diff sd-units'%gname, np.round(diffs[:,F[gname]].mean(0),2),' spread', np.round(diffs[:,F[gname]].std(0),2))
```