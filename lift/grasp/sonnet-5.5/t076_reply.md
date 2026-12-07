HYPOTHESIS: gate A (delay the close until gz ≥ −1.5 cm) is too risky. The replay shows that in 9 of 26 high-close episodes the recorded gz never reaches −1.5 cm within 30 steps, because the arm stops descending around the moment it closes. In those episodes (for example tr ep 1, which succeeded) a gate would keep the fingers open and could deadlock the approach. I can't verify the arm's behaviour with fingers held open, so I'm dropping gate A. Gate B (cube more than 3 cm below the gripper → open) only acts in the dropped-or-missed states, where the episode is already lost, so its downside is small.

Next, before settling on gate B alone, I'll check for a second, safe lever on the drops. I'll look at what precedes the 17 drop events: the arm action magnitude, the joint acceleration and the cube tilt in the 10 steps before the cube leaves, versus ordinary hold windows. If drops are preceded by a jerk or by a growing tilt, calming the arm or reacting to the tilt would help.

```python
def window_feats(O, A, e, t0, t1):
    o=O[e,t0:t1]; a=A[e,t0:t1]
    return dict(arm=np.abs(a[:,:7]).mean(), arm_max=np.abs(a[:,:7]).max(), jacc=np.abs(normalize(o)[:,38:45]).mean(), jvel=np.abs(normalize(o)[:,31:38]).mean(),
                tilt=tilt_deg(o[:,3:7]).mean(), tilt_rise=tilt_deg(o[-1,3:7])-tilt_deg(o[0,3:7]), gz=o[:,9].mean()*100, gz_drift=(o[-1,9]-o[0,9])*100, fs=((o[:,56]-o[:,57])*1000).mean())
rows_p=[]
for nm_,O,A,n in (('tr',TR_O,TR_A,100),('tg',TG_O,TG_A,20)):
    for e in range(n):
        for t in drop_events(O,e):
            if t>=14: rows_p.append(dict(env=nm_,ep=e,t=t,**window_feats(O,A,e,t-12,t-2)))
pre=pd.DataFrame(rows_p)
print(pre.round(2).to_string())
# baseline: ordinary hold windows (10 steps) in train, cube z>0.85 for the window and the next 30 steps
base=[]
rs=np.random.default_rng(3)
for e in range(100):
    for t in range(140,450,10):
        if (TR_O[e,t-12:t+30,2]>0.85).all():
            base.append(window_feats(TR_O,TR_A,e,t-12,t-2))
base=pd.DataFrame(base)
print('baseline hold windows n=%d means:'%len(base)); print(base.mean().round(2).to_string())
print('drop-window means:'); print(pre.drop(columns=['env','ep','t']).mean().round(2).to_string())
print('frac of drop windows with tilt>6:', (pre.tilt>6).mean().round(2), '; baseline', (base.tilt>6).mean().round(2), '; gz<-1 drops', (pre.gz<-1).mean().round(2), 'baseline', (base.gz<-1).mean().round(2))
```