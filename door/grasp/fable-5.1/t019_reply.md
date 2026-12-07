HYPOTHESIS: the target gripper cannot hold the pulling load: finger 1 (on the trailing side of the pull) is pushed from ~0.029 to its hard stop (0.039–0.040) within ~5 steps while the hand shifts ~1 cm sideways relative to the handle, even when the policy commands closing; so either the finger actuator is weaker or the door load is higher than in training

The slip onset is consistent across all 16 affected target episodes: a fast 5–7-step rise of finger 1 to its stop with hy decreasing by ~0.9 cm and hz increasing ~0.4 cm, occurring mid-pull (hinge 0.14–0.25) or as a slow drift when pulling against the 0.4 rad limit (eps 11, 13, 17) despite positive commands. To separate "weaker gripper" from "heavier door", I will compare the arm's joint tracking (realised Δq versus commanded 0.05·a) during the pull before the slip in matched episodes—a heavier door would make the impedance-controlled arm lag more—and compute the hinge-per-metre ratio after the slip (a rigid hook should restore ~2.45 rad/m).

```python
def tracking(o,a,t0,t1):
    dq=o[t0+1:t1+1,14:21]-o[t0:t1,14:21]; cmd=0.05*a[t0:t1,:7]
    return (dq*cmd).sum(0)/(cmd*cmd).sum(0), np.linalg.norm(dq-cmd*0.15,axis=1).mean()
for e in [4,6,8,12,15,19]:
    o1,a1,o2,a2=tr['obs'][e],tr['actions'][e],tg['obs'][e],tg['actions'][e]
    hq1=o1[:,13]; hq2=o2[:,13]
    t1=np.argmax(hq1>1.4); t2=np.argmax(hq2>1.4)
    r1,_=tracking(o1,a1,t1,t1+8); r2,_=tracking(o2,a2,t2,t2+8)
    # post slip ratio in target
    q0=o2[:,60]; ts=np.argmax((q0>0.038)&(np.arange(500)>t2)); 
    hinge=o2[:,6]; te=np.argmax(hinge>0.3) if (hinge>0.3).any() else 499
    ds=np.linalg.norm(o2[te,49:52]-o2[ts,49:52]); dth=hinge[te]-hinge[ts]
    # training ratio in the same hinge interval
    h1=o1[:,6]; a_=np.argmax(h1>hinge[ts]); b_=np.argmax(h1>0.3); ds1=np.linalg.norm(o1[b_,49:52]-o1[a_,49:52]); dth1=h1[b_]-h1[a_]
    print(f'ep {e}: pre-slip tracking tr {np.round(r1,2)} | tg {np.round(r2,2)} || post-slip dtheta/m tg {dth/ds:.2f} (hinge {hinge[ts]:.2f}->{hinge[te]:.2f}) vs tr same interval {dth1/ds1:.2f}')
```