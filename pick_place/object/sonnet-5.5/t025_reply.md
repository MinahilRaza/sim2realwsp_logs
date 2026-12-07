HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor). The policy's grasp is a regenerative "dive + anticipatory close": the close starts mid-dive, driven by the dive's own joint-velocity and acceleration signature and by carton proximity, assuming the carton top at the training height. On the shorter carton the fingers therefore reach the tapered top. Only when contact is missed does the policy's contact-triggered close (hand blocked → strong close) grip lower and succeed.

The relative-position map shows the policy's control law near the carton. The downward command strengthens as the carton gets closer along the approach axis (−6 mm/step at rz = 0.12 → −20 mm/step at rz = 0.02) and as the hand gets aligned in x. So it is a self-reinforcing dive that only physical contact stops. The gripper pre-activation depends only weakly on rz (~0.1 per cm), so re-referencing the perceived carton by 1.9 cm would delay the close by roughly one step (~0.5 cm deeper), far short of the ~3 cm needed. There is a separate, much stronger close response when the hand is blocked (g_pre jumps to 3.5-5 when joint speed collapses; seeds 0 and 1 in the target, seed 8 in training). Next I'll decompose the gripper pre-activation into layer-1 unit contributions at three moments in training grasps: pre-onset (onset-4), the anticipatory onset (first g > 0), and the contact-confirmed close (first step after onset where hand speed collapses). If distinct units carry the anticipatory and the contact-triggered close, I can weaken the anticipatory pathway and leave the contact pathway intact. That makes the grip height set by actual contact with whatever carton is present.

```python
def onset_step(ob, e, start=30):
    g = preout(ob[e])[:,7]
    for t in range(start,499):
        if g[t]>0 and g[t-1]<=0 and (g[t:t+3]>0).sum()>=2: return t
    return -1
def stop_step(ob, e, t0):
    qd = np.linalg.norm(ob[e,:,O['joint_vel']],axis=1)
    for t in range(t0+1, min(t0+25,499)):
        if qd[t] < 0.2: return t
    return -1
evs=[]
for e in range(100):
    t0 = onset_step(otr,e)
    if t0<0: continue
    ts_ = stop_step(otr,e,t0)
    if ts_<0: continue
    evs.append((e,t0,ts_))
print(len(evs),'events; median stop-onset', np.median([c-b for a,b,c in evs]))
W2 = W['W2']
def contrib(X):
    _,_,_,_,h1,_ = policy_forward(W,X)
    return h1*W2[7][None,:]
C_pre = contrib(np.stack([otr[e,t-4] for e,t,s in evs]))
C_on  = contrib(np.stack([otr[e,t] for e,t,s in evs]))
C_st  = contrib(np.stack([otr[e,s] for e,t,s in evs]))
print('g_pre medians pre/onset/stop', np.round([np.median(C_pre.sum(1)+W['b2'][7]), np.median(C_on.sum(1)+W['b2'][7]), np.median(C_st.sum(1)+W['b2'][7])],2))
d_on = np.median(C_on-C_pre,0); d_st = np.median(C_st-C_pre,0)
top_on = np.argsort(-d_on)[:12]; top_st = np.argsort(-d_st)[:12]
print('top units onset rise:', [(int(j), round(d_on[j],2), round(d_st[j],2)) for j in top_on])
print('top units stop rise:', [(int(j), round(d_on[j],2), round(d_st[j],2)) for j in top_st])
print('sum of positive d_on', d_on[d_on>0].sum().round(2), 'sum d_st', d_st[d_st>0].sum().round(2))
```