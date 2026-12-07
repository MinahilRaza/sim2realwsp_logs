HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone. A gripper gate referenced to the carton top, active only while the carton is in the start bin, fixes the cause.

The "upward with open fingers" cases occur only in target failure episodes (seeds 1, 5, 15, 25, 35, 37, 40). They follow a gable pinch that already disturbed the carton, so they are the policy's retry reaction to a bad grasp. That situation would not arise under the gate. Elsewhere, near and above the threshold, the fingers-open intent is downward (median −4 to −6 mm in target, −3 to −14 mm in training), so the hand should keep sinking past s0.

What remains is choosing s0 from the closing dynamics. The clamp happens several steps after the close command, while the hand is still sinking, so the clamp height ≈ release height + descent during finger travel, floored by the palm stop. I will measure this per episode in both environments: the start of the close-command run that produced the first clamp, the s at that onset and at the clamp, and the number of steps between them. A release near −2 cm should then predict clamps around −3 cm, the 98%-success band in training.

```python
def close_onset(ob, act_g, tcl):
    # start of the last run of positive gripper commands ending at/just before clamp
    t = tcl
    while t>0 and act_g[t-1] > 0: t -= 1
    return t
rec=[]
for env_,D,cl_,E_ in [('tr',tr,cltr,100),('tg',tg,cltg,20)]:
    for e in range(E_):
        tcl=int(cl_.tclamp[e])
        if tcl<=0: continue
        ob=D['obs'][e]; ag=D['actions'][e,:,7]
        to=close_onset(ob,ag,tcl)
        s_o = ob[to,iez]-(2*ob[to,imz]-0.80); s_c = ob[tcl,iez]-(2*ob[tcl,imz]-0.80)
        smin = min(ob[t,iez]-(2*ob[t,imz]-0.80) for t in range(to, min(tcl+10,500)))
        rec.append(dict(env=env_, e=e, succ=bool(D['success'][e]), t_on=to, t_cl=tcl, steps=tcl-to, s_on=s_o, s_cl=s_c, s_min=smin, vz=(ob[to,iez]-ob[max(to-3,0),iez])/3*1e3))
dfc = pd.DataFrame(rec)
for env_ in ['tr','tg']:
    d_=dfc[dfc.env==env_]
    print(env_, 'steps onset->clamp pct10/50/90', np.percentile(d_.steps,[10,50,90]), '| s_on', np.percentile(d_.s_on,[10,50,90]).round(3), '| s_cl-s_on', np.percentile(d_.s_cl-d_.s_on,[10,50,90]).round(3), '| s_min', np.percentile(d_.s_min,[10,50,90]).round(3), '| vz at onset mm/step', np.percentile(d_.vz,[10,50,90]).round(1))
d_=dfc[(dfc.env=='tr')&(dfc.s_on<-0.02)]
print('train episodes whose close began below -0.02:', len(d_), 'succ', d_.succ.mean().round(2), 's_cl pct', np.percentile(d_.s_cl,[10,50,90]).round(3))
print(dfc[dfc.env=='tg'][['e','succ','t_on','t_cl','steps','s_on','s_cl','s_min']].round(3).to_string())
```