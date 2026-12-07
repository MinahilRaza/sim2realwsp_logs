HYPOTHESIS: The target gripper's ramp is about 3x slower. The policy's switch from grasp dip to lift fires on a timing and arm-state schedule tuned to the fast training gripper, so in the target it fires about 8 steps before the fingers reach the carton. A small set of hidden units, led by h1 unit 58, implements that switch.

Run 57 found a consistent switch population. h1 unit 58 is the largest contributor to the rise in dz at lift initiation in both training (increases in 96% of 89 episodes) and target (93%). Units 19, 130 and 3 are also shared across environments. So the dip-to-lift switch is not spread over many units; it has a few identifiable switch units.

I will characterise unit 58. I'll trace its activation through closing in training and target, and correlate it with finger velocity, finger width, joint_vel, joint_acc and eef height. I'll also decompose its pre-activation into h0 contributions and map those back to input groups. If unit 58 is excited by arm deceleration (joint_acc/vel) and only weakly inhibited by finger closing, a targeted edit can increase its finger-motion inhibition. That edit is justified by the slower gripper, since actual finger motion is the right "grasp not complete yet" signal. If finger velocity barely reaches unit 58, that edit would be unjustified.

```python
u=58
def h1u(W,obs,units):
    x,p0,h0_,p1,h1_,out_=policy_forward(W,obs); return p1[:,units],h1_[:,units],h0_
# activation around grasp in a few episodes
for nm,d,idxs in [('TR',tr,[0,9,17]),('TG',tg,[int(np.where(seeds_tg==s)[0][0]) for s in [7,9,4]])]:
    for e in idxs:
        o=d['obs'][e]; w=o[:,60]-o[:,61]; v=o[:,62]-o[:,63]
        vz=np.zeros(500); vz[1:]=np.diff(o[:,51])*1000
        st=np.where((v<-0.02)&(w>0.06))[0]; t0=st[0]-4
        p,h,_=h1u(Wc if nm=='TG' else Wo,o[t0:t0+18],[58,19,130,3])
        print(nm,e,[(t0+i, round(float(w[t0+i]),3), round(float(v[t0+i]),3), round(float(vz[t0+i+1]),1), np.round(h[i],2).tolist()) for i in range(0,18,2)])
# input-group attribution for unit 58 pre-activation: d p1[58] / d x via linearisation through h0 (counterfactual group zeroing to mean)
def group_effect_unit(W, obs, unit):
    base=policy_forward(W,obs)[3][:,unit]
    res={}
    for g,idx in groups.items():
        oo=obs.copy(); oo[:,idx]=NORM['obs_mean'][idx] if 'obs_mean' in NORM else mean[idx]
        res[g]=np.round(float(np.mean(policy_forward(W,oo)[3][:,unit]-base)),2)
    return res
obs_init=np.array([tg['obs'][int(np.where(seeds_tg==s)[0][0]),t] for s,t in pairs])
print('unit58 pre-act at target init states (Fix A): mean',np.round(policy_forward(Wc,obs_init)[3][:,58].mean(),2))
print('effect of setting group to mean on p1[58]:',group_effect_unit(Wc,obs_init,58))
```