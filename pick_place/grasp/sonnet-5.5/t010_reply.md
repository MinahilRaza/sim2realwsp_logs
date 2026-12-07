HYPOTHESIS: In training the policy waits to lift while the fingers are still closing quickly (high finger closing velocity suppresses the lift) and lifts once the finger velocity decays at contact. In the target the speed-capped gripper closes at only ~0.024 m/s per finger, which the network reads as "fingers nearly settled", so it lifts before contact.

The counterfactual at the 61 training lift onsets shows the finger gap barely matters (mean joint-1 action -0.93 at gap 0.08 vs -0.83 at 0.046). The finger closing velocity strongly suppresses the lift: at gap 0.06, qvel 0 gives a1 -0.88 / z-proxy +3.4 mm/step, while qvel -0.06 gives a1 -0.43 / +0.8 mm/step. In training the lift onset coincides with grasp onset (median offset 0 steps, gap 0.0495), i.e. when the fingers stop on the carton. To confirm that slow-but-still-closing fingers are what fools the policy, I need typical finger velocities while closing unobstructed in each environment. I'll check whether the target values (~-0.024) fall in the range where the network already permits lifting. I'll also look at the normalisation constants and first-layer weight norms for the gripper qpos/qvel inputs. If target closing velocity is ~2.5x lower than training and sits where the lift is permitted, rescaling the qvel input by the speed ratio is a physically justified first candidate.

```python
for nm,(o,a) in {'train':(tr['obs'],tr['actions']), 'target':(obs_t,act_t)}.items():
    gap=o[:,:,60]-o[:,:,61]; v=o[:,:,62]-o[:,:,63]  # gap velocity (negative = closing)
    m = (gap>0.055)&(gap<0.075)&(np.concatenate([np.zeros((a.shape[0],2),bool), (a[:,:-2,7]>0.5)&(a[:,1:-1,7]>0.5)],1))
    print(nm, 'gap vel while closing unobstructed (2 close cmds before): n', m.sum(), 'median', np.median(v[m]).round(4), 'p10', np.percentile(v[m],10).round(4), 'p90', np.percentile(v[m],90).round(4))
    mo = (gap>0.03)&(gap<0.07)&(np.concatenate([np.zeros((a.shape[0],2),bool), (a[:,:-2,7]<-0.5)&(a[:,1:-1,7]<-0.5)],1))
    print(nm, 'gap vel while opening: n', mo.sum(), 'median', np.median(v[mo]).round(4), 'p90', np.percentile(v[mo],90).round(4))
print('norm mean/std qpos', NORM['obs_mean'][60:64].round(4), np.sqrt(NORM['obs_var'][60:64]+NORM['epsilon']).round(4)) if 'obs_mean' in NORM else print(NORM.keys())
W0=load_original('W0'); print('W0 col norms 60-63', np.linalg.norm(W0[:,60:64],axis=0).round(2), 'median col norm', np.median(np.linalg.norm(W0,axis=0)).round(2))
# seed 9 target: qvel around lift onset
e=seeds.index(9); print([(t, round(float(obs_t[e,t,62]),4), round(float(act_t[e,t,1]),2)) for t in range(62,80,2)])
```