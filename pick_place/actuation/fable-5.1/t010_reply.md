HYPOTHESIS: the target arm has a 2-step dead time and an attenuated/smoothed response to joint commands; the policy's reach therefore progresses much slower and its arm–gripper coordination (closing while still descending, wobbling in xy) breaks, so it pushes the carton over or misses the grasp.

In matched episode 2 the training hand descends 0.0024 m/step and grasps at step 53, while the target hand descends at ~0.001 m/step, closes its fingers while still 7–8 cm above the carton centre (fingers at 0.020–0.025 m, flipping between open/close), nudges the carton (milk–eef x jumps from 0.008 to 0.056 at steps 58–66) and never grasps. I will now (1) simulate the fitted velocity impulse responses to get the position response to a unit action pulse in both environments (is the total displacement smaller in the target, or just delayed?), (2) measure joint oscillation amplitude in both environments, and (3) compute finite-difference input sensitivities of the policy's outputs to see which observation fields drive the joint actions and the gripper command — this tells me where a lead-compensation or gain edit should act.

```python
def pulse_resp(c, g, T=12):
    v=0.0; a=np.zeros(T); a[0]=1; vs=[]; 
    for t in range(T):
        inp = sum(g[k]*a[t-k] for k in range(len(g)) if t-k>=0)
        v = c*v + inp; vs.append(v)
    vs=np.array(vs); return vs, np.cumsum(vs)*0.05
for j in [0,1,3]:
    v1,p1 = pulse_resp(ir_tr[j,0], ir_tr[j,1:]); v2,p2 = pulse_resp(ir_tg[j,0], ir_tg[j,1:])
    print('joint',j,'train pos resp', np.round(p1,4)); print('        target pos resp', np.round(p2,4))
# oscillation: std of (jp - 5-step moving average)
def wobble(jp):
    k=5; ma = np.stack([np.convolve(jp[e,:,j], np.ones(k)/k, mode='same') for e in range(jp.shape[0]) for j in range(7)]).reshape(jp.shape[0],7,-1).transpose(0,2,1)
    return np.std((jp-ma)[:,5:-5],axis=(0,1))
print('wobble train', np.round(wobble(jp_tr[:20]),4)); print('wobble target', np.round(wobble(jp_tg),4))
# eef wobble
def eef_wobble(obs):
    e = obs[:,:,49:52]; k=5
    ma = np.stack([np.convolve(e[i,:,j], np.ones(k)/k, mode='same') for i in range(e.shape[0]) for j in range(3)]).reshape(e.shape[0],3,-1).transpose(0,2,1)
    return np.std((e-ma)[:,5:-5],axis=(0,1))
print('eef wobble train', np.round(eef_wobble(tr['obs'][:20]),4), 'target', np.round(eef_wobble(tg['obs']),4))
# action sign-flip rate per joint
def fliprate(a): s=np.sign(a); return ( (s[:,1:]!=s[:,:-1]).mean((0,1)) )
print('flip rate train', np.round(fliprate(tr['actions'][:20]),3)); print('flip rate target', np.round(fliprate(tg['actions']),3))
```