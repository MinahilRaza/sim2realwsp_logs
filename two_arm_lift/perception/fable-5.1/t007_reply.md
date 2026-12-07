HYPOTHESIS: the target environment adds a constant +1 cm world-x bias and ~3 mm white noise to the observed pot position (and the derived handle and gripper-to-handle fields); the policy's robot0 arm is steered off the handle (e.g. in seed 7 it stops 1.5–2 cm too high and closes on nothing) and the noise jitters the gripper command, so grasp0 fails.

In seed 7 the training robot0 descends to the handle (true gripper-to-handle z ≈ +0.005) and closes at step 28–32, while in the target it stalls ~1.5–2 cm above the handle, closes on air (fingers fully shut at step 52), then opens and moves away; in seed 5 the gripper command flickers (+0.72 → −0.28 → +0.97) around the handle. Next I will separate the bias effect from the noise effect with counterfactual forward passes: for target steps before any contact, the true pot pose equals the matched training episode's initial pose, so I can build the clean observation (true pot/handle fields and true gripper-to-handle vectors) and compare the policy's actions on (a) the clean observation, (b) clean + 1 cm x bias, (c) the recorded noisy observation. Large differences between (a) and (b) in robot0's joint actions mean the bias matters; large (b)-to-(c) scatter means the noise matters; which action dimensions change tells me where in the network to look.

```python
W = current_weights()
def clean_obs_target(k, s, t):
    o = tg['obs'][k][t].copy()
    o0 = tr['obs'][s][0]
    o[0:3] = o0[0:3]; o[7:10] = o0[7:10]; o[10:13] = o0[10:13]
    o[13:16] = o[7:10] - o[54:57]; o[16:19] = o[10:13] - o[104:107]
    return o
def add_bias(o, bx=0.01):
    o = o.copy()
    for sl in [slice(0,3), slice(7,10), slice(10,13), slice(13,16), slice(16,19)]:
        o[sl][0] += bx
    return o
# pre-contact steps: use first contact = min of reach step? use t < min(first reach0, reach1, 20)
recs=[]
for k,s in enumerate(seeds):
    tcut = 18
    for t in range(0, tcut):
        oc = clean_obs_target(k,s,t); ob = add_bias(oc); orec = tg['obs'][k][t]
        ac = policy_act(W, oc[None])[0]; ab = policy_act(W, ob[None])[0]; ar = policy_act(W, orec[None])[0]
        recs.append((k,t,ac,ab,ar, tg['actions'][k][t]))
ac = np.array([r[2] for r in recs]); ab=np.array([r[3] for r in recs]); ar=np.array([r[4] for r in recs]); arec=np.array([r[5] for r in recs])
print('check policy_act reproduces recorded target actions: max abs err', np.abs(ar-arec).max())
print('bias effect  mean(ab-ac) per action dim:', (ab-ac).mean(0).round(3))
print('bias effect  rms (ab-ac):', np.sqrt(((ab-ac)**2).mean(0)).round(3))
print('noise effect rms (ar-ab):', np.sqrt(((ar-ab)**2).mean(0)).round(3))
print('noise effect mean (ar-ab):', (ar-ab).mean(0).round(3))
print('action magnitude rms clean:', np.sqrt((ac**2).mean(0)).round(3))
```