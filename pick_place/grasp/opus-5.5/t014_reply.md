HYPOTHESIS: The target gripper's command ramp is ~3x slower. The policy's lift/carry timing is mostly internal (driven by arm/carton state), so in the target it lifts before the fingers have closed, and its a7 dithering, harmless with a fast ramp, stalls the slow ramp.

The onset statistics are noisy because the policy flicks a7 positive during approach. Still, lift-intent onset follows close onset by a similar lag in both environments (median ~20 steps in training, 11-34 in target), so the lift does not wait for the slower fingers. Before deciding where to intervene, I'll look at how the network reads the gripper: the normalisation stats of gripper_qpos and qvel, W0 column norms per input group, and the hidden units most driven by gripper inputs. If qvel has a tiny training variance, the target's sustained -0.02 m/s will appear as a large normalised value, a direct "perception" mismatch.

```python
print({k: getattr(NORM[k],'shape',NORM[k]) for k in NORM})
mean=NORM['obs_mean']; var=NORM['obs_var']; epsn=NORM['epsilon']; clipo=NORM['clip_obs']
sd=np.sqrt(var+epsn)
print('clip',clipo,'eps',epsn)
print('grip qpos mean',mean[60:62],'sd',sd[60:62]); print('grip qvel mean',mean[62:64],'sd',sd[62:64])
W0=load('W0'); b0=load('b0'); W1=load('W1'); b1=load('b1'); W2=load('W2'); b2=load('b2')
for k,v in F.items():
    print(k, 'W0 col norm', np.linalg.norm(W0[:,v],axis=0).round(2))
# normalized values typical
xtr=normalize(O_tr.reshape(-1,64)); xtg=normalize(O_tg.reshape(-1,64))
print('normalized qvel range train p1,p99', np.percentile(xtr[:,62],[1,99]).round(2), 'target', np.percentile(xtg[:,62],[1,99]).round(2))
print('normalized qpos range train', np.percentile(xtr[:,60],[1,99]).round(2), 'target', np.percentile(xtg[:,60],[1,99]).round(2))
```