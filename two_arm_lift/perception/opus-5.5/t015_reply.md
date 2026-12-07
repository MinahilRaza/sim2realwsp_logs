HYPOTHESIS: The constant +1 cm x bias on the pot-position inputs is the main cause. The grasp contacts land physically in the right place, but once grasped the policy sees its handle 0.8 cm off its usual relative position and keeps commanding systematic corrective joint motions against a rigid grasp. That loads the grip laterally and causes slip-outs and drops (seeds 12, 7), and in the approach it causes missed closures (5, 37, 43). The 2.9 mm noise is a minor, zero-mean perturbation.

The grasp-geometry check contradicts my previous guess. When contact is achieved, the true gripper-handle vector in the target matches training to within 0.2 cm (sd 0.3-0.5 cm), while the observed one is +0.8 cm in x for both robots. So the policy holds the handle where it learned to but believes it is 1 cm off. Pot yaw does not separate successes from failures. Next I will test whether this misperception drives systematically different commands during holding. I will compare mean arm actions over the held phase (both grasps, lifted) between training and target, and between raw and bias-removed target observations. If the target's raw held-phase actions deviate from training by about the bias-induced shift and the debiased ones match training, that confirms the mechanism and shows that subtracting the bias at the input restores the trained hold behaviour.

```python
def held_mask(D,e):
    ph=D['phases'][e]; return np.r_[False,(ph[:,2]&ph[:,3]&ph[:,4])[:-1]]
Atr=[];Atg=[];Atg_db=[]
for e in range(100):
    m=held_mask(tr,e); 
    if m.sum(): Atr.append(tr['actions'][e][m])
for i in range(20):
    m=held_mask(tg,i)
    if m.sum():
        Atg.append(tg['actions'][i][m]); Atg_db.append(act(clean_obs(tg['obs'][i],smooth=False))[m])
Atr=np.concatenate(Atr); Atg=np.concatenate(Atg); Atg_db=np.concatenate(Atg_db)
print('n held steps train',len(Atr),'target',len(Atg))
print('train  mean a (held)', Atr.mean(0).round(3))
print('target mean a raw   ', Atg.mean(0).round(3))
print('target mean a debias', Atg_db.mean(0).round(3))
print('raw-debias (bias effect)', (Atg-Atg_db).mean(0).round(3))
# bias effect on train held states
Otr_h = np.concatenate([tr['obs'][e][held_mask(tr,e)] for e in range(100)])
dAh = act(perturb(Otr_h, np.array([0.0098,0,0]))) - act(Otr_h)
print('bias effect on TRAIN held states mean', dAh.mean(0).round(3))
print('                               rms ', np.sqrt((dAh**2).mean(0)).round(3))
dAn = act(perturb(Otr_h, np.zeros(3), 0.0029, np.random.default_rng(1))) - act(Otr_h)
print('noise effect on TRAIN held states rms', np.sqrt((dAn**2).mean(0)).round(3))
```