HYPOTHESIS: the target environment delays every command by 2 control steps and makes the arm track softly (about half stiffness). The grasp then happens at a larger gripper-to-cube distance, with the arm slower and the finger closing on its own clock, so the policy switches to "lift" early and grips the cube too high, or misses it.

In failed target episodes the gripper closes at 3 cm from the cube centre instead of about 1.1–1.7 cm, and then holds the cube lower (z 0.835–0.839, just under the 0.84 threshold), or the finger closes fully on nothing. To decide where to edit, I first need to know what the network reads: group ablation (setting a group of normalised inputs to 0) on both train and target observations shows which input groups drive which outputs.

```python
W0,b0,W1,b1,W2,b2=[load(n) for n in NAMES]
Wd={n:load(n) for n in NAMES}
sub=np.arange(0,500,5)
Otr_s=O_tr[:, sub].reshape(-1,60); Otg_s=O_tg[:, sub].reshape(-1,60)
def act(W,obs): return policy_forward(W,obs)[-1]
base_tr=act(Wd,Otr_s); base_tg=act(Wd,Otg_s)
print("mean obs_std for groups (normalisation scale):")
sd=np.sqrt(NORM['obs_var']+NORM['epsilon']); mu=NORM['obs_mean']
for k,s in OBS_FIELDS.items(): print(f"{k:22s} std {sd[s].mean():9.4f}")
rows=[]
for k,s in OBS_FIELDS.items():
    r=[]
    for obs,base in ((Otr_s,base_tr),(Otg_s,base_tg)):
        o2=obs.copy(); o2[:,s]=mu[s]     # group set to mean
        r.append(np.abs(act(Wd,o2)-base).mean(0))
    rows.append((k,r[0],r[1]))
print("\nmean |delta action| when group set to its mean (train obs | target obs); cols = 7 joints + gripper")
for k,a,b in rows: print(f"{k:20s} tr",a.round(2),"\n"+" "*20+" tg",b.round(2))
```