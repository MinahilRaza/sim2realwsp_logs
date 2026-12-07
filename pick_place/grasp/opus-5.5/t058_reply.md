HYPOTHESIS: The target gripper's ramp is about 3x slower. The policy ends its grasp dip on a mostly fixed timer and arm-state schedule (lift starts about 4-8 steps after close onset, whatever the finger progress). That timing matches finger contact in training but comes about 8 steps too early in the target. Fix A (finger-velocity recalibration) restores only part of the finger feedback that could delay it.

Run 56 confirms the fixed timer. In training the lift delay does not grow with longer closings (correlation -0.27). It is about 4-8 steps even for 11-15-step closings, which are mostly missed grasps. In the target, 51% of attempts lift before the fingers stop, against 11% in training, and the grasp rate per attempt is 0.21 against 0.64. Many target "attempts" are also a7 dithering, where the slow ramp barely moves the fingers.

So the remaining question is whether a specific hidden-unit population mediates the switch from dip to lift and can be made to read finger motion more strongly. I will decompose the predicted dz at the target lift-initiation steps (under Fix A) into contributions from individual h1 units through W2 and the Jacobian. I will compare each step with the previous, still-descending step, and repeat at training lift onsets. A small, consistent set of switch units across episodes would give a targeted pathway to edit. If the switch is spread over many units, a unit-level edit is not justified, and I should stay with input-level recalibration.

```python
def unit_dz_contrib(W, obs):
    x,p0,h0_,p1,h1_,out_ = policy_forward(W, obs)
    Jb=jac_batch(obs[:,14:21].astype(np.float64))
    # dz per unit of output (pre-clip, linearised; ignore clip)
    gz = Jb[:,2,:]*0.05*1000            # (n,7)
    c = np.einsum('nk,kj,nj->nj', gz, W['W2'][:7], h1_)   # (n,256) contribution of each h1 unit
    return c, h1_
Wd = Wc
pairs=[(3,148),(7,76),(8,60),(9,70),(22,80),(0,78),(18,83),(21,60),(10,62),(14,89),(1,106),(5,91),(11,98),(12,67)]
D=[]
for s,t in pairs:
    e=int(np.where(seeds_tg==s)[0][0]); o=tg['obs'][e]
    c,_=unit_dz_contrib(Wd,o[t-1:t+1]); D.append(c[1]-c[0])
D=np.array(D)
mD=D.mean(0); order=np.argsort(-mD)
print('top units increasing dz at target initiation (mean delta, frac of eps positive):')
print([(int(j),round(float(mD[j]),1),round(float(np.mean(D[:,j]>0)),2)) for j in order[:12]])
tot=D.sum(1); print('total delta per ep',np.round(tot,1))
print('share of total explained by top 5 / top 10 / top 20:', [round(float(np.sum(mD[order[:n]])/np.sum(mD)),2) for n in (5,10,20)])
# training lift onsets
T=[]
for s in range(100):
    o=tr['obs'][s]; g=tr['phase_first_step'][s][1]
    if g<3: continue
    vz=vz_tr[s]
    tl=None
    for u in range(g-6,g+6):
        if (vz[u+1:u+4]>0.5).all(): tl=u;break
    if tl is None: continue
    c,_=unit_dz_contrib(Wo,o[tl-1:tl+1]); T.append(c[1]-c[0])
T=np.array(T); mT=T.mean(0); oT=np.argsort(-mT)
print('train n',len(T),'top units:',[(int(j),round(float(mT[j]),1),round(float(np.mean(T[:,j]>0)),2)) for j in oT[:12]])
print('overlap of top-10 sets', set(order[:10]).intersection(set(oT[:10])))
```