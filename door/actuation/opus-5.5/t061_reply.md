HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50, critically damped) plus about 2 steps of action latency. The arm sweeps its learned turning path at about 0.75 times training speed but presses on the lever with only about half the force (the main pushing joint, j1, is saturated), so the posture runs ahead of the handle. The policy, which judges turning progress partly from posture, starts its pull phase (a1 down) at handle 1.0–1.1, before the latch releases at 1.13.

The push calculation shows that output gain cannot fix this.

- **Push along the lever.** It is 0.82 in training and 0.49 in target. All gain candidates raise it only to 0.52, because j1, which supplies about two thirds of the push, is already saturated.
- **Sliding motion grows.** Gains increase the perpendicular, sliding component (0.91 to 1.13), and joint 5 pushes slightly against the lever.
- **Gain may hurt.** Gain on joints 0 and 5 likely increases the posture lead.

So the force deficit is a hard limit of the target environment, and the actionable failure is the early phase switch. Next I locate where in the network the switch happens. At the onset states of the 8 failing episodes, I compare second-layer activations with those in the posture-restored copies, where joint positions and orientation come from the matched training state.

For each second-layer unit I compute its contribution to the change in a1 (W2[1,i]·Δh1_i). I then check whether the top units ramp with progress through turn and pull in training, i.e. are "phase" units, and whether in the first layer they read posture or the handle angle. If a few units carry most of the a1 change and track progress in training, they are the target for a "what it reads" edit that bases the phase on the measured handle angle.

```python
def fwd(Wd, obs):
    x = normalize(obs); p0 = x@Wd['W0'].T + Wd['b0']; h0 = np.tanh(p0); p1 = h0@Wd['W1'].T + Wd['b1']; h1 = np.tanh(p1)
    return x, h0, h1, h1@Wd['W2'].T + Wd['b2']
OnS=[]; OnR=[]
for e in fails:
    t_on = ons[e]; o = O_tg[e, t_on-4:t_on+5]
    tref = int(np.argmin(np.abs(O_tr[e,:200,13]-o[:,13].mean()))); ref = O_tr[e, tref]
    r = o.copy(); r[:,14:35] = ref[14:35]; r[:,52:60] = ref[52:60]
    OnS.append(o); OnR.append(r)
OnS=np.concatenate(OnS); OnR=np.concatenate(OnR)
_,h0s,h1s,outs = fwd(Wo, OnS); _,h0r,h1r,outr = fwd(Wo, OnR)
print('raw a1 onset', outs[:,1].mean().round(2), ' restored', outr[:,1].mean().round(2))
c1 = (Wo['W2'][1][None]*(h1r-h1s)).mean(0)
top = np.argsort(-np.abs(c1))[:12]
print('total contrib', c1.sum().round(3), ' top12 sum', c1[top].sum().round(3))
print('top h1 units', top); print('contrib     ', np.round(c1[top],3))
# phase profile of these units in train: mean activation binned by hq (turn) and hinge (pull)
trS = [e for e in range(100) if S_tr[e]]
bins = [(0.0,0.02,'reach'),(0.3,0.6,'hq.3-.6'),(0.6,0.9,'hq.6-.9'),(0.9,1.13,'hq.9-1.13'),(1.13,1.4,'hq1.13-1.4'),(1.4,2,'hq>1.4')]
Oall = np.concatenate([O_tr[e] for e in trS]); _,h0a,h1a,_ = fwd(Wo, Oall)
for u in top[:8]:
    prof = [h1a[(Oall[:,13]>=lo)&(Oall[:,13]<hi)&((Oall[:,6]<0.05) if lab!='hq>1.4' else True), u].mean() for lo,hi,lab in bins]
    print(f'h1[{u:3d}] W2a1={Wo["W2"][1,u]:+.2f} onset {h1s[:,u].mean():+.2f} restored {h1r[:,u].mean():+.2f} | train by phase', np.round(prof,2))
```