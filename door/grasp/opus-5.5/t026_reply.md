HYPOTHESIS: The target gripper's fingers are weak (force-limited, about 0.05 m/s). The policy's "advance into the grasp" push is an almost linear function of finger 2's position reading alone. Finger 1, the door-side finger that hits the lever, is essentially ignored. When the weak finger 1 is blocked and finger 2 opens freely, the policy reads "open", pushes about 37–40 mm toward the handle and pins finger 1, so the grasp jams.

The sweep is very clear. On the jam states, varying finger 2's reading from closed to open moves the commanded local-y push from -28 mm (retreat) to +38 mm (advance). Varying finger 1's reading changes it only from +36 to +39 mm. Training opening states show the same aperture-to-push mapping (-18 → +30 mm). So the learned rule is "advance as far as the gripper is open", but it reads only finger 2, which works only because training fingers move symmetrically. If the policy read the door-side finger, it would back off in a jam (w = 0 gives -31 mm), letting the weak finger open, and then advance: the same self-regulating loop it uses in training. The input-level fix is to replace the finger-2 reading with q2' = (1-α)·q2 - α·q1. This leaves every symmetric state exactly unchanged, but it alters holding and pulling, where the fingers are asymmetric. I'll check what changes for α = 0.5 and α = 1 by phase on all recorded states. I'll use the obs-level counterfactual, which is equivalent to the column/bias edit unless clipping is involved, so I'll check clip_obs first. I'll report the change in the push and the agreement of sign(a7).

```python
print('clip_obs', NORM['clip_obs'], 'eps', NORM['epsilon'])
def phase_labels(Ob):
    E,T,_=Ob.shape; ph=np.zeros((E,T),int)
    hq=Ob[:,:,13]; hg=Ob[:,:,6]
    for e in range(E):
        tturn = np.argmax(hq[e]>0.2) if (hq[e]>0.2).any() else T
        for t in range(T):
            if t<tturn: ph[e,t]=0            # approach/grasp
            elif hg[e,t]<0.05: ph[e,t]=1     # turning
            elif hg[e,t]<0.3: ph[e,t]=2      # pulling
            else: ph[e,t]=3                  # open/hold
    return ph
ph_tr=phase_labels(O); ph_tg=phase_labels(Ot)
def obs_alpha(Ob, alpha):
    s=Ob.copy(); s[...,61] = (1-alpha)*Ob[...,61] - alpha*Ob[...,60]; return s
def compare(alpha):
    for nm,Ob,ph in [('train',O,ph_tr),('target',Ot,ph_tg)]:
        X=Ob.reshape(-1,64); a0=act(X); a1=act(obs_alpha(X,alpha)); p=ph.reshape(-1)
        c0=cmd_local_batch(X,a0)[:,1]; c1=cmd_local_batch(obs_alpha(X,alpha),a1)[:,1]
        rows=[]
        for k,n in enumerate(['approach','turn','pull','hold']):
            m=p==k
            rows.append(f'{n}: |da_arm| {np.abs(a1[m,:7]-a0[m,:7]).mean():.3f} sign7 agree {(np.sign(a1[m,7])==np.sign(a0[m,7])).mean():.2f} dpush_y {(c1[m]-c0[m]).mean():+.1f}mm (n={m.sum()})')
        print(f' alpha {alpha} {nm}: '+' | '.join(rows))
for al in [0.5,1.0]: compare(al)
```