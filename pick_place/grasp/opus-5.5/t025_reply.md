HYPOTHESIS: The target gripper's command ramp is ~3.05x slower, and the policy uses finger velocity as its contact sensor (descend while closing, lift when stopped), so it lifts before contact. A velocity recalibration corrects the grasp, but the plain column rescaling also changes behaviour wherever the fingers move (release, hover dithering) in both environments.

Fix A changes the arm action mostly where fingers are moving, as expected (target pre-grasp mean |Δa| 0.25, training 0.29). It also changes the placed/hover phase: training keeps a ±0.0095 m/s finger-velocity dither there that becomes ±0.029 after scaling (mean |Δa| 0.13 over 31k states), and target release states change by 0.45. That's broader than the mechanism I want to fix. A more targeted version would act only on the hidden units that carry the "fingers closing → keep descending" signal. If those units are near saturation for training closing speeds, making them more sensitive affects the slow target closing much more than training. To find them, I'll take training states just after contact, inject a closing finger velocity, measure each first-layer unit's change, and patch units one at a time to see which reproduce the descend effect on dz.

```python
def fwd(Wt, obs): return policy_forward(Wt, obs)
# states: training grasp onset+1
S=[]; Sc=[]
for e in range(100):
    g=tr['phase_first_step'][e,1]
    if g<5: continue
    o=O_tr[e,g+1].copy()
    if abs(o[62])>0.005: continue
    oc=o.copy(); oc[62]=-0.04; oc[63]=0.04
    S.append(o); Sc.append(oc)
S=np.array(S); Sc=np.array(Sc); print('n states',len(S))
x,p0,h0,p1,h1,out = fwd(W_orig,S); xc,p0c,h0c,p1c,h1c,outc = fwd(W_orig,Sc)
J=jac_batch(S[:,14:21])
def dz_from_out(o): return np.einsum('nij,nj->ni',J,0.05*np.clip(o[:,:7],-1,1))[:,2]*1000
dz0=dz_from_out(out); dzc=dz_from_out(outc)
print('dz base %.1f  closing %.1f'%(dz0.mean(),dzc.mean()))
dh0=h0c-h0
# patch each h0 unit individually
W1_,b1_,W2_,b2_=W_orig['W1'],W_orig['b1'],W_orig['W2'],W_orig['b2']
def from_h0(h0m):
    h1m=np.tanh(h0m@W1_.T+b1_); return h1m@W2_.T+b2_
eff=[]
for i in range(256):
    if np.abs(dh0[:,i]).mean()<0.02: eff.append(0);continue
    hm=h0.copy(); hm[:,i]=h0c[:,i]; eff.append((dz_from_out(from_h0(hm))-dz0).mean())
eff=np.array(eff); order=np.argsort(eff)
print('top units by dz effect when patched to closing value:')
for i in order[:12]:
    print(i, 'dz eff %.2f'%eff[i], 'mean|dh0| %.2f'%np.abs(dh0[:,i]).mean(), 'W0 qvel cols', W0[i,62:64].round(2), 'pre0 base mean %.2f closing %.2f'%(p0[:,i].mean(), p0c[:,i].mean()))
print('sum of individual effects', eff.sum().round(1), ' n units with |dh0|>0.02:', (np.abs(dh0).mean(0)>0.02).sum())
```