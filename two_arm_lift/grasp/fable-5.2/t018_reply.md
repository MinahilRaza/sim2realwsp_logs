HYPOTHESIS: The policy uses robot0's finger velocity as its "still closing, do not lift" signal; in the target environment robot0's gripper slews at half rate, so the signal is half as strong, robot0's arm lifts before the fingers have clamped handle0, giving a missed or misplaced grip that later slips.

Per state, reading the target-rate finger velocity ×2 reproduces the training-rate lift command almost exactly (e.g. seed 0: -0.9 trained-rate, +19.2 target-rate unedited, -2.6 target-rate ×2; seed 79: -0.9, +13.5, -2.4), so the rescale restores the gate as trained rather than inventing a new one. A handful of states keep a positive command even at the training rate (seeds 68, 11, 8, 72: +8 to +20), which is the gate's trained imperfection; ×3 would suppress those too but is not the physical factor. Input statistics: finger-velocity std 0.0144 m/s, mean ≈ 0, clip at 10σ, so a ×2 column scale stays within the unclipped range. Now I localize inside the network: which first-layer units carry robot0's finger velocity into the lift command. I will path-patch per hidden unit (double only that unit's finger-velocity input on the synthetic slow-closing states) and rank units by their effect on the lift command, also checking how concentrated the pathway is and whether the same units drive other outputs.

```python
# Build synthetic slow-closing states (mid-closing) from frozen hand-arrived target states
base_states=[]
for e in range(20):
    f0=full0_tg[e]
    lo=max(f0-20,0); tb=lo+int(np.argmin(obs_tg[e,lo:f0+1,56]))
    O,c,p,v = synth_seq(obs_tg[e,tb], 0.1, nsteps=28, c_start=-1.0, p_start=0.039)
    base_states.append(O[6:14])
S=np.concatenate(base_states)   # 160 states, fingers closing at ~34 mm/s
def forward_from_pre0(Wd, pre0):
    h0=np.tanh(pre0); pre1=h0@Wd['W1'].T+Wd['b1']; h1=np.tanh(pre1); out=h1@Wd['W2'].T+Wd['b2']; return out
x,pre0,h0,pre1,h1,out = policy_forward(W,S)
x=np.asarray(x); pre0=np.asarray(pre0)
contrib = x[:,67:69]@W['W0'][:,67:69].T    # (N,256) qvel0 contribution to each unit's preactivation
l_base = lift_from_out(out)[0]
# full doubling
l_full = lift_from_out(forward_from_pre0(W, pre0+contrib))[0]
print('mean lift0 base',l_base.mean().round(2),'all units doubled',l_full.mean().round(2))
eff=np.zeros(256)
for k in range(256):
    p2=pre0.copy(); p2[:,k]+=contrib[:,k]
    eff[k]=(lift_from_out(forward_from_pre0(W,p2))[0]-l_base).mean()
order=np.argsort(eff)
print('sum of single-unit effects',eff.sum().round(2))
print('top units (most negative effect on lift0):')
for k in order[:15]:
    print(k, 'effect',eff[k].round(2),'W0[qvel0]',W['W0'][k,67:69].round(2),'W0[qpos0]',W['W0'][k,65:67].round(2),'mean h0',np.tanh(pre0[:,k]).mean().round(2),'mean contrib',contrib[:,k].mean().round(2))
print('top positive:'); 
for k in order[-5:]: print(k, eff[k].round(2))
cum=np.cumsum(eff[order]); print('cumulative effect of top 5/10/20/50 units:',cum[[4,9,19,49]].round(2),'total',cum[-1].round(2))
```