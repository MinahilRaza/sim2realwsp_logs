HYPOTHESIS: Gripping within about 2 cm of the carton top lands on the gable and often fails. In the target the carton is about 3.8 cm shorter, but the policy still closes at the training hand height, so most of its clamps fall in that zone.

The training data independently confirms the physical boundary:
- Training clamps at s in (−0.03, −0.025] succeed 98% of the time (40 episodes).
- Clamps at s in (−0.02, −0.01] succeed only about 53% (8/15), which explains 7 of the 14 training failures.
- In the target, every clamp at s ≤ −1.9 cm succeeded, and every first clamp between −1.3 and +0.3 cm failed.
So a carton-top-referenced gate with release near s0 ≈ −2 cm has a physical basis in both environments, and should help a little in training too.

Before tuning s0, I need to check collateral damage. A2b changed arm actions by a 99th-percentile |Δa| of 0.147, which is large for a gripper-only edit. That damage comes from folding the variable parts of units 88, 222 (layer 0) and 82 (layer 1) into biases. For the two gate-only edits I will measure how much arm-action change each repurposed unit causes when replaced by its mean. I will also rank all units by this cost on all recorded observations, to see whether there are quieter units to repurpose.

```python
allX = np.concatenate([otr.reshape(-1,64), otg.reshape(-1,64)])
x_, p0_, h0_, p1_, h1_, out_ = policy_forward(Worig, allX)
base_a = np.clip(out_,-1,1)
# cost of replacing L0 unit j by its mean: arm-action change via full forward
def cost_L0(j):
    h0m = h0_.copy(); h0m[:,j] = h0_[:,j].mean()
    h1m = np.tanh(h0m @ Worig['W1'].T + Worig['b1']); am = np.clip(h1m @ Worig['W2'].T + Worig['b2'],-1,1)
    d = np.abs(am-base_a); return d[:,:7].mean(), np.percentile(d[:,:7].max(1),99), d[:,7].mean()
def cost_L1(j):
    h1m = h1_.copy(); h1m[:,j] = h1_[:,j].mean(); am = np.clip(h1m @ Worig['W2'].T + Worig['b2'],-1,1)
    d = np.abs(am-base_a); return d[:,:7].mean(), np.percentile(d[:,:7].max(1),99), d[:,7].mean()
print('L0 88', np.round(cost_L0(88),4), 'L0 222', np.round(cost_L0(222),4), 'L1 82', np.round(cost_L1(82),4))
# rank L0 units by std*||W1 col||, L1 by std*||W2 col||
s0std = h0_.std(0)*np.linalg.norm(Worig['W1'],axis=0); s1std = h1_.std(0)*np.linalg.norm(Worig['W2'][:7],axis=0)
o0 = np.argsort(s0std)[:8]; o1 = np.argsort(s1std)[:8]
print('quietest L0:', [(int(j), round(float(s0std[j]),4)) for j in o0])
print('quietest L1:', [(int(j), round(float(s1std[j]),4)) for j in o1])
for j in o0[:4]: print('L0',j, np.round(cost_L0(j),4))
for j in o1[:4]: print('L1',j, np.round(cost_L1(j),4))
```