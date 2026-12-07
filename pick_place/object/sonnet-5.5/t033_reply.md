HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor). The policy's anticipatory close is effectively timed in absolute height for the training carton's top, and the network has no carton-height pathway, so it closes at or above the shorter carton's tapered top and the grasps pinch, miss or slip.

Above the gate (s > -0.005), the gripper pre-activation in grasp windows is ≤1.8-2.4 at the 99th percentile and ≤3.7 at most, in both environments. Below the gate it is much higher (median 1.1-1.4, p90 ~4.8), because that is where contact and clamping happen. A penalty of K = 3.5 above the gate therefore suppresses essentially all premature closing, and fades out below the top where the real grasp occurs. Now I'll build Fix A. Layer-0 unit 88 (least harmful to repurpose, its mean contribution folded into b1) computes h = tanh(400·(s + 0.01)) from eef z and carton z. Layer-1 unit 82 (gripper-irrelevant, mean contribution folded into b2) relays it as tanh(0.5·(h + 1)) to the gripper output only, with weight -K/tanh(1). Before saving, the offline checks: arm actions should be unchanged apart from the tiny ablation residue; gripper changes should occur only where s > -0.015; at the fatal target clamp windows (seeds 1, 15, 25, 35, 37) the close should flip to open while the hand is above the top; and at successful clamp states (s ≈ -0.03) the close should be untouched.

```python
def build_gateA(Wbase, u=88, v=82, s0=-0.01, beta=400.0, a_rel=0.5, K=3.5):
    Wn = {k: np.array(val, dtype=np.float64).copy() for k,val in Wbase.items()}
    mean, sdv = NORM['obs_mean'], np.sqrt(NORM['obs_var']+NORM['epsilon'])
    iez = O['eef_pos'].start+2; imz = O['milk_pos'].start+2
    # fold unit u's average outgoing contribution into b1, and unit v's into b2
    Wn['b1'] = Wn['b1'] + Wn['W1'][:,u]*m0[u]
    Wn['b2'] = Wn['b2'] + Wn['W2'][:,v]*m1[v]
    # layer-0 gate unit: pre = beta*(ez - 2 mz + 0.80 - s0)
    Wn['W0'][u,:] = 0.0
    Wn['W0'][u,iez] = beta*sdv[iez]
    Wn['W0'][u,imz] = -2*beta*sdv[imz]
    Wn['b0'][u] = beta*(mean[iez] - 2*mean[imz] + 0.80 - s0)
    # remove u's outgoing weights, wire to v only
    Wn['W1'][:,u] = 0.0
    Wn['W1'][v,:] = 0.0
    Wn['W1'][v,u] = a_rel
    Wn['b1'][v] = a_rel
    Wn['W2'][:,v] = 0.0
    Wn['W2'][7,v] = -K/np.tanh(2*a_rel)
    return Wn
Worig = {k: np.array(load_original(k)) for k in ['W0','b0','W1','b1','W2','b2']}
WA = build_gateA(Worig)
# check gate value
def gate_terms(Wt, X):
    _,_,h0_,_,h1_,o_ = policy_forward(Wt, X); return h0_[:,88], h1_[:,82], o_
for sval in [-0.03,-0.02,-0.015,-0.01,-0.005,0.0,0.02]:
    X = otg[0,60:61].copy(); X[0,O['eef_pos'].start+2] = 2*X[0,O['milk_pos'].start+2]-0.80+sval
    hu,hv,_ = gate_terms(WA,X); print('s=%.3f h_u=%.3f h_v=%.3f penalty=%.2f'%(sval,hu[0],hv[0], hv[0]*WA['W2'][7,82]))
# arm action differences on all data
aO = np.clip(policy_forward(Worig, allobs)[5],-1,1); oA = policy_forward(WA, allobs)[5]; aA = np.clip(oA,-1,1)
dar = np.abs(aA[:,:7]-aO[:,:7])
print('arm |da| mean %.4f p99 %.4f max %.3f'%(dar.mean(), np.percentile(dar,99), dar.max()))
```