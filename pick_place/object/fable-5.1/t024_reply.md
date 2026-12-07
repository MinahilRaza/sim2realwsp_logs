HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy's close is fired by its velocity-state "plunge" trigger with only a weak dependence on the hand's height above the carton (a +10 cm rel-z shift barely halves the close rate and also slows the plunge), so on the shorter carton the fingers close at its top edge; the fix is to make the close conditional on the grip site being within ~4 cm above the carton centre.

The policy's own rel-z pathway is far too weak to be rescaled into a useful rule (it also weakens the descent), so I will implement the height condition as a sharp comparator in one repurposed h0 unit feeding one repurposed h1 unit that vetoes the gripper output while rel z > 0.04 m, and compare it offline against a global grip-bias delay. The veto relies on the plunge continuing a few more steps with the fingers still open; I check that now with synthetic states built from recorded mid-plunge observations (hand lowered 1-3 cm along the plunge direction with FK-consistent joints/eef/rel z, fingers open and static, velocities unchanged): the plunge pattern (j2 +1, j6 −1, j4 ≈ +0.5, commanded dz < 0) should persist. I also check how stable rel z is during recorded holds (slip would re-trigger the veto) and pick the least-used h0/h1 units to repurpose.

```python
# 1) synthetic lower-hand, fingers-open plunge states
Pm = grab(TR, tc_of, 3, 7)
def lower_hand(Oin, d, open_fingers=True):
    Op = Oin.copy()
    for k in range(len(Oin)):
        q = Oin[k,14:21]; J = jac(q); sc = -d/(J[2] @ plunge_dq); dq = plunge_dq*sc
        Op[k,14:21] = q+dq; Op[k,21:28] = np.cos(q+dq); Op[k,28:35] = np.sin(q+dq)
        Op[k,49:52] += J @ dq  # eef pos moves consistently
        Op[k,2] -= d
    if open_fingers: Op[:,60] = 0.040; Op[:,61] = -0.040; Op[:,62:64] = 0
    return Op
def summarize(Oin, label):
    _,_,_,_,_,o_ = policy_forward(W, Oin); c = np.clip(o_,-1,1)
    dz = np.array([jac(Oin[k,14:21]) @ (0.0088*c[k,:7]) for k in range(len(Oin))])[:,2]
    print(f'{label:40s} j2 {c[:,1].mean():+.2f} j4 {c[:,3].mean():+.2f} j6 {c[:,5].mean():+.2f} | dz/step mm pct10/50/90 {np.percentile(1000*dz,[10,50,90]).round(1)} frac dz<-2mm {(dz<-0.002).mean():.2f} | grip pre pct10/50 {np.percentile(o_[:,7],[10,50]).round(2)}')
summarize(Pm, 'recorded mid-plunge (fingers closing)')
summarize(lower_hand(Pm, 0.0), 'same, fingers open')
for d in [0.01, 0.02, 0.03]:
    summarize(lower_hand(Pm, d), f'hand {d*100:.0f}cm lower, fingers open')
# 2) rel z stability during holds (slip check)
drift = []
for e in range(100):
    g = TR['phase_first_step'][e][1]
    if g < 0: continue
    idx = np.where(TR['phases'][e][:,1] & ~TR['phases'][e][:,4])[0]; idx = idx[idx > g+8]
    if len(idx): drift.append(TR['obs'][e][idx,2] - TR['obs'][e][g+8,2])
drift = np.concatenate(drift); print('hold rel z drift from grasp+8 (m) pct 5/50/95/99:', np.percentile(drift,[5,50,95,99]).round(4))
# 3) least important units: h0 units by downstream effect, h1 units by output effect, over all recorded obs
Oall = np.concatenate([TR['obs'][::5].reshape(-1,64), TG['obs'].reshape(-1,64)])
x, pre0, h0, pre1, h1, out0 = policy_forward(W, Oall)
h1_eff = (np.abs(W['W2']) * (h1.std(0)+np.abs(h1.mean(0)))[None,:]).max(0)   # worst-case output change if unit zeroed
print('h1 units with smallest max|W2|*(|mean|+std):', np.argsort(h1_eff)[:8], h1_eff[np.argsort(h1_eff)[:8]].round(4))
h0_eff = (np.abs(W['W1']) * (h0.std(0)+np.abs(h0.mean(0)))[None,:]).sum(0)
print('h0 units with smallest sum|W1|*(|mean|+std):', np.argsort(h0_eff)[:8], h0_eff[np.argsort(h0_eff)[:8]].round(3))
```