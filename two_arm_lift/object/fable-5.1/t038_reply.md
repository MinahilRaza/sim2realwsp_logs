HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing (pre-clip ≈+3) that leaves the speed-limited lateral servo only ~12 steps before the fingertips reach rim level in the target (vs ~22 in training), so the gripper lands on the loop/rim 4-8 cm inside the bar and wedges.

The shoulder's "down" command is a sum of many small contributions from h1 units that are saturated with one sign during the approach and the opposite sign during lift/hold — the network carries a distributed task-phase representation, with no single swing unit to edit. I will use that representation directly: select the h1 units that flip reliably between approach (t<25, fingers open, pot on table) and hold (t>100 in successful training episodes) and form the phase signal g(h1) = normalised sum of their signed activations (≈1 in approach, ≈0 in hold). Adding −α·g to the two shoulder outputs then reduces the down-swing only while the policy itself is in the approach phase, leaving the lift/hold servo (which carries the pot load) untouched. First I will check that g is a clean phase indicator in both environments (training and target rollouts, including the target's prolonged stalled approaches and its successful lifts); then I will scale α with the surrogate.

```python
# phase statistics of h1 in training
H_app=[]; H_hold=[]
for e in succ_eps:
    x,pre0,h0,pre1,h1,out = policy_forward(Wd, O_tr[e]); H_app.append(h1[:25]); H_hold.append(h1[120:500])
H_app=np.concatenate(H_app); H_hold=np.concatenate(H_hold)
m_app=H_app.mean(0); m_hold=H_hold.mean(0); s_app=H_app.std(0); s_hold=H_hold.std(0)
sep = (m_app-m_hold)/np.sqrt(s_app**2+s_hold**2+1e-6)
print('number of units with |sep|>2:', (np.abs(sep)>2).sum(), ' >3:', (np.abs(sep)>3).sum(), ' >4:', (np.abs(sep)>4).sum())
U = np.where(np.abs(sep)>3)[0]; sgn=np.sign(m_app-m_hold)[U]
Z = (sgn*(m_app[U]-m_hold[U])).sum()
def gate(h1): return ((h1[...,U]*sgn).sum(-1) - (sgn*m_hold[U]).sum())/Z
print('units used', len(U), 'Z', round(Z,2))
# evaluate g over time in train (succ and fail) and target
def g_traj(O,e):
    x,pre0,h0,pre1,h1,out = policy_forward(Wd, O[e]); return gate(h1)
ts=[0,10,20,30,40,50,60,80,100,150,200,300,400,499]
print('t:', ts)
for e in [0,3,9,12,11,14,33]:
    g=g_traj(O_tr,e); print(f'train ep {e:2d} succ {int(tr["success"][e])} grasp0 {tr["phase_first_step"][e,2]:3d} lift {tr["phase_first_step"][e,4]:3d}: g =', np.round(g[ts],2))
for k in [0,9,5,6,13,19,22,30]:
    g=g_traj(O_tg,k); print(f'target seed {seeds_tg[k]:2d} succ {int(tg["success"][k])} grasp0 {tg["phase_first_step"][k,2]:3d} lift {tg["phase_first_step"][k,4]:3d}: g =', np.round(g[ts],2))
```