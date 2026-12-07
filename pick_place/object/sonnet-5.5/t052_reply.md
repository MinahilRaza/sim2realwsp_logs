HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone (within about 2 cm of the top). A carton-top-referenced gate on the gripper addresses the cause directly.

The comparison raised three points.
1. The single-condition gate G1 flips the gripper on about 48% of steps after placement. With the carton released in the target bin, the hand is above its top, so G1 forces the fingers open where the policy itself was closing. That changes the gripper inputs the arm sees after placement, which is an avoidable risk. This is why the carton-y condition (unit 222) is worth its cost: WA2b has 0% post-place flips.
2. The contact latch WB still lets many closes through in the gable zone (466 target pre-grasp close commands with s > −1.5 cm, against 774 originally). It is clearly weaker at addressing the cause.
3. A stronger push (K = 8) with s0 = −2 cm removes every pre-grasp close above −1.5 cm in both environments.

I will now build a two-condition gate (height AND carton-in-start-bin) with s0 = −0.02 and K = 8, using means folded over all recorded data. I will run the same evaluation on it. I will also check two things. First, whether the folded units bias the hand's intended motion: signed mean intended hand displacement per phase, in mm per step. Second, whether the policy keeps descending when the fingers are held open: intended dz with the gripper inputs set to fully open, in the states where the gate overrides a close. If the arm keeps descending (dz < 0) in those states, the gate should lead to a lower, body-level clamp.

```python
def build_gate2b(Wbase, s0=-0.02, K=8.0, u1=88, u2=222, v=82, A=3.0, beta=400.0, beta_y=50.0, y0=0.0):
    Wn = {k: np.array(val, dtype=np.float64).copy() for k,val in Wbase.items()}
    imy = O['milk_pos'].start+1
    for u in (u1,u2): Wn['b1'] = Wn['b1'] + Wn['W1'][:,u]*m0_all[u]
    Wn['b2'] = Wn['b2'] + Wn['W2'][:,v]*m1_all[v]
    Wn['W0'][u1,:] = 0.0; Wn['W0'][u1,iez] = beta*sdv_[iez]; Wn['W0'][u1,imz] = -2*beta*sdv_[imz]
    Wn['b0'][u1] = beta*(mean_[iez] - 2*mean_[imz] + 0.80 - s0)          # +1 when hand above carton top + s0
    Wn['W0'][u2,:] = 0.0; Wn['W0'][u2,imy] = beta_y*sdv_[imy]; Wn['b0'][u2] = beta_y*(mean_[imy]-y0)  # +1 when carton out of start bin
    Wn['W1'][:,u1] = 0.0; Wn['W1'][:,u2] = 0.0
    Wn['W1'][v,:] = 0.0; Wn['W1'][v,u1] = A; Wn['W1'][v,u2] = -A; Wn['b1'][v] = -A   # AND: on only if u1=+1 and u2=-1
    Wn['W2'][:,v] = 0.0; Wn['W2'][7,v] = -K/2; Wn['b2'][7] += -K/2                  # push gripper open by K when on
    return Wn
WG = build_gate2b(Worig, -0.02, 8.0)
evaluate(WG, 'G2 s0=-.02 K8')
# signed hand-drift from collateral (intended dp new - orig), mm/step, by phase
q_ = allX[:,O['joint_pos']]
def dp_of(a_): return fk_pos(q_+0.05*a_[:,:7]) - fk_pos(q_)
aG = np.clip(policy_forward(WG, allX)[-1],-1,1); ddp = (dp_of(aG)-dp_of(base_a))*1e3
for nm,sl_,M in [('tr',slice(0,ntr_),Mtr),('tg',slice(ntr_,None),Mtg)]:
    for mn,m in zip(['pre','held','post'],M):
        x__=ddp[sl_][m]; print(nm,mn,'signed mean dp diff (mm)',x__.mean(0).round(3),' rms',np.sqrt((x__**2).sum(1).mean()).round(3))
# arm keeps descending when fingers held open? states where gate overrides a close
over = (base_a[:,7]>0)&(aG[:,7]<=0)&np.concatenate(Mtr[:1]+Mtg[:1])
Xo = allX[over].copy(); Xo[:,O['gripper_qpos']] = np.array([0.04,-0.04]); Xo[:,O['gripper_qvel']] = 0.0
dz_rec = dp_of(base_a[over])[:,2]*1e3
aO2 = np.clip(policy_forward(WG, Xo)[-1],-1,1); dz_open = (fk_pos(Xo[:,O['joint_pos']]+0.05*aO2[:,:7])-fk_pos(Xo[:,O['joint_pos']]))[:,2]*1e3
print('overridden states', over.sum(), 'intended dz mm: recorded-grip', np.percentile(dz_rec,[10,50,90]).round(1), ' fingers-open', np.percentile(dz_open,[10,50,90]).round(1), ' frac descending', (dz_open<0).mean().round(3))
```