HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor). The policy's anticipatory close is effectively timed in absolute height for the training carton's top, and the network has no carton-height pathway, so it closes at or above the shorter carton's tapered top and the grasps pinch, miss or slip.

After release, the arm commands do depend on the gripper state. When the fingers are closed (12% of post-release states), forcing them open changes the arm actions by |Δa| ≈ 0.26 (≈10 mm/step of hand motion). The ungated Fix A would keep the fingers open after the carton is placed and could alter how the hand backs away from the carton in the compartment. Early-episode effects are smaller (|Δa| 0.11). So I'll confine the gate to the situation it is meant for, the carton still in the start bin, by adding a second repurposed layer-0 unit reading the carton's y (start bin y ≤ -0.08, compartment y ≥ 0.035, so a boundary at y = 0 is far from both). An AND in the layer-1 unit, tanh(3·(h_s - h_y - 1)), is fully on only when the hand is above the gate height AND the carton is in the start bin. The gripper output gets -K/2·(1 + h_v), and b2 is unchanged in the off state. In parallel I'll build the comparison Fix B, a contact-only gate that is carton-height-agnostic: it penalises closing by K_B = 2.2 while the fingers are open (width > 0.06) and the carton is in the start bin, so only the strong contact/stop reflex (3-5) can close the gripper. Offline checks for both: arm-action residue, flips by phase (none during hold, none after placement), and the fatal-window flips per target seed.

```python
def build_gate2(Wbase, cond, u1=88, u2=222, v=82, K=3.5, A=3.0, beta=400.0, s0=-0.01, beta_y=50.0, y0=0.0, fw0=0.06, beta_f=300.0):
    Wn = {k: np.array(val, dtype=np.float64).copy() for k,val in Wbase.items()}
    mean, sdv = NORM['obs_mean'], np.sqrt(NORM['obs_var']+NORM['epsilon'])
    iez = O['eef_pos'].start+2; imz = O['milk_pos'].start+2; imy = O['milk_pos'].start+1
    ig0 = O['gripper_qpos'].start; ig1 = ig0+1
    for u in (u1,u2):
        Wn['b1'] = Wn['b1'] + Wn['W1'][:,u]*m0[u]
    Wn['b2'] = Wn['b2'] + Wn['W2'][:,v]*m1[v]
    # unit u1: condition 1 (positive = 'gate on')
    Wn['W0'][u1,:] = 0.0
    if cond=='height':   # s - s0 = ez - 2mz + 0.80 - s0
        Wn['W0'][u1,iez] = beta*sdv[iez]; Wn['W0'][u1,imz] = -2*beta*sdv[imz]
        Wn['b0'][u1] = beta*(mean[iez] - 2*mean[imz] + 0.80 - s0)
    elif cond=='open':   # finger width - fw0 = q0 - q1 - fw0
        Wn['W0'][u1,ig0] = beta_f*sdv[ig0]; Wn['W0'][u1,ig1] = -beta_f*sdv[ig1]
        Wn['b0'][u1] = beta_f*(mean[ig0] - mean[ig1] - fw0)
    # unit u2: carton y (positive = carton beyond y0, i.e. not in start bin)
    Wn['W0'][u2,:] = 0.0
    Wn['W0'][u2,imy] = beta_y*sdv[imy]; Wn['b0'][u2] = beta_y*(mean[imy]-y0)
    Wn['W1'][:,u1] = 0.0; Wn['W1'][:,u2] = 0.0
    Wn['W1'][v,:] = 0.0; Wn['W1'][v,u1] = A; Wn['W1'][v,u2] = -A; Wn['b1'][v] = -A
    Wn['W2'][:,v] = 0.0; Wn['W2'][7,v] = -K/2; Wn['b2'][7] += -K/2
    return Wn
WA2 = build_gate2(Worig,'height',K=3.5)
WB  = build_gate2(Worig,'open',K=2.2)
for label,Wt in [('A2',WA2),('B',WB)]:
    o_ = policy_forward(Wt, allobs)[5]; a_ = np.clip(o_,-1,1)
    dar = np.abs(a_[:,:7]-aO[:,:7])
    print(label,'arm |da| mean %.4f p99 %.4f max %.3f'%(dar.mean(), np.percentile(dar,99), dar.max()), '| gate-off grip offset check (train post-place mean dg): %.3f'%(o_[:ntr,7]-gO[:ntr]).reshape(100,500)[:,300:].mean())
    flips_report(o_[:,7], label)
    gnT = o_[ntr:,7].reshape(20,500)
    rows=[]
    for i,s in enumerate(seeds):
        t = int(cltg.loc[i,'tclamp'])
        if t<0: continue
        w = slice(max(t-15,0), t+1)
        rows.append(f'{s}:{(goT[i,w]>0).sum()}->{(gnT[i,w]>0).sum()}')
    print(label,'closing cmds before first clamp (orig->new):',' '.join(rows))
```