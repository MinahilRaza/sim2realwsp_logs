HYPOTHESIS: The target cube is larger and much heavier. In carry, the extra payload torque makes the arm sag, and the network's reaction to the larger cube's wider finger reading lowers it further. Weak target episodes end at the 0.84 m threshold; ep2 fails separately from an approach collision.

The phase check confirms E2 changes nothing in approach (p99 ≤ 0.005) and never touches the gripper command. It acts only when the grasp gate is on: about 0.04 mean in carry. But it revealed something I had missed. In target, 18% of lifted states have the grasp-mode unit 125 between 0 and 0.9, versus 0.4% in training. The target also spends about 10× more steps per episode in the gate transition. The feedforward scales with (1+h125)/2, so in those states it is delivered only partially. My equilibrium predictions used only steps with gate > 0.9 and may overstate the rise where it matters. Possibly the weaker gate is itself part of the perception problem: a less confident "holding" state with the wide finger reading. I will locate these states:
1. Per target episode, the fraction of lifted steps with gate < 0.9, and when they occur (lift-off transient vs sustained carry).
2. The gate values in eps 1, 10 and 15.
3. Which inputs keep unit 125's pre-activation low in those states (finger reading vs others), by substituting the training-twin carry values.

If partial gating is sustained in the critical episodes, the delivered feedforward is too small there and the gate itself may need attention.

```python
g_tg = h1tg[:,:,125]; rest_tg = O_tg[:,20:21,2]
lifted_tg = (O_tg[:,:,2] > rest_tg + 0.01); lifted_tg[:, :20] = False
pre1_tg = np.asarray(policy_forward(orig, O_tg.reshape(-1,60))[3]).reshape(20,500,256)[:,:,125]
print('per target ep: lifted steps, frac gate<0.9, mean (1+g)/2 over lifted steps t>=250, min gate t>=250, pre-act median t>=250')
for e in range(20):
    L_ = lifted_tg[e]; Lt = L_.copy(); Lt[:250] = False
    if L_.sum() == 0: print(f'  ep{e:2d} never lifted'); continue
    print(f'  ep{e:2d} lifted {L_.sum():3d} frac<0.9 {np.mean(g_tg[e][L_]<0.9):.2f} | t>=250: mean gate factor {((1+g_tg[e][Lt])/2).mean():.3f} min g {g_tg[e][Lt].min():+.2f} pre-act med {np.median(pre1_tg[e][Lt]):.2f}')
# distribution over time after lift-off of low-gate steps
lo = lifted_tg & (g_tg < 0.9)
t_lo = np.where(lo)[1]
print('low-gate lifted steps by time: pct 10/50/90', np.percentile(t_lo,[10,50,90]))
pre1_tr = np.asarray(policy_forward(orig, O_tr.reshape(-1,60))[3]).reshape(100,500,256)[:,:,125]
rest_tr = O_tr[:,20:21,2]; lifted_tr = (O_tr[:,:,2] > rest_tr + 0.01); lifted_tr[:, :20] = False
print('pre-act of unit 125 in lifted states, pct 5/25/50: train', np.percentile(pre1_tr[lifted_tr],[5,25,50]).round(2), ' target', np.percentile(pre1_tg[lifted_tg],[5,25,50]).round(2))
# which input groups lower the gate in target lifted low-gate states: substitute twin carry means
def pre125(Wd, O2): return np.asarray(policy_forward(Wd, O2)[3])[:,125]
for e in [1,10,15,4]:
    m_ = lo[e]
    if m_.sum() < 5: continue
    Og_ = O_tg[e, m_]; st2 = carry_sel(O_tr, h1tr, e)
    if len(st2) < 20: continue
    tw = O_tr[e, st2].mean(0); base_ = pre125(orig, Og_).mean()
    res__ = {}
    for nm_, sl in [('finger qpos', gp), ('finger qvel', gv), ('g2c', g2c_), ('cube quat', fcq), ('joint vel', fv), ('joint acc', OBS_FIELDS['joint_acc'])]:
        O2 = Og_.copy(); O2[:, sl] = tw[sl]; res__[nm_] = pre125(orig, O2).mean() - base_
    print(f'  ep{e}: n {m_.sum()} pre-act {base_:.2f}; change if train-twin value:', {k_: round(v_,2) for k_, v_ in res__.items()})
```