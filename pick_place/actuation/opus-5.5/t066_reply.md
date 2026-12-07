HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step (steady-state speed ~0.72×). This miscalibrates the policy's joint_vel cues (keep the gripper open while travelling, arm damping), and with the delay the finger-feedback brake reacts too late, so tentative closing pulses become near-full closes that push or topple the carton.

The varied-plant probe favours vel ×1.4 + finger-position predictor (τ = 0.1 s). On target stiffness it cuts narrow arrivals 57 → 24 (delay 2), 44 → 6 (delay 1) and 64 → 27 (delay 3), and halves late-lateral arrivals (55 → 27). Higher vel scales trade the gripper gain for worse lateral alignment (×1.9: 69 with lateral >3 cm) and break stiffer plants (57/100 arrive on the train plant). On the train plant, ×1.4 also costs some arrivals (99 → 89–90) and lateral alignment (30 → 55), which is acceptable since the train score is only reported. Two further physically motivated options need numbers. The first is a joint-position predictor (q + 0.1 s·q̇), the arm counterpart of the finger predictor for the 2-step delay. The second is the output-side family (joint action rows ×1.4, the steady-state gain ratio) as a fundamentally different alternative, alone and combined. A joint-position predictor that improves lateral alignment on delayed plants without hurting narrowing would be worth adding. If it does nothing or harm, the vel ×1.4 + finger-predictor edit stands.

```python
def add_jointpos_predictor(Wd, tau):
    W_ = {k: v.copy() for k, v in Wd.items()}
    for j in range(7):
        pj, vj = 14 + j, 35 + j
        col = W_['W0'][:, pj].copy()
        W_['W0'][:, vj] += col * tau * sdv[vj] / sdv[pj]
        W_['b0'] += col * tau * mu[vj] / sdv[pj]
    return W_
B14 = make_edit(scale_out={slice(0, 7): 1.4})
C5 = OrderedDict([('vel1.4+QP', QP), ('vel1.4+QP+JP0.1', add_jointpos_predictor(QP, 0.1)), ('vel1.4+QP+JP0.05', add_jointpos_predictor(QP, 0.05)),
                  ('B1.4 (out)', B14), ('vel1.4+QP+B1.4', make_edit(scale_out={slice(0, 7): 1.4}, base=QP)), ('b7 -0.3', with_b7(W, -0.3))])
pl_sub = OrderedDict([(k, plants[k]) for k in ['tgK d2 (target)', 'tgK d1', 'tgK d3', 'trK d0 (train)']])
print('cell = arrived, narrow<55, min10<50, lat>3   (of 100 initial states)')
print('%-18s' % '' + ''.join('%-20s' % p for p in pl_sub))
for k, Wd_ in C5.items():
    print('%-18s' % k + ''.join('%-20s' % plant_summary(Wd_, *pl) for pl in pl_sub.values()))
```