HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor). The policy's anticipatory close is effectively timed in absolute height for the training carton's top, and the network has no carton-height pathway, so it closes at or above the shorter carton's tapered top and the grasps pinch, miss or slip.

The arm-action residue from repurposing two layer-0 units is small per step compared with the policy's own action jitter (natural step-to-step change of the largest joint action has median 2.0, because actions swing between ±1), and it is smallest in lift, carry and after placement (p99 ≤ 0.11). In approach and grasp it is larger (mean 0.07-0.08, p99 ~0.3). What matters there is not per-step noise but any systematic signed bias: a persistent +0.05 on one joint would integrate into ~0.0025 rad/step of drift over a 60-100 step approach. So I'll measure the mean signed arm-action change per joint in each phase, convert it into a mean intended hand-motion bias (mm/step) with forward kinematics, and compare it with the hand's actual approach motion. If the bias is a small fraction of a millimetre per step, the closed-loop approach (which servoes on the carton) will absorb it; if not, I'll pick different units to repurpose.

```python
q_all = allobs[:,O['joint_pos']]
def hand_dp(a): return fk_pos(q_all+0.05*a[:,:7]) - fk_pos(q_all)
dpO = hand_dp(aO); dpA2 = hand_dp(aA2)
for lb in ['early','approach','grasp','lift','carry']:
    m = labels==lb
    print(f'{lb:9s} signed da per joint', np.round((aA2[m,:7]-aO[m,:7]).mean(0),3), '| hand dp bias mm/step', np.round(1000*(dpA2[m]-dpO[m]).mean(0),2), '| orig hand dp mean mm/step', np.round(1000*dpO[m].mean(0),2))
```