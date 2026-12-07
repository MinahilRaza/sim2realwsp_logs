HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step (steady-state speed ~0.72×). This miscalibrates the policy's joint_vel readings, which drive its "still travelling → keep the gripper open" cue, its arm damping and probably its in-motion release timing. With the delay, tentative closing pulses also become near-full closes.

The finger-position predictor is behaviourally safe open-loop. On top of vel ×1.4 it changes the recorded grasp-before-lift and carry segments by ≤0.1 percentage point of "→ open" flips, and its only visible effect is fewer close commands in the far approach. Its benefit is a closed-loop effect (probe: min-opening <50 mm cases 39 → 26). The approach-phase fix does not address the later failure routes (ep 13 early carry release, ep 18 drop during lift, ep 9 lost grasp). I will check open-loop how the candidates change a7 at those recorded moments. Under the recalibration, the "still moving" reading during carry should push the release later. If a7 at ep 13 steps ~221–230 stays positive longer, the policy would release with x closer to the compartment, supporting the same cause for the carry-stage failure. If a7 is unchanged there, carry needs a separate explanation.

```python
cands_ol = OrderedDict([('orig', W), ('vel1.4', V14), ('v1.4+QP', QP), ('vel1.6', make_edit({'joint_vel': 1.6})), ('vel1.9', make_edit({'joint_vel': 1.9}))])
for e, (a_, b_) in [(13, (212, 236)), (18, (160, 178)), (9, (114, 132)), (19, (188, 204))]:
    ts = np.arange(a_, b_, 2)
    print('TARGET ep %d steps %s' % (e, ts))
    print('  milk x:', np.round(obs_tg[e, ts, 7], 3)); print('  milk y:', np.round(obs_tg[e, ts, 8], 3))
    for nm_, Wd_ in cands_ol.items():
        print('  %-8s a7:' % nm_, np.round(policy_act(Wd_, obs_tg[e, ts])[:, 7], 2))
# train ep13 release states for reference (does recalibrated policy delay train release too?)
ts = np.arange(150, 166, 2); print('TRAIN ep13', ts, ' milk x', np.round(obs_tr[13, ts, 7], 3))
for nm_, Wd_ in cands_ol.items():
    print('  %-8s a7:' % nm_, np.round(policy_act(Wd_, obs_tr[13, ts])[:, 7], 2))
```