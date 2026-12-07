HYPOTHESIS: The policy times its advance on the finger-1 reading and assumes the fast training gripper; in the target the fingers open three times slower (0.05 m/s cap) and are weak, so finger 0 butts against or is pinned beside the handle and stalls while the policy, reading finger 1 as open, keeps pushing, and later under-commands the pull.

The 4 cm injection behaves like the network's true closed-reading response: it sits between the true 2.5 cm and true 4 cm counterfactuals in the marginal jams (target ep14: +6 versus +8 and +37 mm/step) and is somewhat above the true 4 cm response in the deep jams. However, the closed-gripper response is not a pure back-off. It also drives the gripper sideways (about -25 to -35 mm/step along the finger axis) and along the handle (about -25), and the sideways command does not reverse when the handle is already centred. For a short frictional jam that drift is around a centimetre, but for a deep jam (finger 0 fully closed, needing about 14 steps to open once free) it could carry the gripper several centimetres off line. I need evidence on how deep jams evolve when the arm does back off. Training episodes 9 and 56 are deep jams where the original policy itself commanded a mild retreat, and both failed, so I will trace them step by step, together with the onset of target episodes 7 and 9. If those training episodes freed the finger and then lost the handle by overshooting sideways, the drift is a real danger and the response must be limited; if they failed for another reason, the drift is less of a concern.

```python
def trace_ep(O, HL, A, e, ts, Wlist=None):
    print('  t   f0     f1     lag  hq     hinge  hl_x    hl_y    hl_z   |act a7 | orig cmd [x y z]  | 4cm cmd [x y z] det')
    for t in ts:
        o = O[e, t]
        co = local_disp(a_out(WORIG_, o[None]))[0]; c4 = local_disp(a_out(W40, o[None]))[0]
        g = gate_val(W40, o[None])[0]
        print(' %3d %.4f %.4f %5.1f %+.3f %+.3f %+.4f %+.4f %+.4f | %+.2f | %+4.0f %+4.0f %+4.0f | %+4.0f %+4.0f %+4.0f %.2f' % (t, o[60], o[61], -1000 * (o[60] + o[61]), o[13], o[6], HL[e, t, 0], HL[e, t, 1], HL[e, t, 2], A[e, t, 7], co[0], co[1], co[2], c4[0], c4[1], c4[2], g))
print('TRAIN ep9 (fail, deep jam)'); trace_ep(Otr, HLt, Atr, 9, list(range(24, 60, 3)) + list(range(60, 140, 8)) + [160, 200, 260, 320, 380, 440, 499])
print('TRAIN ep56 (fail, deep jam)'); trace_ep(Otr, HLt, Atr, 56, list(range(28, 70, 3)) + list(range(70, 130, 10)) + [160, 200, 260, 320, 400, 499])
print('TARGET ep9 onset'); trace_ep(Otg, HLg, Atg, 9, list(range(22, 50, 2)) + [60, 100, 200, 300])
print('TARGET ep7 onset'); trace_ep(Otg, HLg, Atg, 7, list(range(22, 46, 2)) + [60, 76])
```