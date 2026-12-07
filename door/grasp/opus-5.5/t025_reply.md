HYPOTHESIS: The target gripper's fingers are weak (force-limited, about 0.05 m/s). In a jam the policy reads the gripper as "open" from the unobstructed finger 2 (gripper_qpos[1]) and drives the hand toward the handle with a large impedance push, which pins the blocked finger 1 against the lever. The policy's "gripper open → go in" decision reads the wrong finger whenever the weak fingers are asymmetric.

The counterfactual confirms the dependence on the finger readings. On 256 recorded target jam states, making both readings equal to finger 1 (closed-ish) cuts the commanded push toward the handle from +37 mm to +12 mm (local y). It also turns the gripper command strongly toward open (a7 -0.23 → -0.91). Making both equal to finger 2 leaves the push unchanged (+39 mm), and zeroing gripper velocity changes nothing. So the "go in" push is driven by finger 2's position input. In training this is harmless, because the fingers move symmetrically during approach. Next I'll map the push as a function of a symmetric gripper aperture w (q1 = w, q2 = -w) on jam states and on normal training opening states. This shows where the threshold sits, and whether a "weaker" reading such as the average of the two fingers would cut the push enough. I'll also find which layer-0 units carry the finger-2 effect.

```python
ws = [0.0,0.005,0.01,0.015,0.02,0.025,0.03,0.035,0.04]
# normal train opening states: steps around pass time in successful train episodes
tr_open_states = np.concatenate([O[i, int(pt_tr.t[i])-3:int(pt_tr.t[i])+12] for i in range(100) if tr['success'][i] and pt_tr.t[i]>0])
for nm,S in [('target jam',jam_states),('train opening',tr_open_states)]:
    row=[]
    for w in ws:
        s=S.copy(); s[:,60]=w; s[:,61]=-w
        a=act(s); c=cmd_local_batch(s,a); row.append((c[:,1].mean(), a[:,7].mean()))
    print(nm, ' '.join(f'w{w:.3f}:y{y:+.0f}/a7{g:+.2f}' for w,(y,g) in zip(ws,row)))
# per-finger: vary only q2 with q1 fixed at actual
for nm,S in [('target jam',jam_states)]:
    row=[]
    for w in ws:
        s=S.copy(); s[:,61]=-w
        a=act(s); c=cmd_local_batch(s,a); row.append(c[:,1].mean())
    print(nm,'vary q2 only:', ' '.join(f'{w:.3f}:{y:+.0f}' for w,y in zip(ws,row)))
    row=[]
    for w in ws:
        s=S.copy(); s[:,60]=w
        a=act(s); c=cmd_local_batch(s,a); row.append(c[:,1].mean())
    print(nm,'vary q1 only:', ' '.join(f'{w:.3f}:{y:+.0f}' for w,y in zip(ws,row)))
```