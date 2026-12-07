HYPOTHESIS: The policy reads the gripper's state almost entirely from finger 1; with the target's weak fingers, finger 0 (the one that meets and carries the handle) behaves differently from finger 1: on entry it stalls or is pinned against the handle face while finger 1 opens, so the policy thinks the gripper is open and keeps pushing forward, which holds the weak finger by friction; in the pull it is forced fully open while finger 1 closes on nothing, so the policy thinks the grasp is empty and pulls 20-30% less.

The remaining training failure type is not a gripper-reading problem: in episodes 34, 49 and 78 both fingers are fully open and symmetric, the policy commands a full advance (+30 to +38 mm/step, joint-4 action saturated) and the arm simply does not move, staying 4.3 cm short of the handle, so something outside the finger pathway blocks it. The candidate leaves those states unchanged (detector at zero), which is the expected and honest outcome; that failure type will remain in both environments at roughly its training rate. The candidate does react briefly in episodes 49 and 78 at t=36-40, where finger 0 touches the handle during the sweep, with one or two steps of retreat. Before saving, I want to know the direction of the motion the lag response commands, not only its depth component: I will convert the base and edited actions in lag states into commanded displacement of the handle in the gripper frame (depth, lateral, along the handle) using the fitted joint-to-frame model, to confirm the response is mainly a depth retreat and does not throw the gripper sideways.

```python
def local_disp(o):   # commanded per-step displacement of the handle in gripper frame (mm): x depth (+ = retreat), y finger axis, z along handle
    return 1000*0.05*np.clip(o[...,:7],-1,1)@J
def cmp_disp(name, S):
    b = a_out(W,S); e = a_out(WFULL,S); g = gate_val(WFULL,S)
    db = local_disp(b).mean(0); de = local_disp(e).mean(0)
    print(f'{name:22s} gate {g.mean():.2f} | base d[x y z] {db.round(1)} arm {np.clip(b[:,:7],-1,1).mean(0).round(2)} | EDIT d[x y z] {de.round(1)} arm {np.clip(e[:,:7],-1,1).mean(0).round(2)} | a7 {b[:,7].mean():+.2f}->{e[:,7].mean():+.2f}')
cmp_disp('target ep5 t44-60', Go[5,44:61]); cmp_disp('target ep5 t60-150', Go[5,60:150]); cmp_disp('target ep14 t48-60', Go[14,48:61])
cmp_disp('target ep7 t33-60', Go[7,33:61]); cmp_disp('target ep9 t31-60', Go[9,31:61]); cmp_disp('target ep16 t38-50', Go[16,38:51]); cmp_disp('target ep6 t41-59', Go[6,41:60])
cmp_disp('train ep9 t31-60', To[9,31:61]); cmp_disp('train ep56 t36-62', To[56,36:63]); cmp_disp('train ep53 t34-66', To[53,34:67])
# reference: what the base policy itself commands at pre-advance states when both fingers read closed vs open (its own retreat response)
S = np.array([To[e,t] for e in range(100) for t in range(38,49)])
for f in [0.002,0.014,0.03,0.04]:
    o = a_out(W, with_fingers(S,f,-f)); print(f'base policy, fingers read {1000*f:.0f} mm at pre-advance states: d[x y z] {local_disp(o).mean(0).round(1)}')
```