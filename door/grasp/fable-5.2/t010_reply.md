HYPOTHESIS: The target gripper has a much lower finger force limit (finger speed is capped at 0.050 m/s in the target, against up to 0.157 m/s in training), so it cannot clamp the handle; failures arise where the policy's approach, turn or pull depends on a firm or fast gripper.

The speed statistics confirm the gripper change: target finger speeds pile up at 0.049-0.051 m/s and never exceed 0.053, whereas training speeds extend well beyond. The reconstructed command (sign of a[7] integrated in steps of 0.2) tracks finger motion in free space in both environments, which confirms that only the sign of a[7] matters, so the policy cannot ask for more grip force through a larger a[7]. The mean command and width profiles over time are similar, but the target fingers end wider (0.044 vs 0.036 m) because the handle pushes finger 0 open. What I still lack is the mechanism of the actual failures. I will now examine the failing target episodes 1, 5 and 14 against their training twins step by step through approach, grasp and turn: finger positions, command, distance to the handle and its components, handle angle and hinge, to see whether the failure comes from the fingers arriving late (slow opening or closing) or from the handle escaping a weak clamp.

```python
def trace(O, A, C, e, ts):
    for t in ts:
        h2e = O[e,t,10:13]
        print(f't={t:3d} d {np.linalg.norm(h2e):.3f} h2e [{h2e[0]:+.3f} {h2e[1]:+.3f} {h2e[2]:+.3f}] handle {O[e,t,13]:+.3f} hinge {O[e,t,6]:+.3f} f0 {O[e,t,60]:.4f} f1 {O[e,t,61]:+.4f} cmd {C[e,t]:+.1f} a7 {A[e,t,7]:+.2f} a {np.round(np.clip(A[e,t,:7],-1,1),2)}')
ts = list(range(30,131,10))+list(range(140,261,20))+[300,400,499]
for e in [5,14]:
    print(f'===== TRAIN ep {e} (success {int(tr["success"][e])})'); trace(To,Ta,c_tr,e,ts)
    print(f'===== TARGET ep {e} (success {int(tg["success"][e])})'); trace(Go,Ga,c_tg,e,ts)
```