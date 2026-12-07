HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.5 vs 1, kp unchanged); because the policy re-anchors each joint target to the current position every step, the arm's un-damped momentum is never corrected by the controller, so a unit action pulse moves robot0's joint ~1.8× further than in training (0.0149 vs 0.0081 rad in the fitted model) and the arm overshoots the handle and knocks the pot.

The policy already contains a learned damping term: the pre-clip robot0 action falls with the joint's own velocity on joints 0,2,3,4,5,6 (−3.9, −1.7, −4.2, −3.9, −2.1, −1.6 action units per rad/s; ~0 on joint 1), which is what kept the critically damped arm well-behaved. In the discrete model, restoring the training velocity-decay factor requires ≈1.4–1.9 extra units/(rad/s) of damping per joint, i.e. roughly 1.4–2× the existing slope. I'll now quantify this with the discrete closed-loop model (per-step pulse displacement and velocity decay for ζ=1 vs ζ=0.5 with various added damping c), which tells me the target gain to aim for; then I'll test the candidate "read robot0 velocity more strongly" edit (scaling W0 columns 40–46) and measure its effective damping slopes and its side effects on recorded states.

```python
def maps(zeta, c=0.0, K=50, dt=0.05):
    M = M_of(K,zeta,dt)
    A = np.array([[1, M[0,1]-0.05*(1-M[0,0])*c],[0, M[1,1]+0.05*M[1,0]*c]])
    B = np.array([0.05*(1-M[0,0]), -0.05*M[1,0]])
    return A,B
def pulse_disp(zeta,c):
    A,B = maps(zeta,c); # displacement after unit action pulse: q1 = B0, v1 = B1; then q += A01 v, v*=A11
    return B[0] + B[1]*A[0,1]/(1-A[1,1]), A[1,1], B
for c0 in [0,2,4]:
    print(f"policy damping c0={c0}: train zeta=1 -> disp {pulse_disp(1.0,c0)[0]:.4f} vdecay {pulse_disp(1.0,c0)[1]:.3f} | target zeta=0.5 -> disp {pulse_disp(0.5,c0)[0]:.4f} vdecay {pulse_disp(0.5,c0)[1]:.3f}")
    for cadd in [1,1.5,2,2.5,3]:
        d,vd,B = pulse_disp(0.5,c0+cadd); print(f"     target with added c={cadd}: disp {d:.4f} vdecay {vd:.3f}")
print("B train", maps(1.0)[1], " B target", maps(0.5)[1])
# also zeta=0.7 in case
print("zeta0.7: ", pulse_disp(0.7,0)[:2], pulse_disp(0.7,2)[:2])
```