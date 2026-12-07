HYPOTHESIS: The pot body is 1.2× larger so the handle loops/rim are 2.8 cm higher; the policy's descent is an open-loop joint-space trajectory (it reads its own joint angles, not pot/handle/eef heights), so the fingers land on the handle loop and the arm stalls in contact.

The sensitivity test shows the network almost ignores the Cartesian height inputs: shifting pot z, handle z or eef z by 2.8 cm changes actions by |Δa|≈0.01–0.02 and the intended vertical motion by <0.4 mm/step; only the relative-vector "up" component has a modest effect on arm0 (+2.4 mm/step). So the arm height during the approach must be inferred from the joint angles (pos/cos/sin inputs), which carry the home-pose-relative trajectory. The remaining lever is therefore a joint-space perception shift: make the network perceive the arm as being ~2.8 cm lower than it is (Δq = J⁺·(0,0,−δ), applied consistently to joint_pos, cos and sin inputs, which is exactly representable in W0/b0 because cos(q+Δ), sin(q+Δ) are linear in cos q, sin q). I now test this counterfactually on the target approach states with per-state Δq for δ = 1.4/2.8/4.2 cm and check whether the intended vertical motion rises by several mm/step for both arms; a clear, monotone upward response would confirm the joint-angle pathway and make the edit viable.

```python
def dq_for_shift(q, base, yaw, dv, lam=1e-3):
    J=jac(q,base,yaw); return J.T@np.linalg.solve(J@J.T+lam*np.eye(3), dv)
def joint_fiction(O, dv0, dv1, per_state=True):
    O2=O.copy()
    for n in range(len(O)):
        for (qs,cs,ss,base,yaw,dv) in [(slice(19,26),slice(26,33),slice(33,40),B0,np.pi/2,dv0),(slice(69,76),slice(76,83),slice(83,90),B1,-np.pi/2,dv1)]:
            q=O[n,qs]; d=dq_for_shift(q,base,yaw,dv)
            O2[n,qs]=q+d; O2[n,cs]=np.cos(q+d); O2[n,ss]=np.sin(q+d)
    return O2
# check how cos/sin inputs relate to joint pos in data
print('cos check', np.abs(np.cos(o_tg[0,:,19:26])-o_tg[0,:,26:33]).max(), 'sin check', np.abs(np.sin(o_tg[0,:,19:26])-o_tg[0,:,33:40]).max())
for delta in [0.014,0.028,0.042]:
    for sgn,lab in [(-1,'perceive LOWER'),(1,'perceive HIGHER')]:
        dv=np.array([0,0,sgn*delta])
        O2=joint_fiction(O,dv,dv)
        a2=policy_act(W,O2); i0=intended_batch(O,a2,0); i1=intended_batch(O,a2,1)   # Jacobian at the TRUE configuration
        print(f'{lab} by {delta:.3f}: d(z-motion) arm0 {1000*(i0[:,2]-base0[:,2]).mean():+.2f} arm1 {1000*(i1[:,2]-base1[:,2]).mean():+.2f} mm/step ; horizontal change arm0 {1000*np.linalg.norm((i0[:,:2]-base0[:,:2]).mean(0)):.2f} arm1 {1000*np.linalg.norm((i1[:,:2]-base1[:,:2]).mean(0)):.2f}; |da| {np.abs(a2-base_a).mean():.3f}')
```