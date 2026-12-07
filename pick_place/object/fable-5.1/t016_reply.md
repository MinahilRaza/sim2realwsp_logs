HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy is a saturated, velocity-driven timed sequence (j2 at +1 nearly always, j4/j7 saturated), so the plunge depth and close timing are set by the arm dynamics, not by a height servo; on the shorter carton the fingers close around the top edge.

The outputs are heavily saturated (j2 98%, j4 80%, j7 100% at the clip), which explains why perception shifts produce incoherent, clipped responses: the policy is essentially bang-bang and its descent rate is the dynamical balance of saturated joint commands. The remaining question is what ends the plunge and starts the lift — if it is the finger closure (grip_qpos dropping to the carton width), then delaying the close or the perceived finger closure would prolong the plunge and lower the grasp. I will test this counterfactually on post-close plunge steps (tc+1…tc+12) in training: perceive the fingers as still open (qpos 0.04, qvel 0) and see whether the commanded dz stays negative instead of reversing; I will also check the reverse (perceive fingers closed early) on pre-close plunge steps.

```python
def post_close_samples(D, rec, lo, hi):
    S = []
    for r in rec:
        e, tc = int(r[0]), int(r[1])
        for t in range(tc+lo, tc+hi):
            S.append(D['obs'][e,t])
    return np.array(S)
Opc = post_close_samples(TR, rec_tr, 1, 13)
_,_,_,_,_,out_pc = policy_forward(W, Opc)
dz_pc = np.array([jac(Opc[k,14:21]) @ (0.05*np.clip(out_pc[k,:7],-1,1)) for k in range(len(Opc))])[:,2]
# arrange by offset from close
offs = np.tile(np.arange(1,13), len(rec_tr))
print('baseline mean cmd dz by step after close (mm):', [f'{1000*dz_pc[offs==k].mean():.1f}' for k in range(1,13)])
print('finger qpos by step after close:', [f'{Opc[offs==k,60].mean():.3f}' for k in range(1,13)])
Op = Opc.copy(); Op[:,60] = 0.04; Op[:,61] = -0.04; Op[:,62:64] = 0.0
dz1, g1 = preclip_dz(Op); dz1 = np.array([jac(Op[k,14:21]) @ (0.05*np.clip(policy_act(W,Op[k:k+1])[0,:7],-1,1)) for k in range(len(Op))])[:,2]
print('fingers perceived OPEN mean cmd dz by step (mm):', [f'{1000*dz1[offs==k].mean():.1f}' for k in range(1,13)])
print('fingers perceived OPEN mean a7 by step:', [f'{policy_act(W,Op[offs==k])[:,7].mean():.2f}' for k in range(1,13)])
print('baseline a7 by step:', [f'{policy_act(W,Opc[offs==k])[:,7].mean():.2f}' for k in range(1,13)])
# also perceive fingers closed (0.024) on pre-close plunge steps
Opre = post_close_samples(TR, rec_tr, -6, 1); offs2 = np.tile(np.arange(-6,1), len(rec_tr))
dz_pre = np.array([jac(Opre[k,14:21]) @ (0.05*policy_act(W,Opre[k:k+1])[0,:7]) for k in range(len(Opre))])[:,2]
Op2 = Opre.copy(); Op2[:,60] = 0.024; Op2[:,61] = -0.024
dz2 = np.array([jac(Op2[k,14:21]) @ (0.05*policy_act(W,Op2[k:k+1])[0,:7]) for k in range(len(Op2))])[:,2]
print('pre-close baseline dz by offset:', [f'{1000*dz_pre[offs2==k].mean():.1f}' for k in range(-6,1)])
print('pre-close fingers perceived CLOSED dz:', [f'{1000*dz2[offs2==k].mean():.1f}' for k in range(-6,1)])
```