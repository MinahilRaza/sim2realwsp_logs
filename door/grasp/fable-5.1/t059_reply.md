HYPOTHESIS: the target handle offers less grip (lower friction or higher door/handle resistance), so the hand slides along the lever and off the handle; the policy's response — opening the fingers wide and continuing to push/pull from an offset position — is maladapted, failing in ~15% of episodes (stuck against the leaf, lever stalling, lever slipping out).

Ep 5 shows the hand stuck 2 cm in front/2.5 cm beside/1.6 cm below the lever, pushing with mean |a|≈0.5 but not moving (blocked against the door), while ep 14 shows the hand sliding down the lever (0.14 m per rad vs 0.095 normal) with fingers fully open after the policy commanded a7≈-0.5…-1 for 90 steps. To design a principled edit I now need to know how the policy computes the gripper command and the hand's servoing: I'll compute the analytic input Jacobian of the actions (chain rule through the two tanh layers, computed by hand, no autograd) on turn- and pull-phase states from both environments and list the inputs with the largest influence on a7 and on the arm actions, plus how those inputs differ between the environments.

```python
W={n:load(n) for n in NAMES}
def jac(obs):
    x,pre0,h0,pre1,h1,out=policy_forward(W,obs[None])
    D0=(1-h0[0]**2); D1=(1-h1[0]**2)
    J=W['W2']@(D1[:,None]*W['W1'])@(D0[:,None]*W['W0'])   # 8 x 64 wrt normalized inputs
    return J, out[0]
def phase_mask(O,phase):
    hq=O[:,:,13]; hz=O[:,:,6]
    if phase=='turn': return (np.abs(hq)>0.3)&(np.abs(hq)<1.3)
    if phase=='pull': return (hz>0.05)&(hz<0.3)
rng=np.random.default_rng(0)
for phase in ['turn','pull']:
    for O,lab_ in [(tr['obs'],'train'),(tg['obs'],'target')]:
        m=phase_mask(O,phase); idx=np.argwhere(m); sel=idx[rng.choice(len(idx),300,replace=False)]
        Js=np.array([jac(O[e,t])[0] for e,t in sel]); outs=np.array([policy_act(W,O[e,t][None])[0] for e,t in sel])
        xs=np.array([normalize(O[e,t][None])[0] for e,t in sel])
        Jm=Js.mean(0)
        top=np.argsort(np.abs(Jm[7]))[::-1][:8]
        print(f"{phase} {lab_}: a7 mean {outs[:,7].mean():+.3f}; top inputs for a7:", ", ".join(f"{fieldname(j)}[{j}] J={Jm[7,j]:+.2f} x={xs[:,j].mean():+.2f}" for j in top))
```