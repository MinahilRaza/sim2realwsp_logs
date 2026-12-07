HYPOTHESIS: The target gripper's fingers are weak and slow (force-limited, about 0.05 m/s). In a jam, the policy reads the gripper as open, presumably from the unobstructed finger 2, and drives the hand hard toward the handle (commanded +35 to +42 mm along local y). That pins the weak finger 1 against the lever and creates a self-sustaining jam.

The Jacobian model fits well (R² ≥ 0.99), and the commanded hand offsets show a sharp contrast. While the fingers open in successful grasps, the policy commands only small motions (|y| ≤ 20 mm, then more once the handle is inside). In every jam or hover, it commands a large sustained push toward the handle: +33 to +42 mm in local y, -10 to -34 mm in local x, -8 to -18 mm in local z. The arm is stalled, so this is a compressed impedance spring that presses finger 1 onto the lever. My guess is that the policy decides to go in once the gripper reads as open, but in the target only finger 2 is open. I'll test this with counterfactual forward passes on the recorded jam states. I'll replace the finger readings with symmetric values (both at finger 1's blocked value, both at finger 2's open value, or swapped) and measure the change in the commanded local-y push. A large drop when both fingers read "closed" would mean the arm's go-in decision depends on the finger readings and is misled by the blocked-finger asymmetry.

```python
def cmd_local_batch(Ob_states, acts):
    out=[]
    for o,a in zip(Ob_states,acts):
        R=Rot.from_quat(o[qs]).as_matrix(); out.append(R.T@((0.05*a[:7])@Jt))
    return np.array(out)*1000
def act(obs, Wd=None): return np.asarray(policy_act(Wd or W, obs))
jam_states = np.concatenate([Ot[7,40:86], Ot[5,50:250], Ot[16,39:49]])
base_a = act(jam_states); base_c = cmd_local_batch(jam_states, base_a)
print('jam base cmd local mean', base_c.mean(0).round(1), ' a7 mean', base_a[:,7].mean().round(2))
variants = {}
s=jam_states.copy(); s[:,61]=-s[:,60]; variants['both=finger1 (closed-ish)']=s
s=jam_states.copy(); s[:,60]=-s[:,61]; variants['both=finger2 (open)']=s
s=jam_states.copy(); s[:,62]=0; s[:,63]=0; variants['zero gripper vel']=s
s=jam_states.copy(); s[:,60],s[:,61] = -jam_states[:,61].copy(), -jam_states[:,60].copy(); variants['swap fingers']=s
for k,s in variants.items():
    a=act(s); c=cmd_local_batch(s,a)
    print(f'{k:28s} cmd local mean {c.mean(0).round(1)}  a7 mean {a[:,7].mean():+.2f}')
```