HYPOTHESIS: The target's handle_pos sensor has a constant +1.0 cm world-x offset, which shifts the policy's approach set point and causes the collision stall. There is also 3 mm white noise per axis, which may add jitter to decisions that depend on small handle-relative distances (gripper opening, contact), a possible secondary cause.

Fix A is saved and exact. The edited network on raw target observations matches the original on de-biased observations to 9e-8 over all 10,000 target states. On training observations it changes actions by a mean |Δa| of 0.01–0.11, largest on a[3] and the gripper a[7], i.e. it behaves as if the handle were 1 cm further in −x. That is expected and only reported. Next I'll measure how much the remaining 3 mm noise matters. For approach-, grasp- and turning-phase states (training rollouts, clean inputs), I'll compute the policy's action response to handle-sensor perturbations: action std under 3 mm noise (fixed seed, 50 draws), compared with the systematic action shift from a 1 cm bias. I'll also inspect target episode 12, which reached and partly turned the handle (0.51 rad) but never opened the door, to see whether noise drives a different failure mode there. If the noise-induced action std is small relative to the action magnitudes and the momentum-filtered displacement is ≲1–2 mm, Fix A alone should be enough. If it is comparable to the bias effect, I need a noise-robustness edit too.

```python
import shutil
shutil.copytree('/work/edited','/work/best_1',dirs_exist_ok=True)
rng=np.random.default_rng(0)
def phase_of(o):
    hq=np.abs(o[...,13]); hg=o[...,6]
    ph=np.full(hq.shape,'approach',dtype=object)
    ph[(hq>0.05)&(hg<0.02)]='turn'; ph[hg>=0.02]='pull'
    return ph
O=o_tr[:100].reshape(-1,64); ph=phase_of(O)
a0=policy_act(W,O)
stds=[]
for k in range(30):
    On=O.copy(); n=rng.normal(0,0.0029,(len(O),3)); On[:,3:6]+=n; On[:,10:13]+=n
    stds.append(policy_act(W,On)-a0)
stds=np.array(stds)
ab=policy_act(W,corrected(O,-0.01))-a0   # effect of +1cm bias
for p in ['approach','turn','pull']:
    m=ph==p
    print(p, m.sum(), 'noise action std', stds[:,m].std(0).mean(0).round(3), '\n      bias |Δa| mean', np.abs(ab[m]).mean(0).round(3))
# displacement of eef from noise: per-step random action noise filtered by momentum (approx: sum over 30 steps of J*g*Δa, random-walk)
dn = stds[:, (ph=='approach')][:, :, :7]*g_ss  # dq noise per step
print('per-step eef noise (mm, rms):', (np.sqrt(((dn@J.T)**2).mean((0,1)))*1000).round(3), ' -> over 30 uncorrelated steps rms:', (np.sqrt(((dn@J.T)**2).mean((0,1))*30)*1000).round(2))
```