HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out). During the approach the policy's descent is effectively open-loop in height, insensitive to all object-z inputs, so in the taller-pot environment the open fingertips reach rim height before the gripper is over the handle and jam on the rim. Separately, the absolute hold height leaves the bottom marginal.

The sensitivity test is decisive for the approach phase (steps 5–25). Commanded vertical motion responds by only ~0.1 mm/step per cm of handle height, relative or absolute, or of pot height, compared with a base descent of 16–17 mm/step. Only proprioception (joint angles) and the outward handle offset have noticeable effects. The policy never saw object-height variation at this stage, so it learned a fixed descent profile. Pure input translation cannot fix this, because the object-z channel is effectively unread here. Before choosing between a change to how strongly the network descends and a gated anticipatory term, I need to know whether the later phases (final descent, grasp, lift, hold) do read object height. Next I'll repeat the sensitivity analysis on training states in the pre-grasp/grasp window and in the hold window.

```python
def sens_report(Os, r, label):
    a0_ = policy_act(Wo, Os); base = potframe_cmd(Os, a0_, r)
    ez = np.array([0,0,0.01]); uo = unit_out(Os, r)*0.01
    tests = {}
    O1=Os.copy(); O1[:, 13+3*r+2] += 0.01; tests['g2h_z only']=O1
    O1=Os.copy(); O1[:, 7+3*r+2] += 0.01; O1[:, 10-3*r+2] += 0.01*0; tests['own handle_z abs only']=O1
    O1=Os.copy(); O1[:, [2,9,12]] += 0.01; tests['pot+handles z abs (no g2h)']=O1
    O1=shift_objects(Os, ez); tests['objects z all (incl g2h)']=O1
    tests['own joints+eef +1cm z'] = shift_eefpos(shift_robot(Os, r, ez), r, ez)
    O1=Os.copy(); O1[:, 13+3*r:15+3*r] += uo[:, :2]; tests['g2h_out only']=O1
    print(f'{label} robot{r}: n={len(Os)} base cmd (out,lat,up) mm', (base.mean(0)*1000).round(1), ' grip a', a0_[:, 8*r+7].mean().round(2))
    for k, Oc in tests.items():
        ac = policy_act(Wo, Oc); d = potframe_cmd(Oc, ac, r) - base
        print(f'   {k:30s} d cmd mm', (d.mean(0)*1000).round(2), ' d grip', (ac[:,8*r+7]-a0_[:,8*r+7]).mean().round(3))
Pk = Ptr
for r in [0,1]:
    m_pre = np.zeros(Otr.shape[:2], bool); m_pre[:, 25:60] = True
    m_pre &= (Otr[...,2] < 0.875)  # pot still on table
    sens_report(Otr[m_pre][::3], r, 'pre-lift steps25-60')
    m_hold = np.zeros(Otr.shape[:2], bool); m_hold[:, 150:500] = True; m_hold &= Pk[..., 5]
    sens_report(Otr[m_hold][::40], r, 'hold (success) 150-500')
```