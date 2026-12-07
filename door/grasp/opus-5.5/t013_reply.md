HYPOTHESIS: The target gripper's fingers are much weaker (force-limited, about 0.05 m/s). When the arm presses the hand toward the handle, a finger touching the handle is pushed shut or partly shut. Either the handle never gets between the fingers and the hand hovers about 3.5 cm away with the gripper open (target episodes 5, 7, 9, 14, 16), or, while pulling, the handle levers finger 1 fully open and slips out of the grip (episode 1, where the door stalled at 0.30 and drifted back).

Episode 1 shows the second weak-grip effect. After the turn, the handle pushed finger 1 to its open limit (0.040) and finger 2 closed to 0, so the grip was not holding the handle. The hand ended 4.6–4.8 cm from the handle instead of 3.0–3.9 cm, and the door opened only to 0.30 and drifted back to 0.27 while the policy kept commanding close (a7 ≈ +0.65). Seventeen of 20 target episodes end in this one-sided [0.040, 0.000] posture, so pulling with the weak gripper is marginal even when it succeeds. Final hinge angles are a bit lower too: 0.364–0.39 in several target episodes versus about 0.40 in training. Before choosing an edit I need to know how the network decides to close or keep opening near the handle, and how it moves the arm then. I'll compute activations for all recorded states and characterise the hover states against successful grasp onsets: the h2e vector, finger positions, and the a7 pre-activation. If hover states differ from grasp onsets mainly in distance (3.4 cm versus about 2.2 cm), that would point to the trigger.

```python
W = current_weights()
print(edited())
import torch
def fwd(obs, Wd=None):
    Wd = Wd or W
    return policy_forward(Wd, obs)
Xtr = O.reshape(-1,64); Xtg = Ot.reshape(-1,64)
res_tr = fwd(Xtr); res_tg = fwd(Xtg)
out_tr = np.asarray(res_tr[5]).reshape(100,500,8); out_tg = np.asarray(res_tg[5]).reshape(20,500,8)
print('reproduce actions: train max err', np.abs(out_tr-A).max(), ' target', np.abs(out_tg-At).max())
# grasp onset in train: first t after opening where q1>0.03 and a7 >0 and d<0.03
for nm,Ob,Ac,ids in [('train',O,A,range(20)),('target',Ot,At,range(20))]:
    print(nm)
    for i in ids:
        d=np.linalg.norm(Ob[i,:,h2e],axis=-1)
        cand=[t for t in range(30,300) if Ob[i,t,60]>0.025 and Ac[i,t,7]>0.5 and d[t]<0.04]
        t=cand[0] if cand else -1
        v=Ob[i,t,h2e]
        print(f'  ep{i:2d} grasp_onset t{t:4d} d{d[t]:.3f} h2e[{v[0]:+.3f},{v[1]:+.3f},{v[2]:+.3f}] g{Ob[i,t,60]:.3f},{Ob[i,t,61]:+.3f} hq{Ob[i,t,13]:.2f}')
```