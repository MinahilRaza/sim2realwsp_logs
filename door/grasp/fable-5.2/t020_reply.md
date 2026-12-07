HYPOTHESIS: The target gripper has a much lower finger force limit (finger speed capped at 0.050 m/s); the policy begins opening only as the fingertips arrive at the handle, and when finger 0 lands on the handle face before it is open far enough (about 0.035 m) the weak actuator cannot slide it outward under the arm's forward push, so the handle never enters the gripper; a looser hold during the pull is a secondary effect.

The survey found hidden units that code approach progress. Several switch as the gripper nears the handle (around 0.09-0.13 m) and some of them return to their far-reach value once the handle is being turned; unit 28, for example, is about -0.4 far away, +0.8 to +0.9 at 0.05-0.10 m, and -0.93 to -1.0 during turn, pull and hold, and it already has a small opening weight on a[7]. Units 75, 10 and 240 have similar profiles. Such units are the policy's own "about to grasp" signal, and strengthening the gripper output's reading of them would bring the opening forward only in that phase, leaving the arm outputs and the later phases alone. Before designing that, I need their time courses per episode, since the within-bin spread was large (about 0.5). I will print the activations of these candidates and a[7] over t=0-70 for several episodes in both environments, along with the step at which the opening currently starts and the step of first contact, to see how early and how consistently each unit switches.

```python
cands = [28, 75, 10, 240, 211, 29, 87]
def show_units(h1, A, O, C, e, name, ts=range(0,72,3)):
    ts = list(ts)
    print(f'--- {name} ep{e}  t: '+' '.join(f'{t:5d}' for t in ts))
    print('   d      '+' '.join(f'{np.linalg.norm(O[e,t,10:13]):5.2f}' for t in ts))
    print('   a7     '+' '.join(f'{A[e,t,7]:+5.2f}' for t in ts))
    print('   cmd    '+' '.join(f'{C[e,t]:+5.1f}' for t in ts))
    print('   f0(mm) '+' '.join(f'{1000*O[e,t,60]:5.1f}' for t in ts))
    for j in cands:
        print(f'   u{j:<4d}  '+' '.join(f'{h1[e,t,j]:+5.2f}' for t in ts))
for e in [5,14,1,78]:
    show_units(h1_tr, out_tr, To, c_tr, e, 'train')
for e in [5,14]:
    show_units(h1_tg, out_tg, Go, c_tg, e, 'target')
```