HYPOTHESIS: The target arm responds about 2 steps late and about 0.7× as fast (weaker joint response). The policy partly uses joint velocity as a cue that the descent is ending, so in the slower target it issues the gripper-close command too early. It grasps about 1 cm higher on the cube (mean rel_g −0.010 vs −0.002 in training), which leaves the held cube near or below the 0.84 m threshold (ep 2) or in a weak edge grasp that slips (ep 1).

Run 45 shows the close command starts with the grip site about 1.9 cm above the cube centre in target vs about 0.8 cm in training. Descent speed at that moment is about −0.03 m/s vs −0.045 m/s, which matches the 0.7× steady-state velocity ratio from run 44. The descent during closing is similar in both (about 0.7–0.9 cm), so the problem is when the close decision is made, not how fast the gripper closes. To test causally whether the early close comes from reading the slower joint velocities, I run counterfactual forward passes around the close-onset window. On target observations I scale joint_vel (and joint_acc) up by 1/0.7. On training observations I scale them down by 0.7. Then I compare a7 pre-activations and onset times. If inflating target velocities delays the predicted close onset (and deflating training ones advances it), velocity misreading drives the early grasp. If a7 barely changes, the trigger is geometric and I must look elsewhere, e.g. at the eef/cube position inputs.

```python
W = current_weights()
def pre_out(W, obs):
    x,p0,h0,p1,h1,out = policy_forward(W, obs)
    return h1 @ W['W2'].T + W['b2']
def onset_from_a7(a7):
    c=a7>0
    for t in range(len(c)-5):
        if c[t:t+5].all(): return t
    return None
def cf_onset(D, idxs, scale_v=1.0, scale_acc=1.0, t0=60, t1=200):
    rows=[]
    for e in idxs:
        o=D['obs'][e].copy()
        o[:,F['joint_vel']]*=scale_v; o[:,F['joint_acc']]*=scale_acc
        p=pre_out(W,o)[:,7]
        tc0=onset_from_a7(D['actions'][e][:,7])
        tcs=onset_from_a7(p)
        rows.append((e,tc0,tcs, round(float(p[tc0-5:tc0+1].mean()),3) if tc0 else None))
    return rows
print("TARGET: orig onset, onset with v*1.43 (open-loop on recorded states), mean pre-a7 in 6 steps before orig onset")
for sv,sa in [(1,1),(1.43,1),(1.43,1.43),(1,1.43)]:
    r=cf_onset(tg,range(20),sv,sa)
    d=[ (b-a) for _,a,b,_ in r if a is not None and b is not None]
    print(f"v*{sv} acc*{sa}: onset shift mean {np.mean(d):+.1f} steps, per-ep {[x for x in d]}, pre-a7 before onset {np.mean([x[3] for x in r if x[3] is not None]):.3f}")
print("TRAIN:")
for sv,sa in [(1,1),(0.7,1),(0.7,0.7)]:
    r=cf_onset(tr,range(100),sv,sa)
    d=[ (b-a) for _,a,b,_ in r if a is not None and b is not None]
    print(f"v*{sv} acc*{sa}: onset shift mean {np.mean(d):+.2f} median {np.median(d)}, pre-a7 before onset {np.mean([x[3] for x in r if x[3] is not None]):.3f}")
```