HYPOTHESIS: the spring's handle lag places the hand lower/forward relative to the handle site early in the turn, a geometry the policy learned to read as "grasp and pull", so it commands the fingers closed too early; the rear finger then loses its hook on the lever, the hand slides off, and the handle springs back.

The extra closing drive in the target turn is spread over many hidden units (top-15 units sum to −0.04 of a +0.08 total), so there is no single "grasp" unit to attenuate; the a7 output is a distributed, noisy function whose mean shifts with the hand geometry. Before choosing between an output-side fix (a7 bias/scaling) and an input-side fix (how the policy reads handle angle vs hand offset), I need the gripper's response rule, because that determines how a mean a7 shift translates into finger motion: I will inspect the finger motion against a7 in the free, no-contact approach phase (steps 0-45) and fit a simple first-order model (incremental target, proportional vs sign-based) as a data model only.

```python
e=0
print("ep0 approach: t a7 f1 f1vel")
for t in range(0,48,2): print(t, f"{a_tr[e,t,7]:+.2f} {o_tr[e,t,60]:.4f} {o_tr[e,t,62]:+.4f}")
# test models on free segments: training steps 0-45 across all episodes (dist>0.05)
seg=[(e,t) for e in range(100) for t in range(1,45) if np.linalg.norm(o_tr[e,t,10:13])>0.05]
import itertools
def sim(rule, s, k):
    err=0; n=0
    for e in range(100):
        tgt=0.0; q=o_tr[e,0,60]; qs=[]
        for t in range(0,45):
            a=a_tr[e,t,7]; inc = s*np.sign(a) if rule=='sign' else s*a
            tgt=np.clip(tgt+inc,-1,1)           # normalized target: -1 open(0.04), +1 closed(0)
            qtarget=0.02-0.02*tgt
            q=q+k*(qtarget-q); qs.append(q)
            err+=(q-o_tr[e,t+1,60])**2; n+=1
    return np.sqrt(err/n)
for rule in ['sign','prop']:
    for s in [0.05,0.1,0.2,0.3,0.5,1.0]:
        print(rule, s, [f"k={k}: {sim(rule,s,k):.4f}" for k in [0.2,0.4,0.7,1.0]])
```