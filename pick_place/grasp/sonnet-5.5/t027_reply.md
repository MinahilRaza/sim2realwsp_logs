HYPOTHESIS: The target gripper's fingers move ~2.5-3x slower. The policy's switch from "pre-lift" (slow descent, a ~-0.9 mm/step z drift, almost no horizontal motion) to "lift-and-go" (+1.8, +2.9, +3.0 mm/step in x, y, z) is driven by its arm-momentum units, not by finger contact. In the target the switch happens while the fingers are still 1-2 cm from the carton.

Run 26 shows the policy's own pre-lift behaviour is a good "wait" behaviour. Over the 5 steps before contact it descends slowly with ~0.5 mm/step horizontal drift. Over the 5 steps after, it moves 3-4 mm/step diagonally up and toward the target bin, which is why late-closing fingers miss the carton sideways. The plan that best uses the policy's own computation is to hold the lift-switch population (the h1 units that flip at lift onset) in its pre-lift state while the fingers have not yet reached the carton, and let the policy's own lift resume once they have. First I'll verify on recorded target states that such a population push works. Around seed 9's premature lift (steps 66-82) and across all training lift onsets, I'll add a push of -λ·(H_post - H_pre) to the layer-1 pre-activations for λ = 0.5, 1, 2. I'll check that the actions return to the pre-lift pattern (hand motion near 0 horizontally, slightly down) and that the gripper command stays "close", since a7 dropping to "open" would deadlock the wait.

```python
D = (Hpost-Hpre).mean(0)          # h1-space switch direction (pre-lift -> lift)
def act_with_h1push(Wt, O, lam):
    x,p0,hh0,p1,hh1,out = policy_forward(Wt, O)
    p1b = p1 - lam*D[None,:]
    h1b = np.tanh(p1b)
    return np.clip(h1b@Wt['W2'].T + Wt['b2'], -1, 1)
def summarize(a): 
    m = (a[:,:7]@J.T)*1000
    return f'eef mm/step x {m[:,0].mean():+.2f} y {m[:,1].mean():+.2f} z {m[:,2].mean():+.2f} | a7 mean {a[:,7].mean():+.2f} min {a[:,7].min():+.2f}'
e=seeds.index(9); Os=obs_t[e,66:84]
for lam in [0,0.5,1,2]:
    print('seed9 target 66-83, lam',lam, summarize(act_with_h1push(W,Os,lam)))
Oon=np.array([tr['obs'][k,g+1:g+5] for k,t,g in ons]).reshape(-1,64)
for lam in [0,0.5,1,2]:
    print('train post-contact g+1..g+4, lam',lam, summarize(act_with_h1push(W,Oon,lam)))
print('train pre-contact g-4..g actual policy:', summarize(policy_act(W, np.array([tr['obs'][k,g-4:g+1] for k,t,g in ons]).reshape(-1,64))))
```