HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.5 vs 1); the policy's learned velocity-damping terms are tuned for the critically damped arm and are ~2 action-units/(rad/s) too weak per robot0 joint, so robot0 overshoots and knocks/tilts the pot.

Scaling the velocity input columns does raise the damping slopes on joints 0,3,4 (and less on 5,6), but it barely helps joints 1–2 (slope ≈0, and the change on joint 1 even correlates positively with velocity) and it changes robot1's and the gripper actions by 0.05–0.14 on average at s=2 — collateral changes to an arm whose dynamics did not change. So a blunt input rescale is not the right tool; I'll compare it with an explicit damping pathway added only to robot0's seven joint outputs. For that I need spare capacity: I'll look for hidden units in both layers whose activation is essentially constant over all recorded states (dead/saturated units that act as biases and can be freed without changing the policy, after moving their constant contribution into the next layer's bias), and also check how the policy reads robot0_joint_acc, in case that pathway matters in the target.

```python
X_all = normalize(np.concatenate([tr['obs'].reshape(-1,119), tg['obs'].reshape(-1,119)]))
H0 = np.tanh(X_all@W['W0'].T + W['b0']); H1 = np.tanh(H0@W['W1'].T + W['b1'])
s0 = H0.std(0); s1 = H1.std(0)
print("layer0 units with std<0.02:", np.sum(s0<0.02), " <0.05:", np.sum(s0<0.05), " <0.1:", np.sum(s0<0.1))
print("layer1 units with std<0.02:", np.sum(s1<0.02), " <0.05:", np.sum(s1<0.05), " <0.1:", np.sum(s1<0.1))
o0 = np.argsort(s0)[:20]; o1 = np.argsort(s1)[:20]
print("lowest-std layer0 units:", o0, s0[o0].round(3), "means", H0.mean(0)[o0].round(2))
print("lowest-std layer1 units:", o1, s1[o1].round(3), "means", H1.mean(0)[o1].round(2))
# output importance of layer1 units: |W2[:,m]| * std
imp1 = np.abs(W['W2']).max(0)*s1
print("layer1 units smallest output influence (max|W2|*std):", np.argsort(imp1)[:20], np.sort(imp1)[:20].round(4))
# acceleration sensitivity
Sacc = np.zeros((16,7))
for j in range(7):
    xp = Xs.copy(); xp[:,47+j]+=1; xm = Xs.copy(); xm[:,47+j]-=1
    Sacc[:,j] = ((preclip_from_x(W,xp)-preclip_from_x(W,xm))/2).mean(0)
print("acc sensitivity (robot0 actions rows, normalized units):"); print(Sacc[:7].round(3))
```