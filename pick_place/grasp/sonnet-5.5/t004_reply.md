HYPOTHESIS: The target gripper's finger actuation is slower. Under the same open command its fingers start moving later and reach about one third of the training speed (~0.02 vs ~0.063 m/s), so the policy's timed close-then-lift sequence does not secure the carton.

Run 3 shows that for the identical step-0 command (a7 = -1, open), the target fingers barely move at step 1 (qvel 0.0003 vs 0.016 m/s). They then accelerate to only ~0.02 m/s, while the training fingers reach 0.063 m/s and are fully open by step 6. The arm joints are identical at step 1, and arm actions diverge only because the policy reads the different gripper state. Before blaming only the gripper, I need to check that the arm dynamics are unchanged. I'll fit a simple linear per-joint model of joint-position change from action and velocity on training data and test it on target data. I'll also quantify finger dynamics with a similar model: finger velocity versus command sign and previous velocity. If the arm model transfers with the same residuals and the finger model does not, the change is in the gripper alone.

```python
from sklearn.linear_model import LinearRegression
def arm_xy(obs, act, j):
    X = np.concatenate([act[:,:-1,j:j+1], obs[:,:-1,35+j:36+j], obs[:,:-1,14:21]], -1).reshape(-1,9)
    y = (obs[:,1:,14+j]-obs[:,:-1,14+j]).ravel()
    return X,y
for j in range(7):
    X,y = arm_xy(tr['obs'], tr['actions'], j)
    m = LinearRegression().fit(X,y)
    Xt,yt = arm_xy(obs_t, act_t, j)
    rtr = np.sqrt(np.mean((m.predict(X)-y)**2)); rtg = np.sqrt(np.mean((m.predict(Xt)-yt)**2))
    bt = np.mean(m.predict(Xt)-yt)
    print(f'joint {j}: coef act {m.coef_[0]:.4f} vel {m.coef_[1]:.4f}; rmse train {rtr:.5f} target {rtg:.5f} bias {bt:.5f}')
# gripper: finger velocity next step from command and current vel/pos, check per environment
def g_xy(obs, act):
    a = act[:,:-1,7]; 
    X = np.stack([np.sign(a), a, obs[:,:-1,62], obs[:,:-1,60]], -1).reshape(-1,4)
    y = obs[:,1:,62].ravel(); return X,y
for nm,(o,a) in {'train':(tr['obs'],tr['actions']), 'target':(obs_t,act_t)}.items():
    X,y=g_xy(o,a); m=LinearRegression().fit(X,y)
    print(nm, 'finger vel model coef [sign(a), a, vel, pos]', m.coef_.round(4), m.intercept_.round(4), 'R2', m.score(X,y).round(3))
```