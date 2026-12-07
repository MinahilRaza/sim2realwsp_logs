HYPOTHESIS: The target environment applies actions with a delay of a few control steps (zero joint and finger motion on the first step) and possibly a larger arm gain; the delayed feedback makes the policy oscillate, which breaks the grasp timing.

In the target, the first action produced zero displacement in every joint and in both fingers, while in training it moved at once. The mean commands of joints 0, 2, 4 and 6 are also 3-6 times larger in the target (|cmd| 0.35/0.64/0.49/0.46 against 0.10/0.09/0.20/0.12), which fits a feedback loop that oscillates under delay. Per-step motion is about 1.45 times larger, so delay alone may not be the whole story. I will now measure the delay directly. For each joint and the fingers, I will regress the per-step displacement on current and past actions (lags 0-6) in both environments, and list the first steps raw. A delay of n shows as zero weight for lags below n, and the total gain shows whether the actuation strength changed.

```python
from numpy.linalg import lstsq
np.set_printoptions(linewidth=200, suppress=True, precision=3)
# raw first steps: joint 1 and joint 3 velocity and finger opening, train vs target, one episode
for j in (0, 5):
    s=ms[j]
    print('seed',s)
    print(' tr a1', tr['actions'][s,:10,1], ' dq1/step', 1e3*np.diff(tro[s,:11,11]))
    print(' tg a1', tg['actions'][j,:10,1], ' dq1/step', 1e3*np.diff(tgo[j,:11,11]))
    print(' tr a7', tr['actions'][s,:10,7], ' gap', 1e3*(tro[s,:11,56]-tro[s,:11,57]))
    print(' tg a7', tg['actions'][j,:10,7], ' gap', 1e3*(tgo[j,:11,56]-tgo[j,:11,57]))
# ARX: dq_i(t) = sum_k c_k a_i(t-k) + d*dq_i(t-1)... first FIR fit (lags 0..8), reach phase t 8..70, pooled joints 1..6, only target/training data
def fir(o,a,i,K=9,t0=0,t1=70):
    X=[];y=[]
    for e in range(o.shape[0]):
        for t in range(t0,t1):
            X.append([a[e,t-k,i] if t-k>=0 else 0. for k in range(K)]); y.append(o[e,t+1,10+i]-o[e,t,10+i])
    X=np.array(X);y=np.array(y)
    c,_,_,_=lstsq(X,y,rcond=None); r=y-X@c
    return c, 1-(r**2).sum()/((y)**2).sum()
print('\nFIR coefficients dq_i(t) on a_i(t-k), k=0..8 (mrad per unit action)')
for i in range(7):
    ct,r2t=fir(m, tr['actions'][ms].astype(float), i); cg,r2g=fir(tgo, tg['actions'].astype(float), i)
    print('j%d train'%i, 1e3*ct, 'R2 %.3f sum %.2f'%(r2t,1e3*ct.sum())); print('   targ ', 1e3*cg, 'R2 %.3f sum %.2f'%(r2g,1e3*cg.sum()))
```