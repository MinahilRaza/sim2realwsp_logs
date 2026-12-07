HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's close commit is timed by approach cues and essentially ignores the carton-top height, so in the target it often commits 2-4 cm above the short top (gable pinch, knock-over, slip) and succeeds only when its marginal grip decision chatters long enough to probe down to the body.

The depth-below-top variable f separates the outcomes. Commits sit at a median f of −0.024 in training and −0.028 in target successes, but +0.023 in target failures, i.e. 2.3 cm above the top. A "keep open while f > −0.02" rule would never fire during the original policy's grasped-lift and carry states (0.0%) and only rarely on grasped states (about 1%). It would, however, fire after release in the target bin (place-phase states, where the hand rises and the policy sometimes re-closes the empty gripper). So the gate must also require the carton to be in the start bin (y < 0), restricting it to the pre-grasp situation. That makes it a gated override of the grip output, i.e. the fallback category. I'll treat it as one candidate and compare it against alternatives. To build it without disturbing the learned computation, I need near-constant hidden units whose contributions can be folded exactly into biases. Next I'll find those h0 and h1 units over all 60k recorded states and measure the action change caused by folding them.

```python
Oall=np.concatenate([tr['obs'].reshape(-1,64), tg['obs'].reshape(-1,64)])[::2]
x,p0,h0,p1,h1,out=policy_forward(W_orig,Oall); h0=np.asarray(h0); h1=np.asarray(h1)
s0=h0.std(0); s1=h1.std(0)
o0=np.argsort(s0)[:8]; o1=np.argsort(s1)[:8]
print('h0 lowest-std units', [(int(u), round(float(s0[u]),4), round(float(h0[:,u].mean()),3)) for u in o0])
print('h1 lowest-std units', [(int(u), round(float(s1[u]),4), round(float(h1[:,u].mean()),3)) for u in o1])
# impact of folding each candidate
a_ref=np.asarray(out)
def fold_h0(W,u):
    W=dict(W); W['b1']=W['b1']+W['W1'][:,u]*h0[:,u].mean(); W1=W['W1'].copy(); W1[:,u]=0; W['W1']=W1; return W
def fold_h1(W,v):
    W=dict(W); W['b2']=W['b2']+W['W2'][:,v]*h1[:,v].mean(); W2=W['W2'].copy(); W2[:,v]=0; W['W2']=W2; return W
for u in o0[:4]:
    a2=policy_act(fold_h0(W_orig,u),Oall); print('fold h0',u,'max|da| %.4f mean %.5f'%(np.abs(a2-np.clip(a_ref,-1,1)).max(),np.abs(a2-np.clip(a_ref,-1,1)).mean()))
for v in o1[:4]:
    a2=policy_act(fold_h1(W_orig,v),Oall); print('fold h1',v,'max|da| %.4f mean %.5f'%(np.abs(a2-np.clip(a_ref,-1,1)).max(),np.abs(a2-np.clip(a_ref,-1,1)).mean()))
print('grip pre-activation pct 50/90/99/max:', np.round(np.percentile(a_ref[:,7],[50,90,99,100]),2))
```