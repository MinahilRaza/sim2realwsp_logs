HYPOTHESIS: Robot0's joint controller is underdamped in the target (kp = 50, ζ ≈ 0.5). The result is a too-fast, overshooting reach, driven by joint 1's command exceeding the action limit (pre-clip z ≈ 3), and persistent jitter of robot0 near its handle, which prevents or loosens its grasp.

The network has no redundant units: the highest correlation between any two units is 0.87 in layer 0 and 0.91 in layer 1. A velocity relay therefore cannot be added without taking over some learned function; its cost has to be measured. Separately, joint 1's saturation must be handled by bringing its reach command back into the action range. Under target dynamics a saturated command gives 1.85× the trained speed. A joint-1 row scale of about 0.85/3 ≈ 0.28 makes its typical reach command (z ≈ 3) land at 0.85, which is what the idealised compensation produces. I'll compare four output-level policies in the reach model:
- V1: damping on all robot0 joints with matched scaling (s = 0.85, c = −1.93); already known to be insufficient.
- V2: V1 plus a joint-1 scale of 0.28.
- V3: V1 plus a joint-1 scale of 0.5.
- V4: no damping; joint 1 scaled by 0.28 and the other joints by 0.85. This is achievable by row rescaling alone.
Because joint 1's grasp, lift and hold commands are mostly unsaturated, a strong joint-1 scale also weakens its effort there. So I'll also report how much joint 1's clipped action changes on recorded training states in those phases. If V2 approaches the ideal (single-digit mm deviation), the relay fix is worth its cost. If V4 already does most of the work, the simpler row-only fix is a strong alternative.

```python
def variant(o, s=0.851, c=-1.93, s1=None, damp=True):
    z=zfun(W0,o); a=np.clip(z,-1,1)
    sv=np.full(7,s); 
    if s1 is not None: sv[1]=s1
    a[:,0:7]=np.clip(sv*z[:,0:7]+(c*o[:,40:47] if damp else 0),-1,1); return a
VARS={'V1 damp s.85':dict(),'V2 damp s.85 s1=.28':dict(s1=0.28),'V3 damp s.85 s1=.5':dict(s1=0.5),
      'V4 nodamp s.85 s1=.28':dict(s1=0.28,damp=False),'V5 nodamp s.85 s1=.5':dict(s1=0.5,damp=False)}
for nm,kw in VARS.items():
    SO,SA=sim_batch_f(lambda o: variant(o,**kw),O0_all,(0.525,1.05),NS); metrics2(SO,nm)
# action change of joint1 on recorded training states by phase for s1 scaling (clipped action)
for s1 in [0.28,0.5]:
    out=[]
    for nm,(a_,b_) in [('reach',(0,25)),('grasp',(25,60)),('lift',(60,120)),('hold',(150,500))]:
        z=Zall[:,a_:b_,1]; out.append('%s %.3f->%.3f'%(nm,np.abs(np.clip(z,-1,1)).mean(),np.abs(np.clip(s1*z,-1,1)).mean()))
    print('s1=%.2f mean|a1| orig->scaled:'%s1, ' | '.join(out))
```