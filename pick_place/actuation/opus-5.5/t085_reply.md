HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed, and the policy, which reads its low joint_vel as "arriving", closes the gripper too early and above or off the carton, toppling it or pinching weakly.

The XS entries are not the (count-dict, median) tuples I assumed, so the table code failed. I'll print the type and a short representation of one entry, plus a compact dump of all entries, and read the stored comparison from that. No new conclusions yet; this is bookkeeping to recover previous results without re-running probes.

```python
k0 = list(XS.keys())[0]; v0 = XS[k0]
print(type(v0), (len(v0) if hasattr(v0, '__len__') else ''))
print(repr(v0)[:600])
for k, v in XS.items():
    print(k, repr(v)[:160])
```