# Held-out evaluation

Protocol: 10 sentences never used in any fitness call, scored against 3 reference recordings never used in any fitness call.

- oracle best stock voice (`hf_beta`): **0.5975**
- honest FIT-side pick (`zm_yunxia`): **0.5789**
- reference self-similarity ceiling: **0.8592**

| candidate | held-out sim | all clips | gain vs oracle | P(better) | ph/s | self-cons | gates |
|---|---|---|---|---|---|---|---|
| stage2 | **0.6791** | 0.6792 | +0.0816 | 1.00 | 15.3 | 0.906 | PASS |
| stage1 | **0.6131** | 0.5988 | +0.0155 | 0.98 | 15.5 | 0.900 | PASS |
| stock:hf_beta | **0.5964** | 0.5655 | -0.0011 | 0.07 | 15.6 | 0.894 | PASS |
| stock:zm_yunxia | **0.5796** | 0.5779 | -0.0180 | 0.02 | 15.2 | 0.887 | PASS |
| stage1_coupled | **0.5662** | 0.5595 | -0.0314 | 0.00 | 14.8 | 0.886 | PASS |

Bootstrap over sentences, 4000 resamples; P(better) is the probability the candidate beats the oracle baseline on a fresh sentence draw.
