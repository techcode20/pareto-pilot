# ParetoPilot export: invoice_extraction

Selected pipeline (cascade): `qwen3-0.6b-q4-t02|1|0|terse|1` -> `gemma-strict-t02|4|0|strict|0` when min token logprob < -0.2
Baseline (naive default): `gemma3-1b-t02|0|0|base|0`

Held-out test set (30 examples, never used during search):

| pipeline | accuracy (95% CI) | mean latency |
|---|---|---|
| baseline | 60% (42%-75%) | 6.13s |
| exported | 73% (56%-86%) | 26.74s |

Latency change vs baseline: -336% (accuracy +13%).
Cascade escalated 23% of test examples.

## Offline audit
- Endpoints contacted: http://localhost:11434/api/chat
- Non-local connection attempts blocked: 0

## Caveats
- With only 30 test examples the confidence interval is wide; differences of a few points are not significant.
- The audit is a process-level guard (Python sockets and DNS), not an operating-system firewall.
- Latency excludes model load time and was measured on this machine only.

## Use
```
python pipeline.py "your input text"
```
