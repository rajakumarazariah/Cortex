# harness-chat Evaluation Results

Generated: 2026-12-03 05:24:18 UTC

## Provider: `groq`

| Task | Type | Pass | Steps | Latency (ms) | Stop Reason | Failover | Busy |
| --- | --- | :---: | :---: | ---: | --- | :---: | :---: |
| `simple_1` | simple | PASS | 1 | 1757 | done | no | 0 |
| `simple_2` | simple | PASS | 1 | 494 | done | no | 0 |
| `simple_3` | simple | PASS | 1 | 475 | done | no | 0 |
| `simple_4` | simple | PASS | 1 | 606 | done | no | 0 |
| `tools_1` | tools | PASS | 3 | 2210 | done | no | 0 |
| `tools_2` | tools | PASS | 3 | 2043 | done | no | 0 |
| `tools_3` | tools | PASS | 3 | 2583 | done | no | 1 |
| `tools_4` | tools | PASS | 3 | 1957 | done | no | 0 |
| `tools_5` | tools | PASS | 3 | 2602 | done | no | 0 |
| `hard_1` | hard | PASS | 3 | 5559 | done | no | 1 |
| `hard_2` | hard | PASS | 4 | 3522 | done | no | 0 |
| `hard_3` | hard | PASS | 3 | 6503 | done | no | 1 |

**Pass rate:** 12/12 (100%) · **Avg latency:** 2526 ms · **Failovers:** 0 · **Busy count:** 3

## Provider: `gemini`

| Task | Type | Pass | Steps | Latency (ms) | Stop Reason | Failover | Busy |
| --- | --- | :---: | :---: | ---: | --- | :---: | :---: |
| `simple_1` | simple | PASS | 1 | 1559 | done | no | 0 |
| `simple_2` | simple | PASS | 1 | 510 | done | no | 0 |
| `simple_3` | simple | PASS | 1 | 447 | done | no | 0 |
| `simple_4` | simple | PASS | 1 | 425 | done | no | 0 |
| `tools_1` | tools | PASS | 3 | 1713 | done | no | 0 |
| `tools_2` | tools | PASS | 3 | 1911 | done | no | 0 |
| `tools_3` | tools | PASS | 3 | 2336 | done | no | 1 |
| `tools_4` | tools | PASS | 3 | 1991 | done | no | 0 |
| `tools_5` | tools | PASS | 3 | 2450 | done | no | 0 |
| `hard_1` | hard | PASS | 4 | 5824 | done | no | 1 |
| `hard_2` | hard | PASS | 3 | 2773 | done | no | 0 |
| `hard_3` | hard | PASS | 3 | 2057 | done | no | 0 |

**Pass rate:** 12/12 (100%) · **Avg latency:** 2000 ms · **Failovers:** 0 · **Busy count:** 2

## Provider: `auto`

| Task | Type | Pass | Steps | Latency (ms) | Stop Reason | Failover | Busy | Route | Router Accurate |
| --- | --- | :---: | :---: | ---: | --- | :---: | :---: | --- | :---: |
| `simple_1` | simple | PASS | 1 | 2688 | done | no | 0 | simple | yes |
| `simple_2` | simple | PASS | 1 | 1007 | done | no | 0 | simple | yes |
| `simple_3` | simple | PASS | 1 | 727 | done | no | 0 | simple | yes |
| `simple_4` | simple | PASS | 1 | 736 | done | no | 0 | simple | yes |
| `tools_1` | tools | PASS | 2 | 1826 | done | yes | 0 | tools | yes |
| `tools_2` | tools | PASS | 3 | 1840 | done | yes | 0 | tools | yes |
| `tools_3` | tools | PASS | 3 | 3513 | done | no | 1 | tools | yes |
| `tools_4` | tools | PASS | 3 | 4234 | done | no | 0 | tools | yes |
| `tools_5` | tools | PASS | 3 | 3779 | done | no | 0 | tools | yes |
| `hard_1` | hard | PASS | 4 | 6346 | done | yes | 0 | hard | yes |
| `hard_2` | hard | PASS | 4 | 3571 | done | yes | 0 | hard | yes |
| `hard_3` | hard | PASS | 3 | 3010 | done | yes | 0 | hard | yes |

**Pass rate:** 12/12 (100%) · **Avg latency:** 2773 ms · **Failovers:** 5 · **Busy count:** 1 · **Router accuracy:** 12/12 (100%)
