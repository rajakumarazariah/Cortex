# harness-chat Evaluation Results

Generated: 2026-12-02 17:03:18 UTC

## Provider: `groq`

| Task | Type | Pass | Steps | Latency (ms) | Stop Reason | Failover | Busy |
| --- | --- | :---: | :---: | ---: | --- | :---: | :---: |
| `simple_1` | simple | PASS | 1 | 1331 | done | no | 0 |
| `simple_2` | simple | PASS | 1 | 371 | done | no | 0 |
| `simple_3` | simple | PASS | 1 | 509 | done | no | 0 |
| `simple_4` | simple | PASS | 1 | 569 | done | no | 0 |
| `tools_1` | tools | FAIL | 3 | 12272 | done | no | 0 |
| `tools_2` | tools | FAIL | 3 | 2371 | done | no | 0 |
| `tools_3` | tools | PASS | 3 | 12481 | done | no | 1 |
| `tools_4` | tools | PASS | 3 | 2284 | done | no | 0 |
| `tools_5` | tools | PASS | 3 | 12826 | done | no | 1 |
| `hard_1` | hard | FAIL | 5 | 35250 | done | no | 2 |
| `hard_2` | hard | FAIL | 7 | 42417 | done | no | 2 |
| `hard_3` | hard | FAIL | 8 | 60573 | done | no | 3 |

**Pass rate:** 7/12 (58%) · **Avg latency:** 15271 ms · **Failovers:** 0 · **Busy count:** 9

## Provider: `gemini`

| Task | Type | Pass | Steps | Latency (ms) | Stop Reason | Failover | Busy |
| --- | --- | :---: | :---: | ---: | --- | :---: | :---: |
| `simple_1` | simple | PASS | 1 | 1980 | done | no | 0 |
| `simple_2` | simple | PASS | 1 | 1425 | done | no | 0 |
| `simple_3` | simple | PASS | 1 | 1065 | done | no | 0 |
| `simple_4` | simple | PASS | 1 | 781 | done | no | 0 |
| `tools_1` | tools | PASS | 3 | 5125 | done | no | 0 |
| `tools_2` | tools | PASS | 3 | 4943 | done | no | 1 |
| `tools_3` | tools | PASS | 3 | 5027 | done | no | 0 |
| `tools_4` | tools | PASS | 3 | 5988 | done | no | 1 |
| `tools_5` | tools | PASS | 3 | 4911 | done | no | 0 |
| `hard_1` | hard | FAIL | 8 | 40858 | busy | no | 4 |
| `hard_2` | hard | FAIL | 8 | 39200 | busy | no | 4 |
| `hard_3` | hard | FAIL | 8 | 105175 | error | no | 2 |

**Pass rate:** 9/12 (75%) · **Avg latency:** 18040 ms · **Failovers:** 0 · **Busy count:** 12

## Provider: `auto`

| Task | Type | Pass | Steps | Latency (ms) | Stop Reason | Failover | Busy | Route | Router Accurate |
| --- | --- | :---: | :---: | ---: | --- | :---: | :---: | --- | :---: |
| `simple_1` | simple | PASS | 1 | 3643 | done | no | 0 | simple | yes |
| `simple_2` | simple | PASS | 1 | 971 | done | no | 0 | simple | yes |
| `simple_3` | simple | PASS | 1 | 4014 | done | no | 0 | simple | yes |
| `simple_4` | simple | PASS | 1 | 1356 | done | no | 0 | simple | yes |
| `tools_1` | tools | PASS | 3 | 30647 | done | no | 0 | tools | yes |
| `tools_2` | tools | PASS | 3 | 21039 | done | no | 0 | tools | yes |
| `tools_3` | tools | PASS | 3 | 14024 | done | no | 0 | tools | yes |
| `tools_4` | tools | PASS | 3 | 31203 | done | no | 0 | tools | yes |
| `tools_5` | tools | PASS | 3 | 21425 | done | no | 0 | tools | yes |
| `hard_1` | hard | FAIL | 0 | 90792 | error | no | 0 | n/a | no |
| `hard_2` | hard | FAIL | 0 | 90016 | error | no | 0 | n/a | no |
| `hard_3` | hard | FAIL | 0 | 90011 | error | no | 0 | n/a | no |

**Pass rate:** 9/12 (75%) · **Avg latency:** 33262 ms · **Failovers:** 0 · **Busy count:** 0 · **Router accuracy:** 9/12 (75%)
