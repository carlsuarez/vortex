Decode-rate estimate: tokens/s = weights/cycle x 800 MHz / 15.19 M weights per token (8 cores; a GEMV sweep standing in for the model's matmuls).

| width | engine | 64 B/c | 6.4 B/c | 3.2 B/c | 1.6 B/c | 0.8 B/c | 0.4 B/c |
|---|---|---|---|---|---|---|---|
| 8-bit (q8_0, 8.5 b/w) | scalar | 125 | 110 | 87 | 50 | 25 | 13 |
| 8-bit (q8_0, 8.5 b/w) | tcu | 56 | 55 | 52 | 41 | 25 | 13 |
| 4-bit (q4_0 / iq4_nl / mxfp4, 4.25-4.5 b/w) | scalar | 100 | 96 | 89 | 71 | 45 | 24 |
| 4-bit (q4_0 / iq4_nl / mxfp4, 4.25-4.5 b/w) | tcu | 49 | 49 | 48 | 44 | 35 | 22 |
| 4-bit (q4_0 / iq4_nl / mxfp4, 4.25-4.5 b/w) | dcmp | 210 | 187 | 149 | 92 | 52 | 26 |
| 3-bit (q3_k, 3.44 b/w) | scalar | 51 | 51 | 49 | 46 | 40 | 27 |
| 3-bit (q3_k, 3.44 b/w) | tcu | 39 | 38 | 37 | 35 | 29 | 19 |
| 3-bit (q3_k, 3.44 b/w) | dcmp | 222 | 187 | 151 | 89 | 48 | 25 |

Speedup of the dcmp engine over the best software engine (scalar or tcu) of the same width:

| width | 64 B/c | 6.4 B/c | 3.2 B/c | 1.6 B/c | 0.8 B/c | 0.4 B/c |
|---|---|---|---|---|---|---|
| 8-bit (q8_0, 8.5 b/w) | - | - | - | - | - | - |
| 4-bit (q4_0 / iq4_nl / mxfp4, 4.25-4.5 b/w) | 2.10x | 1.95x | 1.68x | 1.28x | 1.17x | 1.07x |
| 3-bit (q3_k, 3.44 b/w) | 4.31x | 3.70x | 3.09x | 1.92x | 1.20x | 0.91x |
