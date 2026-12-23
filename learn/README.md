# Build your first AI chip, free

Seven days, one chip, one new piece a day. By the end you have a tiny AI accelerator that looks at a 3×3 picture and names the shape. Everything runs in your browser with Google Colab, so there is nothing to install. You only need a Google account.

| Day | You add | What works |
| --- | --- | --- |
| 1 | [Choose your workload](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/workload.ipynb) | Memory, not math, is what slows you down |
| 2 | [One MAC](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day2_mac.ipynb) | It scores one shape |
| 3 | [Four MACs](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day3_four_macs.ipynb) | It scores four shapes at once |
| 4 | [Memory](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day4_memory.ipynb) | The weights stay on the chip |
| 5 | [A controller](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day5_controller.ipynb) | Say start, and it names the shape you drew |
| 6 | [A golden model](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day6_golden_model.ipynb) | Python finds the hidden bug |
| 7 | [RTL to GDS](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day7_layout.ipynb) | Your code as a real chip layout |
| Bonus | [Pipelining](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/bonus_timing.ipynb) | One extra register shortens the longest path |
| Bonus | [A MAC layout](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/bonus_layout.ipynb) | A quicker layout, in a few minutes |

Each day includes the code from the days before, so you can start anywhere.

**How to use a page:** open the day's link and press ▶ on each box, from top to bottom. Colab warns that the notebook came from GitHub; choose "Run anyway". Then try **Your turn** at the bottom. The answer is hidden under it.

These are small teaching versions. The full accelerator they lead up to, Raijin, is in [`rtl/`](../rtl).
