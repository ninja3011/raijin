# Build your first AI chip, free

Seven days, one small step a day. Day 1 picks the workload, Days 2 to 6 build the skills, and Day 7 puts them together into a real, tiny accelerator. Everything runs in your browser with Google Colab, so there is nothing to install. You only need a Google account.

| Day | You build | You see |
| --- | --- | --- |
| 1 | [Choose your workload](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/workload.ipynb) | Is it the math or the memory that slows you down? |
| 2 | [A MAC](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day2_mac.ipynb) | Multiply, add, repeat |
| 3 | [A dot product](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day3_dot_product.ipynb) | Two ways to arrange the same math |
| 4 | [A golden model](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day4_golden_model.ipynb) | Python finds a bug hidden in the chip |
| 5 | [A faster chip](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day5_timing.ipynb) | One extra register shortens the longest path |
| 6 | [A better memory](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day6_memory.ipynb) | Same multipliers, 4× fewer ticks |
| 7 | [An AI accelerator](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day7_accelerator.ipynb) | Your chip recognises the shapes you draw, then becomes a layout |
| Bonus | [A MAC layout](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/bonus_layout.ipynb) | A quicker way to see your code as real chip shapes |

**How to use a page:** open the day's link and press ▶ on each box, from top to bottom. Colab warns that the notebook came from GitHub; choose "Run anyway". Then try **Your turn** at the bottom. The answer is hidden under it.

These are small teaching versions. The full accelerator they lead up to, Raijin, is in [`rtl/`](../rtl).
