# Build your first AI chip, free

Seven days, one small build a day. Days 1 to 6 build the parts, and Day 7 puts them together into a real, tiny accelerator. Everything runs in your browser with Google Colab, so there is nothing to install. You only need a Google account.

| Day | You build | You see |
| --- | --- | --- |
| Start | [Choose your workload](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/workload.ipynb) | Is it the math or the memory that slows you down? |
| 1 | [A MAC](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day1_mac.ipynb) | Multiply, add, repeat |
| 2 | [A dot product](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day2_dot_product.ipynb) | Four multiplies at once |
| 3 | [A golden model](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day3_golden_model.ipynb) | Python finds a bug hidden in the chip |
| 4 | [A faster chip](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day4_timing.ipynb) | One extra register shortens the longest path |
| 5 | [A better memory](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day5_memory.ipynb) | Same multipliers, 4× fewer ticks |
| 6 | [A chip layout](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day6_layout.ipynb) | Your code as real chip shapes |
| 7 | [An AI accelerator](https://colab.research.google.com/github/ninja3011/raijin/blob/main/learn/day7_accelerator.ipynb) | Your chip recognises the shapes you draw |

**How to use a page:** open the day's link and press ▶ on each box, from top to bottom. Colab warns that the notebook came from GitHub; choose "Run anyway". Then try **Your turn** at the bottom. The answer is hidden under it.

These are small teaching versions. The full accelerator they lead up to, Raijin, is in [`rtl/`](../rtl).
