<p align="center"><a href="https://chisom-ooo.github.io/linkpfn/"><img src="assets/demo.gif" width="100%" alt="You draw links between six assets. The network finds them from prices alone, next to the standard tests."></a></p>

# LinkPFN

**Can a network learn which prices lead, and which get pulled back, from two million simulated markets? In simulation, yes. On real prices, not well enough.**

[Live demo](https://chisom-ooo.github.io/linkpfn/) &nbsp; [Paper (PDF)](paper/linkpfn.pdf) &nbsp; ![tests](https://github.com/chisom-OOO/linkpfn/actions/workflows/test.yml/badge.svg)

Give it a window of prices for 3 to 12 assets. It returns a probability for every possible link of two kinds:

- **lead-lag**: B copies A's moves one, two or three ticks later
- **pull-back**: B drifts away from A, then gets pulled back (cointegration)

The usual way is to run a regression or a hypothesis test for every pair. LinkPFN looks at all of them together, in 4.6 ms.

| Real links found when 5% of false ones slip through | LinkPFN | Best of three standard tests |
|---|---:|---:|
| Lead-lag | **56%** | 28% |
| Pull-back | **67%** | 39% |
| False links claimed in a market with none | **0.4** | 2.4 |

Held-out simulated markets, six assets, 1,000 ticks. When it says 80%, about 80% are real.

<img src="assets/simulated.png" width="100%" alt="LinkPFN finds more links than the best standard test at every window length, and its probabilities match how often links are real.">

## On real prices, a one-line rule beats it

There is no answer sheet for a real market, so every method reads 1,000 minutes of crypto prices and is marked on what the next 20,000 minutes show. Scores below are AUC for one-minute lead-lag links, where 0.5 is guessing.

| | 2018 to 2021 | 2025 to 2026 |
|---|---:|---:|
| Rule: the coin whose price moves less often follows | 0.720 | **0.816** |
| Granger test | 0.723 | 0.766 |
| All tests and the rule, fitted together | 0.767 | 0.797 |
| LinkPFN, simulator only (the released weights) | 0.651 | 0.656 |
| Same network, real prices only | **0.814** | 0.662 |
| Same network, simulator then real prices | **0.812** | 0.752 |

<img src="assets/real.png" width="50%" alt="Trained on both, LinkPFN beats every test in 2018 to 2021 but falls behind the one-line rule and the fitted tests in 2025 to 2026.">

- **Simulation alone doesn't carry over.** The released network trails Granger in both periods, and its pull-back links don't hold up: 3% to 5% of those it called over 80% likely kept working.
- **Training on older real prices looked like the fix.** It beat every test in 2018 to 2021. By 2025 the lead was gone.
- **The simulator still helped.** When the market changed, the network that had started in simulation kept more of its skill than one trained on real prices alone (0.752 against 0.662).

If you test for lead-lag links on short-interval prices, try the one-line rule first. **Don't trade on this network's output.**

## Reading trading activity didn't fix it

Small, quiet coins tend to follow big, busy ones, and the simulator above ignores that. So we built a second one, [`sim_activity.py`](linkpfn/sim_activity.py), where an asset's size drives how much it trades, how often it updates and who it follows. The network was also given how much each coin trades. Then we wrote down three pass marks and ran it once on 2022 and 2023, two years nothing here had seen.

| One-minute links, AUC | 2018 to 2021 (practice) | 2022 to 2023 (exam) |
|---|---:|---:|
| Rule: the one that moves less often follows | 0.721 | **0.840** |
| Rule: the one that trades less follows | 0.792 | 0.743 |
| Granger test | 0.722 | 0.778 |
| Best simple model fitted on the same clues | 0.845 | 0.757 |
| Network, prices only | 0.826 | 0.797 |
| Network, prices and trading activity | **0.856** | 0.796 |

It passed all three marks in practice and missed two of three in the exam. The one-line rule beat it by 0.044 (95% range 0.025 to 0.058), and trading activity added nothing. The network did beat the simple models that saw the same clues, by at least 0.039. The released weights are unchanged. The full printout is in [`results/activity_2022_2023.log`](results/activity_2022_2023.log).

Which coin follows does depend on size and activity, but how it depends changed between the two periods. The one-line rule has now won both periods after March 2021.

## Use it

```
pip install git+https://github.com/chisom-OOO/linkpfn
```

```python
from linkpfn import detect

for link in detect(prices):          # one row per tick, one column per asset, 150 to 2,000 rows
    print(link)

# for example: Link(source='A', target='B', kind='lead-lag', lag=2, probability=0.93)
```

`probabilities(prices)` returns the full table: target, source, then lead-lag at 1, 2 and 3 ticks and pull-back.

## How it works

1. **Simulate.** [`sim.py`](linkpfn/sim.py) makes markets where every link is known: scattered links, one leader that most assets follow, slow assets catching up, pairs, baskets. Links switch on and off. Prices bounce between bid and ask, sit on a tick grid and sometimes go stale.
2. **Gather evidence.** For every possible link, [`model.py`](linkpfn/model.py) computes the tests people already use, on raw returns and on returns with jumps and volatility bursts toned down, over the whole window and eight pieces of it.
3. **Weigh it together.** A network with 109,825 parameters reads all the evidence at once, so a strong link can explain away the weak ones around it.

It extends the idea behind [TempoPFN](https://arxiv.org/abs/2510.25502), which learns to forecast single series from simulated data and names several series at once as its next step.

## Compared with

| Same simulated markets, lead-lag links only | AUC | LinkPFN |
|---|---:|---:|
| [PCMCI](https://github.com/jakobrunge/tigramite) with partial correlation | 0.72 | **0.88** |
| [Causal Pretraining](https://github.com/Gideon-Stein/CausalPretraining), best of its five released networks | 0.63 | **0.83** |

Causal Pretraining was not trained on prices, so this shows how far a general model gets on market data. It says nothing about the method on its own ground.

## When not to trust it

- **On real prices.** See above. The probabilities are only right for markets like the simulator.
- **When followers take longer than three ticks.** It only looks at lags of one to three.
- **When you need a profit.** Nothing here includes trading costs.

We set pass marks before testing. On our first, simpler simulator it missed three of five: it finds 73% of lead-lag links against 72% for a joint regression, short of the 5-point lead we asked for. It also missed the marks we set for 2022 to 2023 and for 2025 to 2026. The paper has the details.

## Reproduce it

```
pip install ".[research]"
python tools/train.py 90 --out mine.pt   # about 90 minutes on two CPU cores
python tools/evaluate_sim.py             # the simulated benchmark
python tools/kill_test.py                # the pass marks we set first
python tools/train_real.py PATH/fromBitFinex            # the two networks trained on real prices
python tools/real_crypto.py PATH/fromBitFinex exam      # 2018 to 2021
python tools/real_crypto.py binance 2025-01:2026-11     # 2025 to 2026, downloads the prices
```

The Bitfinex files come from [this repository](https://github.com/Vitaly007/Bitfinex-historical-data-AND-CryptoCompare-historical-data) and are not copied here. The released weights were trained in two sittings, the first on a slightly earlier simulator. Every number above is read from [`results/`](results) by `tools/collect.py`.

## Cite

```bibtex
@software{obidimalor2026linkpfn,
  author = {Obidimalor, Chisom},
  title  = {LinkPFN: finding linked prices with a network trained on simulated markets},
  year   = {2026},
  url    = {https://github.com/chisom-OOO/linkpfn}
}
```

MIT licence.
