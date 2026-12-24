<p align="center"><a href="https://chisom-ooo.github.io/linkpfn/"><img src="assets/demo.gif" width="100%" alt="You draw links between six assets. The network finds them from prices alone, next to the standard tests."></a></p>

# LinkPFN

**Can a network learn which prices lead, and which get pulled back, from two million simulated markets? In simulation, yes. On real prices, not well enough.**

[Live demo](https://chisom-ooo.github.io/linkpfn/) &nbsp; [Paper (PDF)](paper/linkpfn.pdf) &nbsp; ![tests](https://github.com/chisom-OOO/linkpfn/actions/workflows/test.yml/badge.svg)

Give it a window of prices for 3 to 12 assets. It returns a probability for every possible link of two kinds:

- **lead-lag**: B copies A's moves one, two or three ticks later
- **pull-back**: B drifts away from A, then gets pulled back (cointegration)

The usual way is to run a regression or a hypothesis test for every pair. LinkPFN looks at all of them together, in @Ms@ ms.

| Real links found when 5% of false ones slip through | LinkPFN | Best of three standard tests |
|---|---:|---:|
| Lead-lag | **@LL@%** | @LLb@% |
| Pull-back | **@PB@%** | @PBb@% |
| False links claimed in a market with none | **@Null@** | @NullV@ |

Held-out simulated markets, six assets, 1,000 ticks. When it says 80%, about 80% are real.

<img src="assets/simulated.png" width="100%" alt="LinkPFN finds more links than the best standard test at every window length, and its probabilities match how often links are real.">

## On real prices, a one-line rule beats it

There is no answer sheet for a real market, so every method reads 1,000 minutes of crypto prices and is marked on what the next 20,000 minutes show. Scores below are AUC for one-minute lead-lag links, where 0.5 is guessing.

| | 2018 to 2021 | 2025 to 2026 |
|---|---:|---:|
| Rule: the coin whose price moves less often follows | @ORule@ | **@NRule@** |
| Granger test | @OGr@ | @NGr@ |
| All tests and the rule, fitted together | @OFit@ | @NFit@ |
| LinkPFN, simulator only (the released weights) | @OSim@ | @NSim@ |
| Same network, real prices only | **@OCtl@** | @NCtl@ |
| Same network, simulator then real prices | **@ONet@** | @NNet@ |

<img src="assets/real.png" width="50%" alt="Trained on both, LinkPFN beats every test in 2018 to 2021 but falls behind the one-line rule and the fitted tests in 2025 to 2026.">

- **Simulation alone doesn't carry over.** The released network trails Granger in both periods, and its pull-back links don't hold up: @OPSim@% to @NPSim@% of those it called over 80% likely kept working.
- **Training on older real prices looked like the fix.** It beat every test in 2018 to 2021. By 2025 the lead was gone.
- **The simulator still helped.** When the market changed, the network that had started in simulation kept more of its skill than one trained on real prices alone (@NNet@ against @NCtl@).

If you test for lead-lag links on short-interval prices, try the one-line rule first. **Don't trade on this network's output.**

## In progress: trading activity

The simulator above draws "how often a price moves" at random, so it says nothing about who follows. Real markets disagree: small, quiet coins follow big, busy ones. A new simulator, [`sim_activity.py`](linkpfn/sim_activity.py), gives every asset a size that drives how much it trades, how often it updates and who it follows. The network now also reads how much each coin trades.

| One-minute links, July 2018 to March 2021 | AUC |
|---|---:|
| Rule: the one that moves less often follows | 0.721 |
| Rule: the one that trades less follows | 0.792 |
| Old simulator, no real prices | 0.648 |
| New simulator, no real prices | 0.782 |
| Best simple model fitted on the same clues | 0.845 |
| New simulator, then real prices before July 2018 | **0.856** |

This is a practice exam, because these years were looked at while building it. The real one is Binance, 2022 and 2023, which nothing here has seen. The three pass marks are written at the top of [`tools/activity.py`](tools/activity.py), and were committed before it was run:

```
python tools/activity.py exam 2022-01:2023-12
```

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
3. **Weigh it together.** A network with @Params@ parameters reads all the evidence at once, so a strong link can explain away the weak ones around it.

It extends the idea behind [TempoPFN](https://arxiv.org/abs/2510.25502), which learns to forecast single series from simulated data and names several series at once as its next step.

## Compared with

| Same simulated markets, lead-lag links only | AUC | LinkPFN |
|---|---:|---:|
| [PCMCI](https://github.com/jakobrunge/tigramite) with partial correlation | @PC@ | **@PCo@** |
| [Causal Pretraining](https://github.com/Gideon-Stein/CausalPretraining), best of its five released networks | @CP@ | **@CPo@** |

Causal Pretraining was not trained on prices, so this shows how far a general model gets on market data. It says nothing about the method on its own ground.

## When not to trust it

- **On real prices.** See above. The probabilities are only right for markets like the simulator.
- **When followers take longer than three ticks.** It only looks at lags of one to three.
- **When you need a profit.** Nothing here includes trading costs.

We set pass marks before testing. On our first, simpler simulator it missed three of five: it finds @KLL@% of lead-lag links against @KLLb@% for a joint regression, short of the 5-point lead we asked for. It also missed the mark we set for 2025 to 2026. The paper has the details.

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
