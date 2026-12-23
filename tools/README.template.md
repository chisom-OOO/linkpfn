<p align="center"><a href="https://chisom-ooo.github.io/linkpfn/"><img src="assets/demo.gif" width="100%" alt="You draw links between six assets. The network finds them from prices alone, next to the standard tests."></a></p>

# LinkPFN

**Which prices lead, and which get pulled back? A small network that learned the answer from two million simulated markets.**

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

## On real prices, only half of it holds up

We tested it on one-minute crypto prices from mid-2018 to 2021. There is no answer sheet for a real market, so every method was marked on what happened next. (One early look at this period helped shape the simulator, so treat it as a fair test, not a perfect one.)

<img src="assets/crypto.png" width="52%" alt="Lead-lag: ahead of two regressions, level with Granger. Pull-back: behind a single regression.">

- **Lead-lag carries over.** It beats two regression tests and is level with a pairwise Granger test (AUC @ELL@ against @EG@). Its links also forecast the next 1,000 minutes better than keeping every statistically significant one, though a tuned lasso does better still.
- **Pull-back does not.** Of the pull-backs it called over 80% likely, @EPBhold@% kept working. **Don't trade its pull-back probabilities on crypto.**

## Use it

```
pip install git+https://github.com/chisom-OOO/linkpfn
```

```python
from linkpfn import detect

for link in detect(prices):          # one row per tick, one column per asset, 150 to 2,000 rows
    print(link)

# Link(source='BTC', target='LTC', kind='lead-lag', lag=1, probability=0.97)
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

- **Your market is unlike the simulator.** The probabilities are only as good as that match. Check them on your own history first.
- **Followers take longer than three ticks.** It only looks at lags of one to three.
- **Strong one-tick links** are occasionally reported at two ticks as well.
- **We set pass marks before training, and it missed three of the five.** On our first, simpler simulator it finds @KLL@% of lead-lag links against @KLLb@% for a joint regression, short of the 5-point lead we asked for. Details are in the paper.
- **A link is not a profit.** Nothing here includes trading costs.

## Reproduce it

```
pip install ".[research]"
python tools/train.py 90 --out mine.pt   # about 90 minutes on two CPU cores
python tools/evaluate_sim.py             # the simulated benchmark
python tools/kill_test.py                # the pass marks we set first
python tools/real_crypto.py PATH/fromBitFinex exam
python tools/real_crypto.py binance 2025-01:2026-11     # the same exam on fresh prices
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
