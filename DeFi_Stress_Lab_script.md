# DeFi Stress Lab — six-minute speaking script

Target: 5:45 including demo, leaving 15 seconds. Rehearse with a timer; preload the application and keep a screenshot backup. Slides 7–8 are backup only.

## Slide 1 — 0:00–0:45

Imagine you and a friend put 100 ETH and 300,000 dollars of USDC into an automated market maker, or AMM. Every time someone swaps, you earn a fee. Sounds great, right? Now imagine ETH suddenly crashes by 30 percent. Your pool’s price is briefly out of date, so arbitrageurs can trade against it and capture value. One idea is to raise fees during the crash. But ordinary traders might go somewhere cheaper. So our question is simple: can we protect liquidity providers without driving traders away? That is why we built DeFi Stress Lab.

## Slide 2 — 0:45–1:35

To test this, we built a miniature crypto market in Python. First, an outside market price moves through different scenarios, from calm conditions to a crash. Second, we simulate two types of traders: ordinary users who want to swap, and arbitrageurs who respond to price differences. Ordinary users are less likely to trade when fees rise. Finally, our AMM updates its reserves and records what happens to the pool. We compare five fee rules, including a fixed 0.3 percent fee and rules that respond to market stress. Each rule sees the same prices and potential customers, so the comparison is fair. Altogether we ran more than 25,000 strategy evaluations, not 25,000 independent markets.

## Slide 3 — 1:35–2:25

Here is what happened in our flash-crash experiment. We compared two ways of raising fees. The first keeps fees high as long as the price is far from where it started. The second raises fees while prices are moving sharply, then lets fees come back down as the market calms. Compared with fixed fees, the first adds about seven thousand dollars to the pool’s final value. The second adds about sixty-five hundred, almost as much. But look at the bars: the second keeps 78 percent of normal trading volume, compared with 67 percent for the first. So the timing of higher fees matters, not just the fee itself. And these are improvements relative to fixed fees, not profits from the crash.

## Slide 4 — 2:25–3:15

But what happens if users really dislike high fees? This is our favorite result. On the horizontal axis, traders become more and more likely to leave when fees increase. On the vertical axis, we measure extra pool value compared with a fixed fee. Above the dashed line, adaptive fees help. Below it, they hurt. Both strategies start out doing very well when traders do not care about fees, but eventually cross into negative territory. At our highest tested sensitivity, even volatility pricing leaves the pool about ten thousand dollars worse off. Why? The pool loses too much ordinary trading activity. So the answer is not simply to raise fees whenever the market is risky.

## Slide 5 — 3:15–4:25

So we designed a more moderate adaptive fee rule. Think of it as a speed limit: we want the pool to earn more and suffer smaller losses, but we also want traders to stay and prices to remain close to the outside market. We tested twenty combinations of how strongly fees react to volatility and low liquidity. We required at least 80 percent of baseline trading volume and average price tracking error no greater than 0.6 percent. Then we froze the chosen parameters and tested them on fresh random seeds. The result is a 2.06 percentage-point improvement in performance relative to holding the assets, compared with fixed fees. We retained 80.80 percent of trading volume, and tracking error was about 0.48 percent. These targets are met on average across our designed stress mixture; shallow pools can still violate them. This is a simulation result, not a guarantee about real markets.

## Slide 6 — 4:25–5:45 (including demo)

Let me show you what this looks like in our application. [Switch to the preloaded live simulator.] Here we have a flash crash with half the usual liquidity. Watch the fee rise when the market becomes stressful, and then compare the pool value and how much trading activity remains under different rules. [Point to the fee chart and the volume comparison; do not change multiple controls.] The point of the tool is that we can explore these trade-offs rather than assume one fee works everywhere. [Return to slide.] Our main takeaway is that better fees are not simply higher fees. We need to balance protection for liquidity providers with a market that traders actually want to use. Our next step would be calibrating the model with real trading data. Thank you!

## Data and interpretation

Figures use results/core/paired_comparisons.csv, results/sensitivity/paired_comparisons.csv, and results/optimization/evaluation_summary.csv from results.zip. The scenarios and trader demand are synthetic. The evaluation has 100 distinct seed pairs reused across six configurations. The 80% volume and 0.6% tracking limits are aggregate design targets. No claim of real-world profitability or regime-specific guarantees.
