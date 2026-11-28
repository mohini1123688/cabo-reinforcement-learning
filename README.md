# Cabo AI: Building Agents for a Hidden-Information Card Game

Cabo is a hidden-information card game popular among college students, where players rely on memory, risk assessment, and timing to finish with the lowest hand. I built a Python implementation of Cabo with full event logging, then used **15,000+ simulated games** to build and evaluate increasingly strong AI opponents. The long-term goal: a reinforcement learning agent that's a genuinely worthy opponent.

**Questions this project studies:** How much does a lucky hand matter? When does calling Cabo early pay off? How much does hidden information cost a player? Does turn order matter?

## Results so far

| Agent | Opponents | Games | Win rate |
|---|---|---|---|
| Random (baseline) | 3 Random | 1,000 | ~25% (as expected for 4 equal players) |
| Rule-based heuristic | 3 Random | 1,000 | **~65%** |
| Random-search tuned heuristic | 3 Heuristic | 1,000 | 24.1% (seats randomized) |

![Heuristic vs. random win distribution](image.png)

### Key finding: seat position is a major confounder

My first tuned agent appeared to win **37.8%** of games against three heuristic players, a big improvement over the 25% baseline. But it always sat in the first seat. After randomizing seats, its win rate dropped to **24.1%**, essentially the same as the untuned heuristic.

Breaking results down by seat showed a strong turn-order effect:

| Seat | Win rate | Games |
|---|---|---|
| 1st | 37.9% | 232 |
| 2nd | 26.5% | 275 |
| 3rd | 18.5% | 238 |
| 4th | 14.1% | 255 |

**Takeaway:** Among evenly matched heuristic agents, playing first nearly triples your win rate compared to playing last. The apparent gains from tuning came from seat position, not better strategy. I also tried seat-specific parameter sets, which made no measurable difference. All evaluations now randomize seats.

### Lessons on evaluation
- **Small samples mislead.** The random search scored each of 500 configurations on only 20 games, so the "best" 50% win rate was largely noise (picking the max of many noisy estimates overstates performance). Validating the winner on 1,000 games gave the real number.
- **Control for confounders before crediting a strategy.** Seat order mattered more than any parameter I tuned.

## Agents
1. **Random:** calls Cabo 20% of the time, discards every drawn card, never uses power cards.
2. **Rule-based heuristic:** hand-designed strategy for swapping, power cards, and when to call Cabo.
3. **Tuned heuristic:** heuristic parameters (swap margin, memory of seen cards, Cabo-calling thresholds) optimized with random search over 500 configurations.
4. **Reinforcement learning (next):** Because Cabo has hidden information, I'm practicing DQN on CartPole and Atari before implementing a PPO-based agent for Cabo.

## Methodology notes
- Every game is logged event-by-event to JSONL (draws, swaps, reveals, Cabo calls, winners) and analyzed with pandas.
- Automated agents react instantly, so simultaneous-reaction ties are broken randomly.
- Random-search configurations were compared on identically seeded games for fair comparison.

## Repo structure
```
backend/    Game engine, agents, and game logs (JSONL)
frontend/   Playable interface (human vs. AI)
analysis/   Jupyter notebooks: baseline, heuristic, random search, RL
```

## Tech stack
Python · pandas · Matplotlib · Jupyter

## Status
Random, rule-based, and tuned heuristic agents complete. **Next:** PPO reinforcement learning agent, trained and evaluated with randomized seats.
