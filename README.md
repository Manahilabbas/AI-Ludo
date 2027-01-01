# AI Ludo 🎲

A four-player Ludo game in Python where the computer players choose their moves with a utility-based agent instead of at random. A Bayesian network estimates each player's chance of winning live during the game, and a Q-learning module records what it learns from AI moves across sessions.

Built with Pygame for our Artificial Intelligence Lab course.

## Screenshots

| Mode selection | Start of game |
|:---:|:---:|
| ![Mode selection screen](screenshots/select_mode.png) | ![Board at the start of a game](screenshots/2.png) |
| **Mid-game with win probabilities** | **Late game with rankings** |
| ![Mid-game board](screenshots/5.png) | ![Late-game board](screenshots/6.png) |

## Features

- Four game modes, from all AI to three humans and one AI
- AI opponents that weigh captures, safe squares, progress and danger
- Live win probability bar for every player
- Q-table that is saved to disk and reloaded the next time you play
- Sound effects, turn indicator, and a final ranking screen

## Getting started

You need Python 3.10 or newer.

```bash
git clone https://github.com/Manahilabbas/AI-Ludo.git
cd AI-Ludo
pip install pygame numpy "pgmpy>=1.0"
mkdir -p asserts/Path
python Ludo.py
```

Run the game from the repository root, because images and sounds are loaded by relative path. The `asserts/Path` folder must exist, since the Q-table is saved there. On Windows Command Prompt, use `mkdir asserts\Path` and ignore the error if the folder already exists.

## How to play

| Mode | Human players | AI players |
|---|---|---|
| 1 - All AI | None | Red, Green, Yellow, Blue |
| 2 - 1 Human + 3 AI | Red | Green, Yellow, Blue |
| 3 - 2 Human + 2 AI | Red, Green | Yellow, Blue |
| 4 - 3 Human + 1 AI | Red, Green, Yellow | Blue |

**Controls:** click the dice in the centre to roll, then click one of your tokens to move it. Press `Esc` to quit.

**Rules**

- A token leaves home only on a 6.
- Rolling a 6 and moving, or capturing an opponent, gives you another turn.
- Landing on an opponent sends their token home, unless the square is one of the 8 safe squares.
- A token needs an exact roll to reach the finish.
- The game ends when three players have brought all four tokens home.

## How the AI works

### 1. Utility-based agent (chooses the moves)

For each legal move, the agent adds up a score and plays the highest one.

| Factor | Score |
|---|---|
| Move captures an opponent | +50 |
| Token is in its winning corridor | +30, plus its current step |
| Token can leave home on a 6 | +20 |
| Move lands on a safe square | +15 |
| Progress along the path | +3 per step already travelled |
| Token is exposed while opponents are on unsafe squares | -5 per opponent token |

On a 6, it follows a fixed priority first: capture if possible, otherwise bring a token out of home.

### 2. Bayesian network (estimates who is winning)

Built with `pgmpy`, using exact inference by variable elimination. Five evidence nodes feed into a single `Win` node:

```text
PiecesInHome ──┐
PiecesOnPath ──┤
PiecesInCorr ──┼──► Win
PiecesWon ─────┤
OppProgress ───┘
```

Each evidence node has three levels (low, mid, high). The results are normalised across the four players and shown in the panel below the board. The probabilities are hand-designed rather than learned from data, and they are for display only, so they do not affect the AI's moves.

### 3. Q-learning (learns from AI moves)

After every AI move, the Q-table is updated using:

```text
Q(s, a) ← Q(s, a) + α [ r + γ · max Q(s', a') − Q(s, a) ]
```

- **State:** the current player and the position of all 16 tokens
- **Action:** which of the four tokens to move
- **Parameters:** α = 0.1, γ = 0.9, ε starts at 1.0 and decays by 0.98 per completed game, down to 0.05

| Event | Reward |
|---|---|
| All four tokens finished | +100 |
| Token reaches the finish | +50 |
| Token is in the winning corridor | +25 |
| Captures an opponent | +20 |
| Lands on a safe square | +10 |
| Leaves home | +5 |
| Moves forward | +1 |
| Board does not change | -50 |

The Q-table policy is a fallback, used only when the utility agent does not return a valid move.

### Turn flow

```text
Roll dice → Find legal moves → Utility agent picks a token → Move and check captures
          → Calculate reward → Update Q-table → Update win probabilities → Next turn
```

## Project structure

```text
AI-Ludo/
├── Ludo.py              # Game logic, AI and interface
├── README.md
├── screenshots/         # Images used in this README
└── asserts/
    ├── Board.jpg
    ├── Dice/            # Dice faces
    ├── Tokens/          # Player tokens
    ├── Sound/           # Sound effects
    └── Path/            # Saved Q-table (ludo_qtable.pkl)
```

## Limitations and future work

- The utility agent makes the move whenever one is available, so the learned Q-values have little effect on play. Combining the two scores is the natural next step.
- The Q-table state space is very large, so many games would be needed for it to learn well.
- ε resets to 1.0 each time the program starts, because only the Q-table is saved.

## Team

- **Manahil Abbas** ([@Manahilabbas](https://github.com/Manahilabbas))
- **Hafsa Ayubi** ([@hayubi](https://github.com/hayubi))

Artificial Intelligence Lab, instructed by Ms. Suraksha Sadhwani.

## References

- [Pygame documentation](https://www.pygame.org/docs)
- [pgmpy documentation](https://pgmpy.org)
- Russell, S. and Norvig, P. *Artificial Intelligence: A Modern Approach*
- Sutton, R. and Barto, A. *Reinforcement Learning: An Introduction*
