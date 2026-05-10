import pygame
from pygame import K_ESCAPE, SCALED, mixer
import random
import time
import csv
import numpy as np
import itertools
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")
import os
import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# ─────────────────────────────────────────────
#  INIT
# ─────────────────────────────────────────────

pygame.init()
pygame.display.set_caption("Ludo")
screen = pygame.display.set_mode((680, 700), SCALED)

board  = pygame.image.load('asserts/Board.jpg')
one    = pygame.image.load('asserts/Dice/one.png')
two    = pygame.image.load('asserts/Dice/two.png')
three  = pygame.image.load('asserts/Dice/three.png')
four   = pygame.image.load('asserts/Dice/four.png')
five   = pygame.image.load('asserts/Dice/five.png')
six    = pygame.image.load('asserts/Dice/six.png')

red    = pygame.image.load('asserts/Tokens/red.png')
blue   = pygame.image.load('asserts/Tokens/blue.png')
green  = pygame.image.load('asserts/Tokens/green.png')
yellow = pygame.image.load('asserts/Tokens/yellow.png')

DICE        = [one, two, three, four, five, six]
color       = [red, green, yellow, blue]
COLOR_NAMES = ['Red', 'Green', 'Yellow', 'Blue']

killSound   = mixer.Sound("asserts/Sound/Killed.wav")
tokenSound  = mixer.Sound("asserts/Sound/Token Movement.wav")
diceSound   = mixer.Sound("asserts/Sound/diceRoll.mp3")
winnerSound = mixer.Sound("asserts/Sound/Reached Star.wav")

FONT       = pygame.font.Font('freesansbold.ttf', 16)
SMALL_FONT = pygame.font.Font('freesansbold.ttf', 10)
TINY_FONT  = pygame.font.Font('freesansbold.ttf', 9)

# ─────────────────────────────────────────────
#  BOARD CONSTANTS
# ─────────────────────────────────────────────

SAFE = [
    (240,520),(40,240),(320,40),(520,320),
    (80,320),(240,80),(480,240),(320,480),
]

WINNER = [[280,320],[240,280],[280,240],[320,280]]

DicePosition = (280, 280)

winner_path = [
    [(280,560),(280,520),(280,480),(280,440),(280,400),(280,360),(280,320)],
    [(0,280),(40,280),(80,280),(120,280),(160,280),(200,280),(240,280)],
    [(280,0),(280,40),(280,80),(280,120),(280,160),(280,200),(280,240)],
    [(560,280),(520,280),(480,280),(440,280),(400,280),(360,280),(320,280)],
]

RED_PATH = [
    (240,520),(240,480),(240,440),(240,400),(240,360),(200,320),
    (160,320),(120,320),(80,320),(40,320),(0,320),(0,280),(0,240),
    (40,240),(80,240),(120,240),(160,240),(200,240),(240,200),
    (240,160),(240,120),(240,80),(240,40),(240,0),(280,0),(320,0),
    (320,40),(320,80),(320,120),(320,160),(320,200),(360,240),
    (400,240),(440,240),(480,240),(520,240),(560,240),(560,280),(560,320),
    (520,320),(480,320),(440,320),(400,320),(360,320),(320,360),
    (320,400),(320,440),(320,480),(320,520),(320,560),(280,560),
    (280,520),(280,480),(280,440),(280,400),(280,360),(280,320),
]

GREEN_PATH = [
    (40,240),(80,240),(120,240),(160,240),(200,240),(240,200),
    (240,160),(240,120),(240,80),(240,40),(240,0),(280,0),(320,0),
    (320,40),(320,80),(320,120),(320,160),(320,200),(360,240),
    (400,240),(440,240),(480,240),(520,240),(560,240),(560,280),(560,320),
    (520,320),(480,320),(440,320),(400,320),(360,320),(320,360),
    (320,400),(320,440),(320,480),(320,520),(320,560),(280,560),(240,560),
    (240,520),(240,480),(240,440),(240,400),(240,360),(200,320),
    (160,320),(120,320),(80,320),(40,320),(0,320),(0,280),
    (40,280),(80,280),(120,280),(160,280),(200,280),(240,280),
]

YELLOW_PATH = [
    (320,40),(320,80),(320,120),(320,160),(320,200),(360,240),
    (400,240),(440,240),(480,240),(520,240),(560,240),(560,280),(560,320),
    (520,320),(480,320),(440,320),(400,320),(360,320),(320,360),
    (320,400),(320,440),(320,480),(320,520),(320,560),(280,560),(240,560),
    (240,520),(240,480),(240,440),(240,400),(240,360),(200,320),
    (160,320),(120,320),(80,320),(40,320),(0,320),(0,280),(0,240),
    (40,240),(80,240),(120,240),(160,240),(200,240),(240,200),
    (240,160),(240,120),(240,80),(240,40),(240,0),(280,0),
    (280,40),(280,80),(280,120),(280,160),(280,200),(280,240),
]

BLUE_PATH = [
    (520,320),(480,320),(440,320),(400,320),(360,320),(320,360),
    (320,400),(320,440),(320,480),(320,520),(320,560),(280,560),(240,560),
    (240,520),(240,480),(240,440),(240,400),(240,360),(200,320),
    (160,320),(120,320),(80,320),(40,320),(0,320),(0,280),(0,240),
    (40,240),(80,240),(120,240),(160,240),(200,240),(240,200),
    (240,160),(240,120),(240,80),(240,40),(240,0),(280,0),(320,0),
    (320,40),(320,80),(320,120),(320,160),(320,200),(360,240),
    (400,240),(440,240),(480,240),(520,240),(560,240),(560,280),
    (520,280),(480,280),(440,280),(400,280),(360,280),(320,280),
]

PATH        = [RED_PATH, GREEN_PATH, YELLOW_PATH, BLUE_PATH]
PATH_LENGTH = 61

PATH_LOOKUP = []
for p in range(4):
    lookup = {}
    for idx, coord in enumerate(PATH[p]):
        lookup[coord] = idx + 1
    PATH_LOOKUP.append(lookup)

# ─────────────────────────────────────────────
#  GAME STATE
# ─────────────────────────────────────────────

def fresh_position():
    return [
        [[63,423],[140,423],[63,500],[140,500]],
        [[63,63],[140,63],[63,140],[140,140]],
        [[423,63],[500,63],[423,140],[500,140]],
        [[423,423],[500,423],[423,500],[500,500]],
    ]

def fresh_home():
    return [
        [[63,423],[140,423],[63,500],[140,500]],
        [[63,63],[140,63],[63,140],[140,140]],
        [[423,63],[500,63],[423,140],[500,140]],
        [[423,423],[500,423],[423,500],[500,500]],
    ]

number        = 1
currentPlayer = 0
playerKilled  = False
diceRolled    = False
winnerRank    = []
game_count    = 0

HOME     = fresh_home()
position = fresh_position()

# ─────────────────────────────────────────────
#  TURN INDICATOR
# ─────────────────────────────────────────────

TURN_COLORS_RGB = [(220,50,50),(50,200,50),(220,200,50),(50,130,220)]
TURN_CORNERS    = [(25,570),(25,30),(575,30),(575,570)]

def draw_turn_indicator():
    cx, cy = TURN_CORNERS[currentPlayer]
    pygame.draw.circle(screen, (255,255,255), (cx,cy), 8)
    pygame.draw.circle(screen, TURN_COLORS_RGB[currentPlayer], (cx,cy), 8, 2)

# ─────────────────────────────────────────────
#  BAYESIAN NETWORK — WIN PROBABILITY
# ─────────────────────────────────────────────

bn_model = DiscreteBayesianNetwork([
    ('PiecesInHome', 'Win'),
    ('PiecesOnPath', 'Win'),
    ('PiecesInCorr', 'Win'),
    ('PiecesWon',    'Win'),
    ('OppProgress',  'Win'),
])

cpd_home = TabularCPD('PiecesInHome', 3, [[0.3],[0.4],[0.3]])
cpd_path = TabularCPD('PiecesOnPath', 3, [[0.3],[0.4],[0.3]])
cpd_corr = TabularCPD('PiecesInCorr', 3, [[0.6],[0.3],[0.1]])
cpd_won  = TabularCPD('PiecesWon',    3, [[0.7],[0.2],[0.1]])
cpd_opp  = TabularCPD('OppProgress',  3, [[0.4],[0.35],[0.25]])

combos = list(itertools.product([0,1,2],[0,1,2],[0,1,2],[0,1,2],[0,1,2]))
win_probs = []
for home, path, corr, won, opp in combos:
    score = (
        - 0.20 * (home / 2)
        + 0.15 * (path / 2)
        + 0.25 * (corr / 2)
        + 0.35 * (won  / 2)
        - 0.20 * (opp  / 2)
        + 0.25
    )
    win_probs.append(max(0.02, min(0.97, score)))

win_vals = np.array([[1-p for p in win_probs],
                     [p   for p in win_probs]])

cpd_win = TabularCPD('Win', 2, win_vals,
    evidence=['PiecesInHome','PiecesOnPath','PiecesInCorr','PiecesWon','OppProgress'],
    evidence_card=[3,3,3,3,3])

bn_model.add_cpds(cpd_home, cpd_path, cpd_corr, cpd_won, cpd_win, cpd_opp)
assert bn_model.check_model(), "Bayesian Network model is invalid!"
bn_infer = VariableElimination(bn_model)


def _token_step(p, tok):
    if tok in HOME[p]:   return 0.0
    if tok == WINNER[p]: return 1.0
    return PATH_LOOKUP[p].get(tuple(tok), 0) / PATH_LENGTH


def _get_evidence(p):
    toks = position[p]

    in_home = sum(1 for t in toks if t in HOME[p])
    ev_home = 0 if in_home == 0 else (1 if in_home <= 2 else 2)

    on_path = sum(1 for t in toks
                  if t not in HOME[p]
                  and t != WINNER[p]
                  and t not in winner_path[p])
    ev_path = 0 if on_path == 0 else (1 if on_path <= 2 else 2)

    in_corr = sum(1 for t in toks if t in winner_path[p])
    ev_corr = 0 if in_corr == 0 else (1 if in_corr == 1 else 2)

    won = sum(1 for t in toks if t == WINNER[p])
    ev_won = 0 if won == 0 else (1 if won <= 2 else 2)

    opp_scores = []
    for opp in range(4):
        if opp == p: continue
        avg = sum(_token_step(opp, t) for t in position[opp]) / 4.0
        opp_scores.append(avg)
    best_opp = max(opp_scores) if opp_scores else 0.0
    ev_opp = 0 if best_opp < 0.25 else (1 if best_opp < 0.55 else 2)

    return ev_home, ev_path, ev_corr, ev_won, ev_opp


def bayesian_win_probability():
    raw = []
    for p in range(4):
        if p in winnerRank:
            raw.append(1.0)
            continue
        ev_home, ev_path, ev_corr, ev_won, ev_opp = _get_evidence(p)
        result = bn_infer.query(
            variables=['Win'],
            evidence={
                'PiecesInHome': ev_home,
                'PiecesOnPath': ev_path,
                'PiecesInCorr': ev_corr,
                'PiecesWon':    ev_won,
                'OppProgress':  ev_opp,
            },
            show_progress=False
        )
        raw.append(result.values[1])

    total = sum(raw)
    return [r / total for r in raw]


BN_PANEL_Y   = 600
BN_PANEL_H   = 100
BN_BAR_Y     = 648
BN_BAR_H     = 16
BN_BAR_MAX_W = 130
BN_LABEL_Y   = 625
BN_COL_X     = [10, 180, 350, 510]
BN_COLORS    = [(220,60,60),(60,200,60),(220,200,50),(60,140,220)]

def draw_bayesian_panel(probs):
    pygame.draw.rect(screen, (15,15,15), (0, BN_PANEL_Y, 680, BN_PANEL_H))
    pygame.draw.line(screen, (60,60,60), (0, BN_PANEL_Y), (680, BN_PANEL_Y), 1)

    header = TINY_FONT.render("Win Probability", True, (180,180,180))
    screen.blit(header, (340 - header.get_width()//2, BN_PANEL_Y + 4))

    for p in range(4):
        x   = BN_COL_X[p]
        clr = BN_COLORS[p]

        if p in winnerRank:
            display_pct = 100.0
            fill_ratio  = 1.0
        else:
            display_pct = probs[p] * 100
            fill_ratio  = probs[p]

        lbl = SMALL_FONT.render(f"{COLOR_NAMES[p]}  {display_pct:.1f}%", True, clr)
        screen.blit(lbl, (x, BN_LABEL_Y))

        pygame.draw.rect(screen, (50,50,50), (x, BN_BAR_Y, BN_BAR_MAX_W, BN_BAR_H), border_radius=4)

        filled_w = int(BN_BAR_MAX_W * fill_ratio)
        if filled_w > 0:
            pygame.draw.rect(screen, clr, (x, BN_BAR_Y, filled_w, BN_BAR_H), border_radius=4)

        if p in winnerRank:
            rank_num = winnerRank.index(p) + 1
            crown = TINY_FONT.render(f"#{rank_num}✓", True, (255, 215, 0))
            screen.blit(crown, (x + BN_BAR_MAX_W + 3, BN_BAR_Y))

        if p == currentPlayer:
            pygame.draw.rect(screen, (255,255,255),
                             (x-1, BN_BAR_Y-1, BN_BAR_MAX_W+2, BN_BAR_H+2), 1, border_radius=4)

# ─────────────────────────────────────────────
#  CSV LOGGING
# ─────────────────────────────────────────────

CSV_PATH = 'asserts/Path/ludo_data.csv'

def save_to_csv(player, dice_value, action):
    file_exists = os.path.exists(CSV_PATH)
    feats = _dt_features(player, dice_value)   # same 21 features as DT
    with open(CSV_PATH, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                'own_t0','own_t1','own_t2','own_t3',
                'opp1_t0','opp1_t1','opp1_t2','opp1_t3',
                'opp2_t0','opp2_t1','opp2_t2','opp2_t3',
                'opp3_t0','opp3_t1','opp3_t2','opp3_t3',
                'dice','at_home','in_corr','at_winner','best_opp_avg',
                'chosen_token'
            ])
        writer.writerow(feats + [action])
# ─────────────────────────────────────────────
#  DECISION TREE AGENT
# ─────────────────────────────────────────────

DT_RETRAIN_EVERY = 20
DT_MIN_SAMPLES   = 20
DT_MAX_DEPTH     = 8

dt_replay_X     = []
dt_replay_y     = []
dt_sample_count = 0
DT              = None
if os.path.exists(CSV_PATH):
    try:
        df = pd.read_csv(CSV_PATH)
        if not df.empty and 'chosen_token' in df.columns:
            actual_features = len(df.columns) - 1
            if actual_features != 21:
                print(f"Old CSV detected ({actual_features} features) — deleting and starting fresh.")
                os.remove(CSV_PATH)
            else:
                dt_replay_X     = df.drop('chosen_token', axis=1).values.tolist()
                dt_replay_y     = df['chosen_token'].values.tolist()
                dt_sample_count = len(dt_replay_y)
                print(f"CSV loaded: {dt_sample_count} past samples restored.")
        else:
            print("CSV empty — starting fresh.")
    except Exception as e:
        print(f"CSV load failed: {e} — starting fresh.")
else:
    print("No CSV found — starting fresh.")


def _dt_features(player, dice_value):
    feats = []

    def tok_step(p, tok):
        if tok in HOME[p]:   return 0
        if tok == WINNER[p]: return PATH_LENGTH
        return PATH_LOOKUP[p].get(tuple(tok), 0)

    for t in position[player]:
        feats.append(tok_step(player, t))

    for opp in range(4):
        if opp == player:
            continue
        for t in position[opp]:
            feats.append(tok_step(opp, t))

    feats.append(dice_value)
    feats.append(sum(1 for t in position[player] if t in HOME[player]))
    feats.append(sum(1 for t in position[player] if t in winner_path[player]))
    feats.append(sum(1 for t in position[player] if t == WINNER[player]))

    opp_avgs = []
    for opp in range(4):
        if opp == player:
            continue
        avg = sum(tok_step(opp, t) for t in position[opp]) / (4.0 * PATH_LENGTH)
        opp_avgs.append(avg)
    feats.append(max(opp_avgs) if opp_avgs else 0.0)

    return feats


def dt_record_sample(player, dice_value, best_action):
    global dt_sample_count
    feats = _dt_features(player, dice_value)
    dt_replay_X.append(feats)
    dt_replay_y.append(best_action)
    dt_sample_count += 1

    if dt_sample_count >= DT_MIN_SAMPLES and dt_sample_count % DT_RETRAIN_EVERY == 0:
        _dt_retrain()


def _dt_retrain():
    global DT

    X = np.array(dt_replay_X)
    y = np.array(dt_replay_y)

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    DT = DecisionTreeClassifier(max_depth=DT_MAX_DEPTH, random_state=42)
    DT.fit(x_train, y_train)

    pred_test     = DT.predict(x_test)
    train_acc     = accuracy_score(y_train, DT.predict(x_train)) * 100
    test_acc      = accuracy_score(y_test,  pred_test)            * 100

    print(f"[DT] Training Acc: {train_acc:.2f}% | Testing Acc: {test_acc:.2f}% "
          f"| depth={DT.get_depth()} | leaves={DT.get_n_leaves()} | samples={len(y)}")


def choose_action_dt(player, dice_value, candidates):
    if DT is None or dt_sample_count < DT_MIN_SAMPLES:
        return random.choice(candidates)

    feats     = np.array([_dt_features(player, dice_value)])
    predicted = int(DT.predict(feats)[0])

    if predicted in candidates:
        return predicted

    proba   = DT.predict_proba(feats)[0]
    classes = list(DT.classes_)
    return max(
        candidates,
        key=lambda c: proba[classes.index(c)] if c in classes else 0.0
    )

# ─────────────────────────────────────────────
#  UTILITY-BASED AGENT
# ─────────────────────────────────────────────

class UtilityBasedAgent:
    UTILITY = {
        'kill':        50,
        'winner_path': 30,
        'safe_spot':   15,
        'open_home':   20,
        'forward':      3,
        'threatened':  -5,
    }

    def _score(self, player, t, dice_value):
        pos      = tuple(position[player][t])
        step     = PATH_LOOKUP[player].get(pos, 0)
        score    = 0
        sim_step = step + dice_value

        if 1 <= sim_step <= len(PATH[player]):
            sim_pos = PATH[player][sim_step - 1]
            if sim_pos not in SAFE:
                for opp in range(4):
                    if opp == player: continue
                    for tok in position[opp]:
                        if tuple(tok) == sim_pos and tok not in HOME[opp]:
                            score += self.UTILITY['kill']

        if 1 <= sim_step <= len(PATH[player]):
            if PATH[player][sim_step - 1] in SAFE:
                score += self.UTILITY['safe_spot']

        if position[player][t] in winner_path[player]:
            score += self.UTILITY['winner_path'] + step

        if position[player][t] in HOME[player] and dice_value == 6:
            score += self.UTILITY['open_home']

        score += step * self.UTILITY['forward']

        for opp in range(4):
            if opp == player: continue
            for tok in position[opp]:
                opp_pos = tuple(tok)
                if (PATH_LOOKUP[opp].get(opp_pos, 0) > 0
                        and opp_pos not in SAFE
                        and pos not in SAFE
                        and step > 0):
                    score += self.UTILITY['threatened']

        return score

    def act(self, player, dice_value):
        candidates = [
            t for t in range(4)
            if position[player][t] != WINNER[player]
            and not (position[player][t] in HOME[player] and dice_value != 6)
            and is_possible(player, t)
        ]
        if not candidates:
            return None

        if dice_value == 6:
            for t in candidates:
                pos      = tuple(position[player][t])
                sim_step = PATH_LOOKUP[player].get(pos, 0) + 6
                if 1 <= sim_step <= len(PATH[player]):
                    sim_pos = PATH[player][sim_step - 1]
                    if sim_pos not in SAFE:
                        for opp in range(4):
                            if opp == player: continue
                            for tok in position[opp]:
                                if tuple(tok) == sim_pos and tok not in HOME[opp]:
                                    return t
            for t in candidates:
                if position[player][t] in HOME[player]:
                    return t

        return max(candidates, key=lambda t: self._score(player, t, dice_value))


utility_agent = UtilityBasedAgent()

# ─────────────────────────────────────────────
#  GAME LOGIC
# ─────────────────────────────────────────────

def is_possible(x, y):
    if position[x][y] == WINNER[x]:
        return False
    if position[x][y] in HOME[x]:
        return number == 6
    cur_step = PATH_LOOKUP[x].get(tuple(position[x][y]), 0)
    if cur_step == 0:
        return False
    if cur_step + number > len(PATH[x]):
        return False
    return True


def move_token(x, y):
    global currentPlayer, diceRolled, playerKilled
    playerKilled = False

    if position[x][y] in HOME[currentPlayer] and number == 6:
        position[x][y] = list(PATH[x][0])
        tokenSound.play()
        diceRolled = False
        show_token(x, y)
        return

    if position[x][y] not in HOME[currentPlayer]:
        diceRolled = False

        cur_step = PATH_LOOKUP[x].get(tuple(position[x][y]), 0)
        for _ in range(number):
            next_step = cur_step + 1
            if next_step > len(PATH[x]):
                break
            position[x][y] = list(PATH[x][next_step - 1])
            cur_step = next_step
            show_token(x, y)

        if tuple(position[x][y]) not in SAFE:
            for i in range(4):
                for j in range(4):
                    if position[i][j] == position[x][y] and i != x:
                        position[i][j] = list(HOME[i][j])
                        killSound.play()
                        playerKilled = True
                        currentPlayer = x

    if number != 6 and not playerKilled:
        currentPlayer = (currentPlayer + 1) % 4


def check_winner():
    global currentPlayer
    if currentPlayer not in winnerRank:
        if all(tok == WINNER[currentPlayer] for tok in position[currentPlayer]):
            winnerRank.append(currentPlayer)
    else:
        currentPlayer = (currentPlayer + 1) % 4

# ─────────────────────────────────────────────
#  DISPLAY
# ─────────────────────────────────────────────

def draw_tokens():
    TOKEN_W = 35
    OFFSETS = [(0,0),(10,0),(0,10),(10,10)]
    from collections import defaultdict
    square_map = defaultdict(list)
    for i in range(4):
        for j, tok in enumerate(position[i]):
            square_map[tuple(tok)].append((i, j))

    for sq, occupants in square_map.items():
        count = len(occupants)
        for k, (player, tok_idx) in enumerate(occupants):
            tok     = position[player][tok_idx]
            in_home = tok in HOME[player]
            ox, oy  = OFFSETS[k % 4] if count > 1 and not in_home else (0, 0)

            draw_x = sq[0] + ox
            draw_y = sq[1] + oy

            screen.blit(color[player], (draw_x, draw_y))

            if player == currentPlayer:
                cx = draw_x + TOKEN_W // 2
                cy = draw_y + TOKEN_W // 2
                pygame.draw.circle(screen, (255,255,255), (cx, cy), TOKEN_W // 2, 3)


def show_token(x, y):
    screen.fill((0,0,0))
    screen.blit(board, (0,0))
    draw_tokens()
    screen.blit(DICE[number - 1], DicePosition)
    if position[x][y] == WINNER[x]:
        winnerSound.play()
    else:
        tokenSound.play()
    heading = FONT.render("Ranks", True, (255, 255, 255))
    screen.blit(heading, (640 - heading.get_width() // 2, 55))
    for i, p in enumerate(winnerRank):
        screen.blit(FONT.render(f'{i+1}.', True, (0,0,0)), (600, 85 + 40*i))
        screen.blit(color[p], (620, 75 + 40*i))
    draw_turn_indicator()
    draw_bayesian_panel(bayesian_win_probability())
    pygame.display.update()
    time.sleep(0.2)


def show_all():
    screen.fill((0,0,0))
    screen.blit(board, (0,0))
    draw_tokens()
    screen.blit(DICE[number - 1], DicePosition)
    heading = FONT.render("Ranks", True, (255, 255, 255))
    screen.blit(heading, (640 - heading.get_width() // 2, 55))
    for i, p in enumerate(winnerRank):
        screen.blit(FONT.render(f'{i+1}.', True, (0,0,0)), (600, 85 + 40*i))
        screen.blit(color[p], (620, 75 + 40*i))
    draw_turn_indicator()
    draw_bayesian_panel(bayesian_win_probability())

# ─────────────────────────────────────────────
#  PAUSE SYSTEM
# ─────────────────────────────────────────────

paused = False

def draw_pause_overlay():
    overlay    = pygame.Surface((680, 600), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 150))
    screen.blit(overlay, (0, 0))
    pause_font = pygame.font.Font('freesansbold.ttf', 48)
    txt        = pause_font.render("PAUSED", True, (255, 255, 255))
    screen.blit(txt, (280 - txt.get_width() // 2, 280))

# ─────────────────────────────────────────────
#  GAME MODE SELECTION SCREEN
# ─────────────────────────────────────────────
if dt_sample_count >= DT_MIN_SAMPLES:
    print(f"Pre-training DT on {dt_sample_count} samples...")
    _dt_retrain()


game_type = None
options   = ["1 - All AI", "2 - 1 Human + 3 AI", "3 - 2 Human + 2 AI", "4 - 3 Human + 1 AI"]

while game_type is None:
    screen.fill((30,30,30))
    screen.blit(board, (0,0))
    overlay = pygame.Surface((680,700), pygame.SRCALPHA)
    overlay.fill((0,0,0,180))
    screen.blit(overlay, (0,0))

    title = FONT.render("Select Game Mode", True, (255,255,255))
    screen.blit(title, (340 - title.get_width()//2, 200))

    button_rects = []
    for i, label in enumerate(options):
        rect = pygame.Rect(190, 260 + i*65, 300, 48)
        button_rects.append(rect)
        pygame.draw.rect(screen, (70,130,180), rect, border_radius=8)
        pygame.draw.rect(screen, (255,255,255), rect, 2, border_radius=8)
        txt = FONT.render(label, True, (255,255,255))
        screen.blit(txt, (rect.centerx - txt.get_width()//2, rect.centery - txt.get_height()//2))

    pygame.display.update()

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit(); exit()
        if event.type == pygame.KEYUP and event.key == K_ESCAPE:
            pygame.quit(); exit()
        if event.type == pygame.MOUSEBUTTONUP:
            for i, rect in enumerate(button_rects):
                if rect.collidepoint(pygame.mouse.get_pos()):
                    game_type = i + 1

# ─────────────────────────────────────────────
#  MAIN GAME LOOP
# ─────────────────────────────────────────────

running = True

while running:
    screen.fill((0,0,0))
    screen.blit(board, (0,0))
    check_winner()

    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYUP and event.key == K_ESCAPE):
            running = False

        if event.type == pygame.KEYUP and event.key == pygame.K_p:
            paused = not paused

        if not paused and event.type == pygame.MOUSEBUTTONUP and game_type != 1:
            coord      = pygame.mouse.get_pos()
            human_turn = (
                (game_type == 2 and currentPlayer == 0) or
                (game_type == 3 and currentPlayer in [0,1]) or
                (game_type == 4 and currentPlayer in [0,1,2])
            )
            if human_turn:
                dx, dy = DicePosition
                if not diceRolled and dy <= coord[1] <= dy+49 and dx <= coord[0] <= dx+49:
                    number    = random.randint(1,6)
                    diceSound.play()
                    can_move  = any(
                        position[currentPlayer][i] not in HOME[currentPlayer]
                        and is_possible(currentPlayer, i)
                        for i in range(4)
                    )
                    if can_move or number == 6:
                        diceRolled = True
                    else:
                        currentPlayer = (currentPlayer + 1) % 4

                elif diceRolled:
                    for j in range(4):
                        tx, ty = position[currentPlayer][j][0], position[currentPlayer][j][1]
                        if tx <= coord[0] <= tx+31 and ty <= coord[1] <= ty+31:
                            move_token(currentPlayer, j)
                            check_winner()
                            break

    # ── AI TURN ──
    is_ai = (
        game_type == 1 or
        (game_type == 2 and currentPlayer != 0) or
        (game_type == 3 and currentPlayer not in [0,1]) or
        (game_type == 4 and currentPlayer not in [0,1,2])
    )

    if is_ai and not paused:
        if not diceRolled:
            number   = random.randint(1,6)
            diceSound.play()
            can_move = any(
                position[currentPlayer][i] not in HOME[currentPlayer]
                and is_possible(currentPlayer, i)
                and position[currentPlayer][i] != WINNER[currentPlayer]
                for i in range(4)
            )
            if can_move or number == 6:
                diceRolled = True
            else:
                currentPlayer = (currentPlayer + 1) % 4
                pygame.time.delay(400)

        elif diceRolled:
            acting_player = currentPlayer

            candidates = [
                t for t in range(4)
                if position[acting_player][t] != WINNER[acting_player]
                and not (position[acting_player][t] in HOME[acting_player] and number != 6)
                and is_possible(acting_player, t)
            ]

            if not candidates:
                diceRolled    = False
                currentPlayer = (currentPlayer + 1) % 4
            else:
                action = utility_agent.act(acting_player, number)
                if action is None or action not in candidates:
                    action = choose_action_dt(acting_player, number, candidates)

                dt_record_sample(acting_player, number, action)
                save_to_csv(acting_player, number, action)

                move_token(acting_player, action)
                check_winner()

    # ── GAME OVER ──
    if len(winnerRank) >= 3:
        game_count += 1
        print(f"Game {game_count} ended. DT samples: {dt_sample_count}")

        screen.fill((30,30,30))
        title_font = pygame.font.Font('freesansbold.ttf', 40)
        rank_font  = pygame.font.Font('freesansbold.ttf', 26)
        MEDALS     = ['1st Place', '2nd Place', '3rd Place']
        CLR_RGB    = [(220,80,80),(80,200,80),(220,200,60),(80,160,220)]

        t = title_font.render("GAME OVER", True, (255,255,255))
        screen.blit(t, (340 - t.get_width()//2, 80))

        for i, p in enumerate(winnerRank):
            lbl = rank_font.render(f"{MEDALS[i]}  {COLOR_NAMES[p]}", True, CLR_RGB[p])
            screen.blit(lbl, (340 - lbl.get_width()//2, 200 + i*70))

        fourth = [p for p in range(4) if p not in winnerRank][0]
        lbl = rank_font.render(f"4th Place  {COLOR_NAMES[fourth]}", True, (150,150,150))
        screen.blit(lbl, (340 - lbl.get_width()//2, 200 + 3*70))

        note = FONT.render("Press any key to exit", True, (180,180,180))
        screen.blit(note, (340 - note.get_width()//2, 560))
        pygame.display.update()

        waiting = True
        while waiting:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or event.type == pygame.KEYDOWN:
                    waiting = False
        running = False
        continue

    show_all()
    if paused:
        draw_pause_overlay()
    pygame.display.update()
    if len(winnerRank) < 3 and not paused:
        pygame.time.delay(1000)

# ─────────────────────────────────────────────
#  QUIT
# ─────────────────────────────────────────────

pygame.quit()