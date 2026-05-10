import pygame
from pygame import K_ESCAPE, SCALED, mixer
import random
import time
import os
import pickle
import numpy as np
import itertools
import warnings
warnings.filterwarnings("ignore")

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

win_count=[0,0,0,0]
winner=0

# ─────────────────────────────────────────────
#  INIT
# ─────────────────────────────────────────────

pygame.init()
pygame.display.set_caption("Ludo")
screen = pygame.display.set_mode((680, 700), SCALED)

board  = pygame.image.load('Board.jpg')
one    = pygame.image.load('one.png')
two    = pygame.image.load('two.png')
three  = pygame.image.load('three.png')
four   = pygame.image.load('four.png')
five   = pygame.image.load('five.png')
six    = pygame.image.load('six.png')

red    = pygame.image.load('red.png')
blue   = pygame.image.load('blue.png')
green  = pygame.image.load('green.png')
yellow = pygame.image.load('yellow.png')

DICE        = [one, two, three, four, five, six]
color       = [red, green, yellow, blue]
COLOR_NAMES = ['Red', 'Green', 'Yellow', 'Blue']

killSound   = mixer.Sound("Killed.wav")
tokenSound  = mixer.Sound("Token Movement.wav")
diceSound   = mixer.Sound("diceRoll.mp3")
winnerSound = mixer.Sound("Reached Star.wav")

FONT       = pygame.font.Font('freesansbold.ttf', 16)
SMALL_FONT = pygame.font.Font('freesansbold.ttf', 10)
TINY_FONT  = pygame.font.Font('freesansbold.ttf', 9)

# ─────────────────────────────────────────────
#  BOARD CONSTANTS
# ─────────────────────────────────────────────

HOME_INIT = [
    [[63,423],[140,423],[63,500],[140,500]],
    [[63,63],[140,63],[63,140],[140,140]],
    [[423,63],[500,63],[423,140],[500,140]],
    [[423,423],[500,423],[423,500],[500,500]],
]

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

number          = 1
currentPlayer   = 0
playerKilled    = False
diceRolled      = False
winnerRank      = []
old_winner_rank = []
game_count      = 0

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
#  BAYESIAN NETWORK (pgmpy) — WIN PROBABILITY
# ─────────────────────────────────────────────
#
#  Structure:
#   AvgProgress ──┐
#   TokensHome  ──┤──→  Win
#   OnWinCorr   ──┤
#   OppThreat   ──┘
#
#  3-level evidence: 0=low, 1=mid, 2=high
#  so probabilities update visibly every move

# Step 1: Define network structure
bn_model = DiscreteBayesianNetwork([
    ('AvgProgress', 'Win'),
    ('TokensHome',  'Win'),
    ('OnWinCorr',   'Win'),
    ('OppThreat',   'Win'),
])

# Step 2: Define CPDs (prior distributions for evidence nodes)
cpd_progress = TabularCPD('AvgProgress', 3, [[0.5],[0.35],[0.15]])
cpd_home     = TabularCPD('TokensHome',  3, [[0.7],[0.2],[0.1]])
cpd_corr     = TabularCPD('OnWinCorr',   3, [[0.6],[0.3],[0.1]])
cpd_threat   = TabularCPD('OppThreat',   3, [[0.4],[0.35],[0.25]])

# Win CPD: 3^4 = 81 parent combinations
combos = list(itertools.product([0,1,2],[0,1,2],[0,1,2],[0,1,2]))
win_probs = []
for prog, home, corr, threat in combos:
    score = (0.40*(prog/2) + 0.30*(home/2) + 0.20*(corr/2) - 0.25*(threat/2)) + 0.10
    win_probs.append(max(0.02, min(0.97, score)))

win_vals = np.array([[1-p for p in win_probs],
                     [p   for p in win_probs]])

cpd_win = TabularCPD('Win', 2, win_vals,
    evidence=['AvgProgress','TokensHome','OnWinCorr','OppThreat'],
    evidence_card=[3,3,3,3])

# Step 3: Add CPDs to model
bn_model.add_cpds(cpd_progress, cpd_home, cpd_corr, cpd_threat, cpd_win)

# Step 4: Verify model
assert bn_model.check_model(), "Bayesian Network model is invalid!"

# Step 5: Create inference engine
bn_infer = VariableElimination(bn_model)


def _token_step(p, tok):
    """Normalised step 0.0 (home) → 1.0 (winner)."""
    if tok in HOME[p]:   return 0.0
    if tok == WINNER[p]: return 1.0
    return PATH_LOOKUP[p].get(tuple(tok), 0) / PATH_LENGTH


def _get_evidence(p):
    """Convert board state into 3-level evidence for player p."""
    toks     = position[p]
    avg_prog = sum(_token_step(p, t) for t in toks) / 4.0

    # AvgProgress: 0=<25%, 1=25-60%, 2=>60%
    if avg_prog < 0.25:   ev_progress = 0
    elif avg_prog < 0.60: ev_progress = 1
    else:                 ev_progress = 2

    # TokensHome: 0=none, 1=1-2, 2=3-4 tokens at WINNER
    home_count = sum(1 for t in toks if t == WINNER[p])
    if home_count == 0:   ev_home = 0
    elif home_count <= 2: ev_home = 1
    else:                 ev_home = 2

    # OnWinCorr: 0=none, 1=one, 2=two+ on winner corridor
    corr_count = sum(1 for t in toks if t in winner_path[p])
    if corr_count == 0:   ev_corr = 0
    elif corr_count == 1: ev_corr = 1
    else:                 ev_corr = 2

    # OppThreat: opponent tokens ahead of our avg progress
    threats = sum(
        1 for opp in range(4) if opp != p
        for otok in position[opp]
        if _token_step(opp, otok) > avg_prog and otok not in HOME[opp]
    )
    if threats <= 1:   ev_threat = 0
    elif threats <= 4: ev_threat = 1
    else:              ev_threat = 2

    return ev_progress, ev_home, ev_corr, ev_threat


def bayesian_win_probability():
    """
    Step 6: Query BN for each player's P(Win=1 | evidence).
    Returns 4 floats normalised to sum to 1.0.
    """
    raw = []
    for p in range(4):
        ev_progress, ev_home, ev_corr, ev_threat = _get_evidence(p)
        result = bn_infer.query(
            variables=['Win'],
            evidence={
                'AvgProgress': ev_progress,
                'TokensHome':  ev_home,
                'OnWinCorr':   ev_corr,
                'OppThreat':   ev_threat,
            },
            show_progress=False
        )
        raw.append(result.values[1])  # P(Win=1)

    total = sum(raw)
    return [r / total for r in raw]


# ── Panel layout ──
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

    header = TINY_FONT.render("Bayesian Network — Win Probability", True, (180,180,180))
    screen.blit(header, (340 - header.get_width()//2, BN_PANEL_Y + 4))

    for p in range(4):
        x   = BN_COL_X[p]
        clr = BN_COLORS[p]
        pct = probs[p] * 100

        lbl = SMALL_FONT.render(f"{COLOR_NAMES[p]}  {pct:.1f}%", True, clr)
        screen.blit(lbl, (x, BN_LABEL_Y))

        pygame.draw.rect(screen, (50,50,50), (x, BN_BAR_Y, BN_BAR_MAX_W, BN_BAR_H), border_radius=4)

        filled_w = int(BN_BAR_MAX_W * probs[p] / max(probs))
        if filled_w > 0:
            pygame.draw.rect(screen, clr, (x, BN_BAR_Y, filled_w, BN_BAR_H), border_radius=4)

        if p == currentPlayer:
            pygame.draw.rect(screen, (255,255,255),
                             (x-1, BN_BAR_Y-1, BN_BAR_MAX_W+2, BN_BAR_H+2), 1, border_radius=4)

# ─────────────────────────────────────────────
#  Q-TABLE RL
# ─────────────────────────────────────────────

Q_TABLE_PATH  = 'ludo_qtable.pkl'
ALPHA         = 0.1
GAMMA         = 0.9
epsilon       = 1.0
EPSILON_MIN   = 0.05
EPSILON_DECAY = 0.98

if os.path.exists(Q_TABLE_PATH):
    with open(Q_TABLE_PATH, 'rb') as f:
        q_table = pickle.load(f)
    print(f"Q-table loaded ({len(q_table)} states).")
else:
    q_table = {}
    print("New Q-table initialised.")


def get_state_key(player):
    steps = []
    for p in range(4):
        for t in range(4):
            pos = tuple(position[p][t])
            if position[p][t] in HOME[p]:
                step = 0
            elif position[p][t] == WINNER[p]:
                step = PATH_LENGTH
            else:
                step = PATH_LOOKUP[p].get(pos, 0)
            steps.append(step)
    return (player, tuple(steps))


def get_q(state_key, action):
    return q_table.get((state_key, action), 0.0)


def set_q(state_key, action, value):
    q_table[(state_key, action)] = value


def choose_action_qtable(player, candidates):
    if not candidates:
        return None
    if random.random() < epsilon:
        return random.choice(candidates)
    state_key = get_state_key(player)
    return max(candidates, key=lambda a: get_q(state_key, a))


def update_qtable(player, state_key, action, reward, next_state_key):
    old_q     = get_q(state_key, action)
    best_next = max(get_q(next_state_key, a) for a in range(4))
    new_q     = old_q + ALPHA * (reward + GAMMA * best_next - old_q)
    set_q(state_key, action, new_q)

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
                if PATH_LOOKUP[opp].get(opp_pos,0) > 0 and opp_pos not in SAFE and pos not in SAFE and step > 0:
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
#  REWARD CALCULATION
# ─────────────────────────────────────────────

def calculate_reward(old_pos, new_pos, player, action, killed):
    reward = 0

    def step_of(pos_list, p):
        if pos_list in HOME[p]:    return 0
        if pos_list == WINNER[p]:  return PATH_LENGTH
        return PATH_LOOKUP[p].get(tuple(pos_list), 0)

    old_step = step_of(old_pos[player][action], player)
    new_step = step_of(new_pos[player][action], player)

    if all(tok == WINNER[player] for tok in new_pos[player]): reward += 100
    elif new_pos[player][action] == WINNER[player]:            reward += 50
    elif new_pos[player][action] in winner_path[player]:       reward += 25
    if killed:                                                  reward += 20
    if tuple(new_pos[player][action]) in SAFE:                 reward += 10
    if old_pos[player][action] in HOME[player] and new_pos[player][action] not in HOME[player]:
        reward += 5
    if new_step > old_step:  reward += 1
    if old_pos == new_pos:   reward -= 50

    return reward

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
        if number != 6:
            currentPlayer = (currentPlayer + 1) % 4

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
    TOKEN_W, TOKEN_H = 35, 35
    OFFSETS = [(0,0),(10,0),(0,10),(10,10)] 
    from collections import defaultdict
    square_map = defaultdict(list)
    for i in range(4):
        for j, tok in enumerate(position[i]):
            square_map[tuple(tok)].append((i, j))

    for sq, occupants in square_map.items():
        count = len(occupants)
        for k, (player, tok_idx) in enumerate(occupants):
            tok = position[player][tok_idx]
            in_home = tok in HOME[player]
            # Only spread tokens that are on the board (not in home base)
            if count > 1 and not in_home:
                ox, oy = OFFSETS[k % 4]
            else:
                ox, oy = 0, 0

            draw_x = sq[0] + ox
            draw_y = sq[1] + oy

            screen.blit(color[player], (draw_x, draw_y))

            # White ring outline around current player's tokens
            if player == currentPlayer:
                cx = draw_x + TOKEN_W // 2
                cy = draw_y + TOKEN_H // 2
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
    for i, p in enumerate(winnerRank):
        screen.blit(FONT.render(f'{i+1}.', True, (0,0,0)), (600, 85 + 40*i))
        screen.blit(color[p], (620, 75 + 40*i))
    draw_turn_indicator()
    draw_bayesian_panel(bayesian_win_probability())

# ─────────────────────────────────────────────
#  GAME MODE SELECTION SCREEN
# ─────────────────────────────────────────────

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

        if event.type == pygame.MOUSEBUTTONUP and game_type != 1:
            coord = pygame.mouse.get_pos()
            human_turn = (
                (game_type == 2 and currentPlayer == 0) or
                (game_type == 3 and currentPlayer in [0,1]) or
                (game_type == 4 and currentPlayer in [0,1,2])
            )
            if human_turn:
                dx, dy = DicePosition
                if not diceRolled and dy <= coord[1] <= dy+49 and dx <= coord[0] <= dx+49:
                    number = random.randint(1,6)
                    diceSound.play()
                    can_move = any(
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
                            break

    # ── AI TURN ──
    is_ai = (
        game_type == 1 or
        (game_type == 2 and currentPlayer != 0) or
        (game_type == 3 and currentPlayer not in [0,1]) or
        (game_type == 4 and currentPlayer not in [0,1,2])
    )

    if is_ai:
        if not diceRolled:
            number = random.randint(1,6)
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
            old_pos       = [list(p) for p in position]
            old_state_key = get_state_key(acting_player)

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
                    action = choose_action_qtable(acting_player, candidates)

                move_token(acting_player, action)

                new_pos       = [list(p) for p in position]
                new_state_key = get_state_key(acting_player)

                reward = calculate_reward(old_pos, new_pos, acting_player, action, playerKilled)
                update_qtable(acting_player, old_state_key, action, reward, new_state_key)

    old_winner_rank = winnerRank.copy()

    # ── GAME OVER ──
    if len(winnerRank) >= 3:
        game_count += 1
        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)
        print(f"Game {game_count} ended. Epsilon: {epsilon:.4f} | Q-table size: {len(q_table)}")

        with open(Q_TABLE_PATH, 'wb') as f:
            pickle.dump(q_table, f)
        print("Q-table saved.")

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
    pygame.display.update()
    pygame.time.delay(1000)

# ─────────────────────────────────────────────
#  FINAL SAVE & QUIT
# ─────────────────────────────────────────────

print("Saving Q-table...")
with open(Q_TABLE_PATH, 'wb') as f:
    pickle.dump(q_table, f)

pygame.quit()
