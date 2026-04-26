import numpy as np
import pygame
from   pygame import K_ESCAPE, SCALED, mixer
import random
import time
import torch
import torch.nn as nn
import torch.optim as optim
import os
import threading
import urllib.request
import urllib.error
import json

pygame.init()
pygame.display.set_caption("Ludo")
screen = pygame.display.set_mode((680, 700), SCALED)

board  = pygame.image.load('Board.jpg')
star   = pygame.image.load('star.png')
one    = pygame.image.load('1.jpg')
two    = pygame.image.load('2.jpg')
three  = pygame.image.load('3.jpg')
four   = pygame.image.load('4.jpg')
five   = pygame.image.load('5.jpg')
six    = pygame.image.load('6.jpg')

red    = pygame.image.load('red.jpg')
blue   = pygame.image.load('blue.jpg')
green  = pygame.image.load('green.jpg')
yellow = pygame.image.load('yellow.png')

DICE  = [one, two, three, four, five, six]
color = [red, green, yellow, blue]
COLOR_NAMES = ['Red', 'Green', 'Yellow', 'Blue']

killSound   = mixer.Sound("Killed.wav")
tokenSound  = mixer.Sound("Token Movement.wav")
diceSound   = mixer.Sound("Dice Roll.wav")
winnerSound = mixer.Sound("Reached Star.wav")

number        = 1
currentPlayer = 0
playerKilled  = False
diceRolled    = False
winnerRank    = []
start         = False

font       = pygame.font.Font('freesansbold.ttf', 11)
FONT       = pygame.font.Font('freesansbold.ttf', 16)
SMALL_FONT = pygame.font.Font('freesansbold.ttf', 10)

# ─────────────────────────────────────────────
#  BOARD DATA
# ─────────────────────────────────────────────

HOME = [[[68, 437],  [145, 437], [68, 514],  [145, 514]],   # red
        [[68, 67],   [145, 67],  [68, 144],  [145, 144]],   # green
        [[440, 67],  [518, 67],  [440, 144], [518, 144]],   # yellow
        [[440, 437], [518, 437], [440, 514], [518, 514]]]   # blue


SAFE = [(240, 520), (50, 240), (328, 50), (520, 328),   # entry: Red, Green, Yellow, Blue
        (88, 328), (240, 88), (482, 240), (328, 482)]

DicePosition = (259, 259)

position = [[[68, 437],  [145, 437], [68, 514],  [145, 514]],   # red
            [[68, 67],   [145, 67],  [68, 144],  [145, 144]],   # green
            [[440, 67],  [518, 67],  [440, 144], [518, 144]],   # yellow
            [[440, 437], [518, 437], [440, 514], [518, 514]]]   # blue

jump = {(202, 240): (240, 202),
        (328, 202): (368, 240),
        (368, 328): (328, 368),
        (240, 368): (202, 328)}

WINNER = [[240, 284], [284, 240], [330, 284], [284, 330]]

winner_path = [
    [(12,284),(50,284),(88,284),(126,284),(164,284),(202,284),(240,284)],
    [(284,12),(284,50),(284,88),(284,126),(284,164),(284,202),(284,240)],
    [(558,284),(520,284),(482,284),(444,284),(406,284),(368,284),(330,284)],
    [(284,558),(284,520),(284,482),(284,444),(284,406),(284,368),(284,330)]
]

# ─────────────────────────────────────────────
#  PATH LOOKUP
# ─────────────────────────────────────────────
RED_PATH = [
    (245,525),(245,487),(245,449),(245,411),(245,373),(207,373),(207,333),
    (169,333),(131,333),(93,333),(55,333),(17,333),(17,289),(17,245),
    (55,245),(93,245),(131,245),(169,245),(207,245),(207,207),(245,207),
    (245,169),(245,131),(245,93),(245,55),(245,17),(289,17),(333,17),
    (333,55),(333,93),(333,131),(333,169),(333,207),(373,207),(373,245),
    (411,245),(449,245),(487,245),(525,245),(563,245),(563,289),(563,333),
    (525,333),(487,333),(449,333),(411,333),(373,333),(373,373),(333,373),
    (333,411),(333,449),(333,487),(333,525),(333,563),(289,563),
    (289,525),(289,487),(289,449),(289,411),(289,373),(289,335)
]

GREEN_PATH = [
    (50,240),(88,240),(126,240),(164,240),(202,240),(202,202),(240,202),
    (240,164),(240,126),(240,88),(240,50),(240,12),(284,12),(328,12),
    (328,50),(328,88),(328,126),(328,164),(328,202),(368,202),(368,240),
    (406,240),(444,240),(482,240),(520,240),(558,240),(558,284),(558,328),
    (520,328),(482,328),(444,328),(406,328),(368,328),(368,368),(328,368),
    (328,406),(328,444),(328,482),(328,520),(328,558),(284,558),(240,558),
    (240,520),(240,482),(240,444),(240,406),(240,368),(202,368),(202,328),
    (164,328),(126,328),(88,328),(50,328),(12,328),(12,284),
    (50,284),(88,284),(126,284),(164,284),(202,284),(240,284)
]

YELLOW_PATH = [
    (328,50),(328,88),(328,126),(328,164),(328,202),(368,202),(368,240),
    (406,240),(444,240),(482,240),(520,240),(558,240),(558,284),(558,328),
    (520,328),(482,328),(444,328),(406,328),(368,328),(368,368),(328,368),
    (328,406),(328,444),(328,482),(328,520),(328,558),(284,558),(240,558),
    (240,520),(240,482),(240,444),(240,406),(240,368),(202,368),(202,328),
    (164,328),(126,328),(88,328),(50,328),(12,328),(12,284),(12,240),
    (50,240),(88,240),(126,240),(164,240),(202,240),(202,202),(240,202),
    (240,164),(240,126),(240,88),(240,50),(240,12),(284,12),
    (284,12),(284,50),(284,88),(284,126),(284,164),(284,202),(284,240)
]

BLUE_PATH = [
    (520,328),(482,328),(444,328),(406,328),(368,328),(368,368),(328,368),
    (328,406),(328,444),(328,482),(328,520),(328,558),(284,558),(240,558),
    (240,520),(240,482),(240,444),(240,406),(240,368),(202,368),(202,328),
    (164,328),(126,328),(88,328),(50,328),(12,328),(12,284),(12,240),
    (50,240),(88,240),(126,240),(164,240),(202,240),(202,202),(240,202),
    (240,164),(240,126),(240,88),(240,50),(240,12),(284,12),(328,12),
    (328,50),(328,88),(328,126),(328,164),(328,202),(368,202),(368,240),
    (558,284),(520,284),(482,284),(444,284),(406,284),(368,284),(330,284)
]


PATH = [RED_PATH, GREEN_PATH, YELLOW_PATH, BLUE_PATH]
PATH_LOOKUP=[]
for p in range(4):
    lookup = {}
    for idx, coord in enumerate(PATH[p]):
        lookup[coord] = idx + 1
    PATH_LOOKUP.append(lookup)

PATH_LENGTH = 60


def position_to_step(player, token_index):
    pos = tuple(position[player][token_index])
    if position[player][token_index] in HOME[player]:
        return 0
    if position[player][token_index] == WINNER[player]:
        return PATH_LENGTH
    return PATH_LOOKUP[player].get(pos, 0)


# ─────────────────────────────────────────────
#  CLAUDE API COMMENTARY
# ─────────────────────────────────────────────
GEMINI_API_KEY = "AIzaSyA2qoTCron9B6eW3SNZ5YpQI2znJIjoCxw"
commentary_text   = ""
last_commentary_time = 0
commentary_lock   = threading.Lock()


def call_claude_api(prompt):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
    headers = {"Content-Type": "application/json"}
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": 60}
    }).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            print(f"[COMMENTARY] {text}")
            return text
    except Exception as e:
        print(f"Gemini API Error: {e}")
        return ""


def trigger_commentary(event_type, player, extra=""):
    global last_commentary_time
    
    # Only call API if 5 seconds have passed
    now = time.time()
    if now - last_commentary_time < 5:
        return
    last_commentary_time = now
    
    color_name = COLOR_NAMES[player]
    prompts = {
        "kill":   f"In a Ludo game, {color_name} just captured an opponent's token! Give one short, exciting commentary sentence (max 12 words).",
        "home":   f"In a Ludo game, {color_name} just sent a token home to win! Give one short celebratory sentence (max 12 words).",
        "six":    f"In a Ludo game, {color_name} rolled a six! Give one short energetic sentence (max 10 words).",
        "safe":   f"In a Ludo game, {color_name}'s token just reached a safe spot. Give one short sentence (max 10 words).",
        "winner": f"In a Ludo game, {color_name} has won first place! Give one short victory sentence (max 12 words).",
        "move":   f"In a Ludo game, {color_name} made a smart strategic move. Give one short comment (max 10 words).",
    }
    prompt = prompts.get(event_type, f"{color_name} made a move. Comment in one short sentence.")

    def worker():
        global commentary_text
        text = call_claude_api(prompt)
        print(f"[COMMENTARY] '{text}'")
        if text:
            with commentary_lock:
                commentary_text = text

    t = threading.Thread(target=worker, daemon=True)
    t.start()


def draw_commentary():
    with commentary_lock:
        text = commentary_text
    if text:
        words  = text.split()
        lines  = []
        line   = ""
        for w in words:
            if len(line) + len(w) + 1 <= 42:
                line = (line + " " + w).strip()
            else:
                lines.append(line)
                line = w
        if line:
            lines.append(line)

        # Draw a dark background strip so text is readable
        bar_height = len(lines[:3]) * 14 + 6
        y_start = 635
        pygame.draw.rect(screen, (20, 20, 20), (0, 625, 680, 75))
        for i, ln in enumerate(lines[:3]):
            surf = SMALL_FONT.render(ln, True, (255, 255, 0))   # yellow = readable
            screen.blit(surf, (10, y_start + i * 14))
# ─────────────────────────────────────────────
#  UTILITY-BASED AGENT
# ─────────────────────────────────────────────
TURN_COLORS_RGB = [(220,50,50),(50,200,50),(220,200,50),(50,130,220)]
TURN_CORNERS = [
    (25, 570),   # Red   – bottom-left home
    (25,  30),   # Green – top-left home
    (575,  30),   # Yellow– top-right home
    (575, 570),   # Blue  – bottom-right home
]

def draw_turn_indicator():
    cx, cy = TURN_CORNERS[currentPlayer]
    pygame.draw.circle(screen, (255, 255, 255), (cx, cy), 8)
    pygame.draw.circle(screen, TURN_COLORS_RGB[currentPlayer], (cx, cy), 8, 2)

class UtilityBasedAgent:
    def __init__(self):
        self.utility = {
            'kill':        50,
            'winner_path': 30,
            'safe_spot':   15,
            'open_home':   20,
            'forward':      3,
            'threatened':  -10,
            'stuck':      -100,
        }

    def calculate_utility(self, percept):
        return self.utility.get(percept, 0)

    def _score_token(self, player, t, dice_value):
        pos      = tuple(position[player][t])
        step     = PATH_LOOKUP[player].get(pos, 0)
        score    = 0
        sim_step = step + dice_value

        if 1 <= sim_step <= len(PATH[player]):
            sim_pos = PATH[player][sim_step - 1]
            if sim_pos not in SAFE:
                for opp in range(4):
                    if opp == player:
                        continue
                    for tok in position[opp]:
                        if tuple(tok) == sim_pos and tok not in HOME[opp]:
                            score += self.calculate_utility('kill')

        if 1 <= sim_step <= len(PATH[player]):
            if PATH[player][sim_step - 1] in SAFE:
                score += self.calculate_utility('safe_spot')

        if position[player][t] in winner_path[player]:
            score += self.calculate_utility('winner_path') + step

        if position[player][t] in HOME[player] and dice_value == 6:
            score += self.calculate_utility('open_home')

        score += step * self.calculate_utility('forward')

        for opp in range(4):
            if opp == player:
                continue
            for tok in position[opp]:
                opp_pos  = tuple(tok)
                opp_step = PATH_LOOKUP[opp].get(opp_pos, 0)
                if opp_step > 0 and opp_pos not in SAFE and pos not in SAFE and step > 0:
                    score += self.calculate_utility('threatened') // 2

        return score

    def select_action(self, player, dice_value):
        candidates = []
        for t in range(len(position[player])):
            if position[player][t] == WINNER[player]:
                continue
            if position[player][t] in HOME[player] and dice_value != 6:
                continue
            if not is_possible(player, t):
                continue
            candidates.append(t)

        if not candidates:
            return None

        if dice_value == 6:
            for t in candidates:
                pos      = tuple(position[player][t])
                step     = PATH_LOOKUP[player].get(pos, 0)
                sim_step = step + 6
                if 1 <= sim_step <= len(PATH[player]):
                    sim_pos = PATH[player][sim_step - 1]
                    if sim_pos not in SAFE:
                        for opp in range(4):
                            if opp == player:
                                continue
                            for tok in position[opp]:
                                if tuple(tok) == sim_pos and tok not in HOME[opp]:
                                    return t

            for t in candidates:
                if position[player][t] in HOME[player]:
                    return t

        return max(candidates, key=lambda t: self._score_token(player, t, dice_value))

    def act(self, player, dice_value):
        return self.select_action(player, dice_value)


utility_agent = UtilityBasedAgent()


# ─────────────────────────────────────────────
#  DQN
# ─────────────────────────────────────────────

NUM_ACTIONS = 4

class QNetwork(nn.Module):
    def __init__(self):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(16, 64)
        self.fc2 = nn.Linear(64, NUM_ACTIONS)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


r_q_network = QNetwork()
g_q_network = QNetwork()
y_q_network = QNetwork()
b_q_network = QNetwork()

r_model_path = 'r_ludo_q_network.pth'
g_model_path = 'g_ludo_q_network.pth'
y_model_path = 'y_ludo_q_network.pth'
b_model_path = 'b_ludo_q_network.pth'

if os.path.exists(r_model_path):
    r_q_network.load_state_dict(torch.load(r_model_path))
if os.path.exists(g_model_path):
    g_q_network.load_state_dict(torch.load(g_model_path))
if os.path.exists(y_model_path):
    y_q_network.load_state_dict(torch.load(y_model_path))
if os.path.exists(b_model_path):
    b_q_network.load_state_dict(torch.load(b_model_path))

r_optimizer = optim.Adam(r_q_network.parameters(), lr=0.001)
g_optimizer = optim.Adam(g_q_network.parameters(), lr=0.001)
y_optimizer = optim.Adam(y_q_network.parameters(), lr=0.001)
b_optimizer = optim.Adam(b_q_network.parameters(), lr=0.001)

criterion = nn.MSELoss()

epsilon       = 1.0
epsilon_min   = 0.05
epsilon_decay = 0.98
game_count    = 0


def preprocess_state(state):
    steps = []
    for p in range(4):
        for t in range(4):
            pos     = tuple(state['positions'][p][t])
            pos_list = state['positions'][p][t]
            if pos_list in HOME[p]:
                step = 0
            elif pos_list == WINNER[p]:
                step = PATH_LENGTH
            else:
                step = PATH_LOOKUP[p].get(pos, 0)
            steps.append(step / PATH_LENGTH)
    return steps


def choose_action(state, q_network, eps=0.1):
    if random.random() < eps:
        return random.choice([0, 1, 2, 3])
    else:
        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float32)
            q_values     = q_network(state_tensor)
            return torch.argmax(q_values).item()


# ─────────────────────────────────────────────
#  REWARD HELPERS
# ─────────────────────────────────────────────

def all_in_winner_rank(player):
    return all(pos == WINNER[player] for pos in position[player])

def token_reached_winner_rank(player, token_index):
    return position[player][token_index] == WINNER[player]

def token_on_winner_path(player, token_index):
    return position[player][token_index] in winner_path[player]

def token_reached_safe_spot(player, token_index):
    return tuple(position[player][token_index]) in SAFE

def token_left_home(player, token_index):
    return position[player][token_index] not in HOME[player]

def token_moved_forward(old_state, new_state, player, token_index):
    old_pos  = tuple(old_state['positions'][player][token_index])
    new_pos  = tuple(new_state['positions'][player][token_index])
    old_step = PATH_LOOKUP[player].get(old_pos, 0)
    new_step = PATH_LOOKUP[player].get(new_pos, 0)
    return new_step > old_step


def calculate_reward(old_state, new_state, action_taken, killed, winnerRank, old_winner_rank, player):
    reward = 0
    if all_in_winner_rank(player):
        reward += 100
    elif token_reached_winner_rank(player, action_taken):
        reward += 50
    if token_on_winner_path(player, action_taken):
        reward += 25
    if killed:
        reward += 20
    if token_reached_safe_spot(player, action_taken):
        reward += 10
    if token_left_home(player, action_taken):
        reward += 5
    if token_moved_forward(old_state, new_state, player, action_taken):
        reward += 1
    if old_state == new_state:
        reward -= 100
    return reward


# ─────────────────────────────────────────────
#  DISPLAY
# ─────────────────────────────────────────────

def show_token(x, y):
    screen.fill((0, 0, 0))
    screen.blit(board, (0, 0))
    for i in SAFE[4:]:
        screen.blit(star, i)
    for i in range(len(position)):
        for j in position[i]:
            screen.blit(color[i], j)
    screen.blit(DICE[number - 1], DicePosition)
    if position[x][y] == WINNER[x]:
        winnerSound.play()
    else:
        tokenSound.play()
    for i in range(len(winnerRank)):
        rank = FONT.render(f'Position :{i+1}.', True, (0, 0, 0))
        screen.blit(rank, (600, 85 + (40 * i)))
        screen.blit(color[winnerRank[i]], (620, 75 + (40 * i)))
    draw_turn_indicator()  
    draw_commentary()
    pygame.display.update()
    time.sleep(0.2)


def show_all():
    for i in SAFE[4:]:
        screen.blit(star, i)
    for i in range(len(position)):
        for j in position[i]:
            screen.blit(color[i], j)
    screen.blit(DICE[number - 1], DicePosition)
    for i in range(len(winnerRank)):
        rank = FONT.render(f'{i+1}.', True, (0, 0, 0))
        screen.blit(rank, (600, 85 + (40 * i)))
        screen.blit(color[winnerRank[i]], (620, 75 + (40 * i)))
    draw_turn_indicator()  
    draw_commentary()


# ─────────────────────────────────────────────
#  GAME LOGIC
# ─────────────────────────────────────────────

def is_possible(x, y):
    if position[x][y] in WINNER:
        return False
    # Red: winner path UP along x=284 (y decreasing toward 330)
    if (position[x][y][0] == 284 and position[x][y][1] >= 368 and x == 0) \
            and (position[x][y][1] - 38 * number < WINNER[0][1]):
        return False
    # Green: winner path RIGHT along y=284 (x increasing toward 240)
    elif (position[x][y][1] == 284 and position[x][y][0] <= 202 and x == 1) \
            and (position[x][y][0] + 38 * number > WINNER[1][0]):
        return False
    # Yellow: winner path DOWN along x=284 (y increasing toward 240)
    elif (position[x][y][0] == 284 and position[x][y][1] <= 202 and x == 2) \
            and (position[x][y][1] + 38 * number > WINNER[2][1]):
        return False
    # Blue: winner path LEFT along y=284 (x decreasing toward 330)
    elif (position[x][y][1] == 284 and position[x][y][0] >= 368 and x == 3) \
            and (position[x][y][0] - 38 * number < WINNER[3][0]):
        return False
    return True


def move_token(x, y):
    global currentPlayer, diceRolled, playerKilled
    playerKilled = False

    # ── Open from home on 6 ──
    if position[x][y] in HOME[currentPlayer] and number == 6:
        position[x][y] = list(SAFE[currentPlayer])
        tokenSound.play()
        diceRolled = False

    elif position[x][y] not in HOME[currentPlayer]:
        diceRolled = False
        if not number == 6:
            currentPlayer = (currentPlayer + 1) % 4

        for i in range(number):
            # Red: winner path moves right along y=284
            if (position[x][y][0] == 284 and position[x][y][1] >= 368 and x == 0) \
                    and (position[x][y][1] - 38 >= WINNER[0][1]):
                position[x][y][1] -= 38

            # Green: RIGHT along y=284
            elif (position[x][y][1] == 284 and position[x][y][0] <= 202 and x == 1) \
                    and (position[x][y][0] + 38 <= WINNER[1][0]):
                position[x][y][0] += 38

            # Yellow: DOWN along x=284
            elif (position[x][y][0] == 284 and position[x][y][1] <= 202 and x == 2) \
                    and (position[x][y][1] + 38 <= WINNER[2][1]):
                position[x][y][1] += 38

            # Blue: LEFT along y=284
            elif (position[x][y][1] == 284 and position[x][y][0] >= 368 and x == 3) \
                    and (position[x][y][0] - 38 >= WINNER[3][0]):
                position[x][y][0] -= 38

            else:
                if (position[x][y][1] == 240 and position[x][y][0] < 202) \
                        or (position[x][y][1] == 240 and 368 <= position[x][y][0] < 558):
                    position[x][y][0] += 38
                elif (position[x][y][0] == 12 and position[x][y][1] > 240):
                    position[x][y][1] -= 44
                elif (position[x][y][1] == 328 and 12 < position[x][y][0] <= 202) \
                        or (position[x][y][1] == 328 and 368 < position[x][y][0]):
                    position[x][y][0] -= 38
                elif (position[x][y][0] == 558 and position[x][y][1] < 328):
                    position[x][y][1] += 44
                elif (position[x][y][0] == 240 and 12 < position[x][y][1] <= 202) \
                        or (position[x][y][0] == 240 and 368 < position[x][y][1]):
                    position[x][y][1] -= 38
                elif (position[x][y][1] == 12 and 240 <= position[x][y][0] < 328):
                    position[x][y][0] += 44
                elif (position[x][y][0] == 328 and position[x][y][1] < 202) \
                        or (position[x][y][0] == 328 and 368 <= position[x][y][1] < 558):
                    position[x][y][1] += 38
                elif (position[x][y][1] == 558 and position[x][y][0] > 240):
                    position[x][y][0] -= 44
                else:
                    for jmp in jump:
                        if position[x][y] == list(jmp):
                            position[x][y] = list(jump[jmp])
                            break
                show_token(x, y)

        if tuple(position[x][y]) not in SAFE:
            for i in range(len(position)):
                for j in range(len(position[i])):
                    if position[i][j] == position[x][y] and i != x:
                        position[i][j] = list(HOME[i][j])
                        killSound.play()
                        playerKilled = True
                        currentPlayer = x
                        trigger_commentary("kill", x)


def check_winner():
    global currentPlayer
    if currentPlayer not in winnerRank:
        for i in position[currentPlayer]:
            if i != WINNER[currentPlayer]:
                return
        winnerRank.append(currentPlayer)
        trigger_commentary("winner", currentPlayer)
    else:
        currentPlayer = (currentPlayer + 1) % 4


def re_initialize():
    global number, currentPlayer, playerKilled, diceRolled, winnerRank
    global HOME, SAFE, DicePosition, position, jump, WINNER, commentary_text
    number        = 1
    currentPlayer = 0
    playerKilled  = False
    diceRolled    = False
    winnerRank    = []
    commentary_text = ""

    HOME = [[[68, 437],  [145, 437], [68, 514],  [145, 514]],
            [[68, 67],   [145, 67],  [68, 144],  [145, 144]],
            [[440, 67],  [518, 67],  [440, 144], [518, 144]],
            [[440, 437], [518, 437], [440, 514], [518, 514]]]
    SAFE = [(50, 240), (328, 50), (520, 328), (240, 520),
            (88, 328), (240, 88), (482, 240), (328, 482)]
    DicePosition = (259, 259)
    position = [[[68, 437],  [145, 437], [68, 514],  [145, 514]],
                [[68, 67],   [145, 67],  [68, 144],  [145, 144]],
                [[440, 67],  [518, 67],  [440, 144], [518, 144]],
                [[440, 437], [518, 437], [440, 514], [518, 514]]]
    jump   = {(202, 240): (240, 202), (328, 202): (368, 240),
              (368, 328): (328, 368), (240, 368): (202, 328)}
    WINNER = [[284, 330], [240, 284], [284, 240], [330, 284]]


old_winner_rank = []

# ─────────────────────────────────────────────
#  GAME MODE SELECTION SCREEN
# ─────────────────────────────────────────────

game_type = None
options = ["1 - All AI", "2 - 1 Human + 3 AI", "3 - 2 Human + 2 AI", "4 - 3 Human + 1 AI"]

while game_type is None:
    screen.fill((30, 30, 30))
    screen.blit(board, (0, 0))
    overlay = pygame.Surface((680, 700), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 180))
    screen.blit(overlay, (0, 0))

    title = FONT.render("Select Game Mode", True, (255, 255, 255))
    screen.blit(title, (340 - title.get_width() // 2, 200))

    button_rects = []
    for i, label in enumerate(options):
        rect = pygame.Rect(190, 260 + i * 65, 300, 48)
        button_rects.append(rect)
        pygame.draw.rect(screen, (70, 130, 180), rect, border_radius=8)
        pygame.draw.rect(screen, (255, 255, 255), rect, 2, border_radius=8)
        txt = FONT.render(label, True, (255, 255, 255))
        screen.blit(txt, (rect.centerx - txt.get_width() // 2,
                          rect.centery - txt.get_height() // 2))

    pygame.display.update()

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            exit()
        if event.type == pygame.KEYUP and event.key == K_ESCAPE:
            pygame.quit()
            exit()
        if event.type == pygame.MOUSEBUTTONUP:
            for i, rect in enumerate(button_rects):
                if rect.collidepoint(pygame.mouse.get_pos()):
                    game_type = i + 1

# ─────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────

running = True
while running:

    screen.fill((0, 0, 0))
    screen.blit(board, (0, 0))

    check_winner()

    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYUP and event.key == K_ESCAPE):
            running = False

        if event.type == pygame.MOUSEBUTTONUP and game_type != 1:
            coordinate = pygame.mouse.get_pos()

            human_turn = (
                game_type == 2 and currentPlayer == 0 or
                game_type == 3 and currentPlayer in [0, 1] or
                game_type == 4 and currentPlayer in [0, 1, 2]
            )
            if not human_turn:
                pass
            else:
                dx, dy = DicePosition
                if not diceRolled and dy <= coordinate[1] <= dy + 49 and dx <= coordinate[0] <= dx + 49:
                    number = random.randint(1, 6)
                    diceSound.play()
                    if number == 6:
                        trigger_commentary("six", currentPlayer)
                    flag = True
                    for i in range(len(position[currentPlayer])):
                        if position[currentPlayer][i] not in HOME[currentPlayer] \
                                and is_possible(currentPlayer, i):
                            flag = False
                    if (flag and number == 6) or not flag:
                        diceRolled = True
                    else:
                        currentPlayer = (currentPlayer + 1) % 4

                elif diceRolled:
                    for j in range(len(position[currentPlayer])):
                        if position[currentPlayer][j][0] <= coordinate[0] <= position[currentPlayer][j][0] + 31 \
                                and position[currentPlayer][j][1] <= coordinate[1] <= position[currentPlayer][j][1] + 31:
                            move_token(currentPlayer, j)
                            break

    # ── AI TURN ──
    is_ai_turn = (
        game_type == 1 or
        (game_type == 2 and currentPlayer != 0) or
        (game_type == 3 and currentPlayer not in [0, 1]) or
        (game_type == 4 and currentPlayer not in [0, 1, 2])
    )

    if is_ai_turn:

        if not diceRolled:
            number = random.randint(1, 6)
            diceSound.play()
            if number == 6:
                trigger_commentary("six", currentPlayer)

            flag = True
            for i in range(len(position[currentPlayer])):
                if position[currentPlayer][i] not in HOME[currentPlayer] \
                and is_possible(currentPlayer, i) \
                and position[currentPlayer][i] != WINNER[currentPlayer]:
                    flag = False

            if not flag:
                diceRolled = True
            elif number == 6:
                diceRolled = True
            else:
                currentPlayer = (currentPlayer + 1) % 4
                pygame.time.delay(400)

        elif diceRolled:

            old_state = {'positions': [list(p) for p in position]}
            old_state_processed = preprocess_state(old_state)
            acting_player = currentPlayer

            networks   = [r_q_network, g_q_network, y_q_network, b_q_network]
            optimizers = [r_optimizer, g_optimizer, y_optimizer, b_optimizer]
            q_network  = networks[currentPlayer]
            optimizer  = optimizers[currentPlayer]

            # ── DECISION: UtilityBasedAgent first, DQN as fallback ──
            rule_action = utility_agent.act(currentPlayer, number)

            if rule_action is not None:
                action = rule_action
                trigger_commentary("move", currentPlayer)
            else:
                action = choose_action(old_state_processed, q_network, eps=epsilon)

            # Validate — retrain DQN if invalid
            max_retries = 50
            retry_count = 0
            while (
                (position[currentPlayer][action] in HOME[currentPlayer] and number != 6)
                or not is_possible(currentPlayer, action)
                or position[currentPlayer][action] == WINNER[currentPlayer]
                or (position[currentPlayer][action] in winner_path[currentPlayer]
                    and number == 6
                    and position[currentPlayer][action] not in HOME[currentPlayer])
            ):
                retry_count += 1
                if retry_count >= max_retries:
                    found = False
                    for t in range(4):
                        if position[currentPlayer][t] in HOME[currentPlayer] and number == 6:
                            action = t
                            found = True
                            break
                        if position[currentPlayer][t] not in HOME[currentPlayer] \
                                and is_possible(currentPlayer, t) \
                                and position[currentPlayer][t] != WINNER[currentPlayer]:
                            action = t
                            found = True
                            break
                    if not found:
                        diceRolled = False
                        currentPlayer = (currentPlayer + 1) % 4
                    break

                reward = -10
                q_values      = q_network(torch.tensor(old_state_processed, dtype=torch.float32)).unsqueeze(0)
                next_q_values = q_network(torch.tensor(old_state_processed, dtype=torch.float32)).unsqueeze(0)
                max_next_q    = torch.max(next_q_values).item()
                target_q      = q_values.clone()
                target_q[0][action] = reward + 0.9 * max_next_q
                loss = criterion(q_values, target_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                action = choose_action(old_state_processed, q_network, eps=epsilon)

                flag_two = all(
                    position[currentPlayer][i] in winner_path[currentPlayer]
                    for i in range(len(position[currentPlayer]))
                )
                if flag_two and number == 6:
                    break

            move_token(currentPlayer, action)

            new_state = {'positions': [list(p) for p in position]}
            new_state_processed = preprocess_state(new_state)

            if token_reached_winner_rank(acting_player, action):
                trigger_commentary("home", acting_player)
            elif token_reached_safe_spot(acting_player, action):
                trigger_commentary("safe", acting_player)

            reward = calculate_reward(
                old_state, new_state, action,
                playerKilled, winnerRank, old_winner_rank, acting_player
            )

            q_values      = q_network(torch.tensor(old_state_processed, dtype=torch.float32)).unsqueeze(0)
            next_q_values = q_network(torch.tensor(new_state_processed, dtype=torch.float32)).unsqueeze(0)
            max_next_q    = torch.max(next_q_values).item()
            target_q      = q_values.clone()
            target_q[0][action] = reward + 0.9 * max_next_q
            loss = criterion(q_values, target_q)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    old_winner_rank = winnerRank.copy()

    # ── Game over ──
    if len(winnerRank) >= 3:
        game_count += 1
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        print(f"Game {game_count} ended. Epsilon: {epsilon:.4f}")

        torch.save(r_q_network.state_dict(), r_model_path)
        torch.save(g_q_network.state_dict(), g_model_path)
        torch.save(y_q_network.state_dict(), y_model_path)
        torch.save(b_q_network.state_dict(), b_model_path)

        screen.fill((30, 30, 30))
        title_font = pygame.font.Font('freesansbold.ttf', 40)
        rank_font  = pygame.font.Font('freesansbold.ttf', 26)
        MEDAL      = ['1st Place', '2nd Place', '3rd Place']
        COLORS_RGB = [(220, 80, 80), (80, 200, 80), (220, 200, 60), (80, 160, 220)]

        t = title_font.render("GAME OVER", True, (255, 255, 255))
        screen.blit(t, (340 - t.get_width() // 2, 80))

        for i, p in enumerate(winnerRank):
            label = rank_font.render(f"{MEDAL[i]}  {COLOR_NAMES[p]}", True, COLORS_RGB[p])
            screen.blit(label, (340 - label.get_width() // 2, 200 + i * 70))

        fourth = [p for p in range(4) if p not in winnerRank][0]
        last = rank_font.render(f"4th Place  {COLOR_NAMES[fourth]}", True, (150, 150, 150))
        screen.blit(last, (340 - last.get_width() // 2, 200 + 3 * 70))

        note = FONT.render("Press any key to exit", True, (180, 180, 180))
        screen.blit(note, (340 - note.get_width() // 2, 560))

        pygame.display.update()

        waiting = True
        while waiting:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    waiting = False
                if event.type == pygame.KEYDOWN:
                    waiting = False
        running = False
        continue

    show_all()
    pygame.display.update()
    pygame.time.delay(1000)

# ─────────────────────────────────────────────
#  SAVE MODELS
# ─────────────────────────────────────────────

print("Saving models...")
torch.save(r_q_network.state_dict(), r_model_path)
torch.save(g_q_network.state_dict(), g_model_path)
torch.save(y_q_network.state_dict(), y_model_path)
torch.save(b_q_network.state_dict(), b_model_path)

pygame.quit()