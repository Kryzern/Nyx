"""Separate planning baseline for the existing offline 2048 UI; never reads game internals."""
from functools import lru_cache
import json
from pathlib import Path
import re
import time

from playwright.sync_api import sync_playwright


RESULTS = Path(__file__).resolve().parents[1]/"results"
DIRECTIONS = ("Down","Left","Right","Up")


@lru_cache(maxsize=8192)
def compressed(line):
    nonempty = [v for v in line if v]
    result, gain = [], 0
    while nonempty:
        first = nonempty.pop(0)
        if nonempty and first == nonempty[0]:
            first += nonempty.pop(0)
            gain += first
        result.append(first)
    return tuple(result)+(0,)*(4-len(result)),gain


def candidate(board, direction):
    output, gain = list(board), 0
    for i in range(4):
        indices = list(range(i,16,4)) if direction in ("Up","Down") else list(range(4*i,4*i+4))
        if direction in ("Down","Right"):
            indices.reverse()
        values, earned = compressed(tuple(board[j] for j in indices))
        gain += earned
        for j,v in zip(indices,values):
            output[j] = v
    return tuple(output), gain


def value(board):
    # Keep a monotone gradient toward one corner and reward free space.
    path = (12,13,14,15,11,10,9,8,4,5,6,7,3,2,1,0)
    return sum(board[j]*.74**i for i,j in enumerate(path)) + 2*board.count(0)


@lru_cache(maxsize=65000)
def plan(board, depth=2):
    best, action = -float("inf"), None
    for direction in DIRECTIONS:
        after, gain = candidate(board,direction)
        if after == board:
            continue
        if depth:
            total = 0
            for i,v in enumerate(after):
                if not v:
                    for tile,prob in ((2,.9),(4,.1)):
                        future = after[:i]+(tile,)+after[i+1:]
                        total += prob*plan(future,depth-1)[0]
            score = gain+.98*total/after.count(0)
        else:
            score = gain+value(after)
        if score > best:
            best, action = score,direction
    return (best,action) if action else (-1000,None)


def play(page, folder):
    game = RESULTS/"game2048.html"
    page.goto(game.as_uri())
    trace = []
    for turn in range(41):
        score,tile,moves = map(int,re.fullmatch(
            r"2048 score=(\d+) max=(\d+) moves=(\d+)",page.title()).groups())
        if score>=300 or turn==40:
            break
        cells = page.get_by_role("gridcell").all_inner_texts()
        if len(cells)!=16 or moves!=turn or page.url!=game.as_uri():
            raise RuntimeError("Unexpected board or unverified input")
        board = tuple(int(v or 0) for v in cells)
        _, action = plan(board)
        if not action:
            break
        trace.append(dict(board=board,move=action,score=score))
        page.keyboard.press("Arrow"+action)
    page.screenshot(path=str(folder/"final.png"))
    return dict(policy="two-ply expectimax + accessible cells, no Holo",score=score,
                tile=tile,attempts=len(trace),moves=moves,passed=score>=300,trace=trace)


if __name__=="__main__":
    folder = RESULTS/"nyx_ground"/("planner-"+str(time.time_ns()))
    folder.mkdir()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome",headless=True)
        result = play(browser.new_page(viewport=dict(width=640,height=704),offline=True),folder)
        browser.close()
    (folder/"result.json").write_text(json.dumps(result))
    print(folder,{k:v for k,v in result.items() if k!="trace"})
