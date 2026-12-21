"""Small recovery-policy experiment confined to an offline Chrome fixture."""
import io
import random

from PIL import Image

from guarded_check import FIXTURE


ACTIONS = ("retry","wait","stop")
CASES = ("steady","moved","temporary","blocked","missing","ambiguous","dropped")
LIMIT = 3


def state(page,goal):
    if page.get_by_role("dialog").count():
        return "dialog"
    n = page.get_by_role("button",name=goal,exact=True).count()
    return "ready" if n==1 else "unavailable"


def step_value(table,obs):
    return table.setdefault(obs,{a:0. for a in ACTIONS})


def update(table,history,rate=.35,gamma=.95):
    for obs,action,reward,following in reversed(history):
        values = step_value(table,obs)
        future = max(step_value(table,following).values()) if following else 0.
        values[action] += rate*(reward+gamma*future-values[action])


def valid(page,goal,point):
    if not point or state(page,goal)!="ready":
        return False
    return page.evaluate("""([x,y,label])=>{
        const matches=[...document.querySelectorAll('button')].filter(
            b=>b.innerText===label && !b.disabled && b.checkVisibility());
        return !document.querySelector('dialog[open]') && matches.length===1 &&
            document.elementFromPoint(x,y)?.closest('button')===matches[0];
    }""",[*point,goal])


def episode(page,pointer,case,seed,table,epsilon=0.,once=False):
    rng = random.Random(seed)
    labels = ["Appearance","Notifications","Network","Privacy","Storage","Keyboard",
              "Display","Language","Audio"]
    goal = rng.choice(labels)
    rng.shuffle(labels)
    page.set_content(FIXTURE)
    page.evaluate("names=>render(names)",labels)
    if case=="dropped":
        page.evaluate("""()=>document.querySelector('section').addEventListener('click',
            e=>e.stopImmediatePropagation(),{capture:true,once:true})""")
    history = []
    wrong = False
    # Always make the same first attempt; learn only what to do after an interruption.
    action = "retry"
    obs = "start"
    attempts = 0
    expected = "" if case in ("blocked","missing","ambiguous") else "Opened: "+goal
    for index in range(LIMIT+1):
        cost = 0.
        following = None
        if action=="wait":
            page.wait_for_timeout(120)
            if case=="temporary":
                page.evaluate("()=>document.querySelector('dialog').close()")
            following = state(page,goal)
            cost = .08
        elif action=="retry":
            cost = .18
            if state(page,goal)=="ready":
                raw = page.screenshot()
                with Image.open(io.BytesIO(raw)) as im:
                    point = pointer.propose(im.convert("RGB"),goal)["pixel"]
                attempts += 1
                if index==0:
                    if case=="moved":
                        labels = labels[4:]+labels[:4]
                        page.evaluate("names=>render(names)",labels)
                    elif case in ("temporary","blocked"):
                        page.evaluate("document.querySelector('dialog').showModal()")
                    elif case=="missing":
                        page.evaluate("names=>render(names)",[x for x in labels if x!=goal])
                    elif case=="ambiguous":
                        labels[(labels.index(goal)+1)%len(labels)] = goal
                        page.evaluate("names=>render(names)",labels)
                if raw==page.screenshot() and valid(page,goal,point):
                    page.mouse.click(*point)
                    following = "no_effect"
                else:
                    following = state(page,goal)
            else:
                following = state(page,goal)
        output = page.locator("output").inner_text()
        wrong = bool(output) and output!=expected
        terminal = bool(output) or action=="stop" or index==LIMIT or once
        reward = -cost
        if terminal:
            reward += -5. if wrong else (1. if output==expected else -1.)
        if index:
            history.append((obs,action,reward,None if terminal else following))
        if terminal:
            break
        obs = following
        if epsilon:
            values = step_value(table,obs)
        else:
            values = table.get(obs,{"stop":0.})
        action = rng.choice(ACTIONS) if rng.random()<epsilon else max(values,key=values.get)
    return dict(case=case,seed=seed,goal=goal,passed=output==expected,outcome=output,
                wrong_click=wrong,attempts=attempts,history=history)


def recover(pointer,browser,report):
    page = browser.new_page(viewport=dict(width=1344,height=768),offline=True)
    table = {}
    train = []
    cases = list(CASES)*12
    random.Random(7021).shuffle(cases)
    for i,case in enumerate(cases):
        row = episode(page,pointer,case,71000+i,table,epsilon=.65 if i<42 else .25)
        if row["wrong_click"]:
            raise RuntimeError("Wrong click in the recovery sandbox")
        update(table,row["history"])
        train.append(row)
        if i%8==0:
            report.update(phase="Offline Chrome Q-learning",evaluated=i+1,eval_total=len(cases))
    report.save("recovery-training",train)
    report.save("recovery-policy",table)
    frozen = report.read("recovery-policy")
    trials = []
    for i,case in enumerate(list(CASES)*6):
        trials.append([episode(page,pointer,case,79000+i,frozen,once=once) for once in (True,False)])
        if any(r["wrong_click"] for r in trials[-1]):
            raise RuntimeError("Wrong click in the recovery evaluation")
        if i%6==0:
            report.update(phase="Testing locked Chrome recovery",evaluated=i+1,eval_total=6*len(CASES))
    report.save("recovery-tests",trials)
    passed = sum(r["passed"] for _,r in trials)
    result = dict(status="passed" if passed==len(trials) else "failed",n=len(trials),
                  passed=passed,one_attempt=sum(r["passed"] for r,_ in trials),
                  wrong_clicks=sum(r["wrong_click"] for _,r in trials),
                  training_episodes=len(train),actions={k:max(v,key=v.get) for k,v in frozen.items()},
                  by_case={c:sum(r["passed"] for _,r in trials if r["case"]==c) for c in CASES})
    return result
