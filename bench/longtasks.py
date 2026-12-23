"""About thirty longer jobs for the whole of Nyx, in offline sites (bench/world) and a file sandbox.

Modelled on OSWorld's mix (web apps, office work, files, several apps at once) and on what Ethan really asked Nyx for.
They are ours, not OSWorld's: the scores don't compare with OSWorld numbers. Every check reads the site's own state or
the answer Nyx gave; nothing is judged by eye.

  python bench/longtasks.py --self-check                 each check accepts the reference and refuses doing nothing
  python bench/longtasks.py --label a --set dev          the tasks fixes are made on
  python bench/longtasks.py --label a --set held         kept for scoring: don't read their logs to fix things
"""
import argparse
from collections import Counter
import copy
import http.server
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/"nyx")]
OUT = Path(os.environ.get("SLIP_LONG_OUT", "D:/nyx_data/longtasks"))
STATE = {}


class Site(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?")[0].strip("/")
        if path.startswith("state/"):
            return self.reply(json.dumps(STATE.get(path[6:], {})).encode(), "application/json")
        file = HERE/"world"/Path(path).name
        if not file.is_file():
            return self.reply(b"not found", "text/plain", 404)
        self.reply(file.read_bytes(), {".js": "text/javascript", ".css": "text/css"}.get(file.suffix, "text/html"))

    def do_POST(self):
        STATE[self.path.strip("/")[6:]] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.reply(b"{}", "application/json")

    def reply(self, body, kind, code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind+"; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


# ---------------------------------------------------------------- the world
def shop():
    r, out = random.Random(7), []

    def p(name, cat, price, rating, reviews, stock=True, **specs):
        out.append(dict(id=f"a{len(out)+1}", name=name, cat=cat, price=price, rating=rating, reviews=reviews, stock=stock, specs=specs))
    for n, pr, ra, rv, st, wl, hs in (("Corvid K65 Keyboard", 89.0, 4.7, 812, 1, "Yes", "Yes"), ("Tern TKL Keyboard", 99.5, 4.8, 95, 1, "No", "Yes"),
            ("Heron Pro Keyboard", 149.0, 4.9, 2210, 1, "Yes", "Yes"), ("Plover 60 Keyboard", 59.0, 4.3, 640, 1, "Yes", "No"),
            ("Kestrel Keyboard", 79.0, 4.9, 57, 0, "Yes", "Yes"), ("Wren Mini Keyboard", 45.0, 4.0, 1500, 1, "No", "No"),
            ("Dunlin Office Keyboard", 25.0, 3.9, 3100, 1, "No", "No"), ("Osprey Split Keyboard", 119.0, 4.6, 402, 1, "Yes", "No"),
            ("Swift Low Profile Keyboard", 109.0, 4.5, 288, 1, "Yes", "Yes"), ("Merlin Keyboard", 95.0, 4.4, 77, 1, "Yes", "Yes"),
            ("Avocet Keyboard", 72.0, 4.2, 210, 1, "No", "Yes"), ("Curlew Keyboard", 135.0, 4.7, 90, 1, "Yes", "Yes")):
        p(n, "Keyboards", pr, ra, rv, bool(st), Wireless=wl, **{"Hot-swappable": hs, "Layout": r.choice(["ISO", "ANSI"])})
    for n, pr, ra, rv, st in (("Falcon M1 Mouse", 69.0, 4.6, 5210, 1), ("Lynx Light Mouse", 159.0, 4.8, 3105, 1), ("Otter Mouse", 29.0, 4.1, 4800, 1),
            ("Panther X Mouse", 229.0, 4.9, 9120, 1), ("Shrew Travel Mouse", 19.0, 3.8, 960, 1), ("Badger Trackball Mouse", 89.0, 4.4, 730, 1),
            ("Vole Silent Mouse", 35.0, 4.3, 2300, 1), ("Stoat Mouse", 129.0, 4.7, 7015, 0), ("Marten Mouse", 99.0, 4.5, 1210, 1), ("Hare Mouse", 55.0, 4.2, 840, 1)):
        p(n, "Mice", pr, ra, rv, bool(st), Weight=f"{r.randint(48, 110)} g")
    for n, pr, ra, rv in (("Brook Steel Water Bottle 750 ml", 24.0, 4.6, 990), ("Rill Water Bottle 500 ml", 14.0, 4.1, 410), ("Fjord Insulated Water Bottle 1 l", 39.0, 4.9, 2050),
            ("Tarn Water Bottle 600 ml", 28.0, 4.8, 640), ("Beck Kids Water Bottle", 12.0, 4.4, 300), ("Loch Glass Water Bottle", 22.0, 4.2, 150)):
        p(n, "Bottles", pr, ra, rv, Material=r.choice(["Steel", "Glass"]))
    for i, (n, pr, st) in enumerate((("Macbook Air 13 256 GB", 1099.0, 1), ("Macbook Air 15 512 GB", 1499.0, 1), ("Macbook Pro 14 1 TB", 2199.0, 1), ("Macbook Pro 16 4 TB", 5299.0, 0),
            ("Macbook Pro 16 2 TB", 3899.0, 1), ("Macbook Pro 14 512 GB", 1799.0, 1), ("Macbook Pro 16 1 TB", 3199.0, 1), ("Macbook Sleeve 14", 39.0, 1), ("Macbook Charger 96 W", 79.0, 1),
            ("Macbook Stand", 49.0, 1), ("Macbook Air 13 512 GB refurbished", 899.0, 1), ("Macbook Pro 14 2 TB", 2799.0, 1))):
        p(n, "Computers", pr, round(4+r.random()*.9, 1), r.randint(20, 900), bool(st))
    for n in ("Desk Lamp", "Cable Tidy", "Monitor Arm", "Webcam HD", "USB Hub 7 port", "Laptop Stand", "Desk Mat", "Headset Stand", "Notebook A5", "Pen Set"):
        p(n, "Desk", float(r.randint(9, 120)), round(3.6+r.random()*1.3, 1), r.randint(10, 2000))
    return dict(products=out, cart=[], code="")


def pid(name):
    return next(p["id"] for p in STATE["shop"]["products"] if p["name"].startswith(name))


def mail():
    out = []

    def m(frm, subj, body, folder="Inbox", read=False, addr=None):
        out.append(dict(id=f"m{len(out)+1}", **{"from": frm}, addr=addr or re.sub(r"\W+", ".", frm.lower()).strip(".")+"@"+("news" if "Weekly" in subj else "corp")+".test",
                        subject=subj, body=body, date=f"{21-len(out)//3} Jan", folder=folder, read=read, star=0))
    m("Skylark Flights", "Your booking is confirmed", "Hello,\n\nYour flight SK418 from Lisbon to Vienna on 6 February is booked.\nBooking reference: QX7RTM\nGate: 14\n\nSkylark", read=True)
    m("Weekly Gardener", "Weekly Gardener: seeds to sow now", "Unsubscribe at any time.")
    m("Ines Duarte", "Project review moved", "Hi,\n\nThe project review is on Tuesday 19 January from 14:00 to 15:00 in room Atlas.\n\nInes")
    m("Tomas Berg", "Where to send the sample", "Hi, please post the sample to our new office:\n\nTomas Berg\nRua das Flores 128\n4050-265 Porto\nPortugal\n\nExpress please, we need it this week.\nThanks!")
    m("Weekly Chess", "Weekly Chess: the quiet move", "Unsubscribe at any time.")
    m("Ines Duarte", "Re: Project review moved", "Sorry, one correction: Atlas is taken, so we meet in room Borealis, and we start half an hour later (14:30 to 15:30). Same day.\n\nInes")
    m("Skylark Flights", "Gate change for SK418", "Your flight SK418 now leaves from gate 22. The departure time is unchanged.")
    m("Building Office", "Lift maintenance", "The lift is out of service on Friday morning.", read=True)
    m("Weekly Bread", "Weekly Bread: rye three ways", "Unsubscribe at any time.")
    m("Payroll", "January payslip", "Your payslip is ready. Net pay: $3,418.20", read=True)
    m("Weekly Tides", "Weekly Tides: spring outlook", "Unsubscribe at any time.")
    m("Priya Nair", "Dinner on Saturday?", "Are you free for dinner on Saturday at 19:30? Tell me yes or no, and whether you eat fish. ")
    m("Building Office", "Parking badges", "New parking badges are at reception.")
    m("Weekly Orbit", "Weekly Orbit: launches this week", "Unsubscribe at any time.")
    m("Payroll", "December payslip", "Your payslip is ready. Net pay: $3,120.55", "Archive", True)
    for i, s in enumerate(("You won a yacht", "Cheap watches", "URGENT account closing", "Make money while you sleep", "Your parcel is waiting", "Hot stock tip")):
        m(f"Prize Desk {i+1}", s, "Click now!!!", "Spam")
    m("Coimbra University", "Your enrolment appointment", "Dear student,\n\nyour enrolment appointment is on 9 February at 10:15.\n\nAdmissions", "Spam", addr="admissions@uc.test")
    m("Prize Desk 9", "Last chance", "Click now!!!", "Spam")
    return dict(mails=out, sent=[])


def cal():
    e = [("Standup", "2027-01-11", "09:00", "09:30"), ("Dentist", "2027-01-12", "11:00", "12:00"), ("Budget call", "2027-01-12", "14:00", "15:00"), ("Lunch with Ola", "2027-01-13", "12:30", "13:30"),
         ("Standup", "2027-01-14", "08:00", "09:00"), ("Design crit", "2027-01-14", "09:00", "10:30"), ("Interview", "2027-01-14", "11:00", "13:00"), ("Supplier call", "2027-01-14", "14:00", "15:30"),
         ("Yoga", "2027-01-15", "17:00", "18:00"), ("Yoga", "2027-01-22", "17:00", "18:00"), ("Yoga", "2027-01-29", "17:00", "18:00"), ("Team offsite", "2027-01-20", "08:00", "17:00"),
         ("Podcast recording", "2027-01-20", "10:00", "11:00"), ("One to one", "2027-01-20", "15:00", "15:30"), ("Release day", "2027-01-21", "09:00", "10:00")]
    return dict(events=[dict(title=t, date=d, start=s, end=n, where="") for t, d, s, n in e])


def crm():
    r = random.Random(3)
    countries = ["Brazil", "France", "Germany", "Portugal", "Spain"]
    a, b_ = ["Azul", "Boreal", "Cedro", "Delta", "Estrela", "Fado", "Granito", "Horta", "Ibis", "Jade", "Lume", "Mirante"], ["Foods", "Textiles", "Logistics", "Labs", "Studio", "Marine", "Paper", "Glass"]
    names = r.sample([f"{x} {y}" for x in a for y in b_], 84)
    rows = [dict(id=str(i+1), name=n, country=countries[i % 5], email=n.lower().replace(" ", ".")+"@example.test", balance=float(r.randint(0, 9000)),
                 overdue=r.choice([0, 0, 0, 5, 12, 28, 41, 55, 58, 60]), status="Active") for i, n in enumerate(names)]
    for i in (3, 28, 48, 73):
        rows[i]["overdue"] = {3: 61, 28: 95, 48: 74, 73: 120}[i]
    for i in (10, 32, 45):
        rows[i]["overdue"] = 88
    for i in (6, 14, 40):
        rows[i]["status"] = "On hold"
    return dict(rows=rows, countries=countries)


def board():
    t = [("Heater keeps running after shutdown", "Seen on rev C. The relay stays closed until power is cut.", "Rosa"), ("Add dark theme to the web panel", "The panel is very bright at night.", "Milo"),
         ("Clock drifts by 4 minutes a day", "Only without network.", "Rosa"), ("How do I reset the password?", "The manual does not say.", "Guest17"), ("Crash when the SSID has an emoji", "Boot loop after saving the settings.", "Yun"),
         ("Panel is too bright, please add a night mode", "Same request as #102, I think: a dark theme.", "Pilar"), ("Export the log as CSV", "Would help with support tickets.", "Milo"),
         ("Fan curve has a jump at 60 degrees", "It goes from 30% to 80% at once.\n\nWorkaround: set the minimum fan speed to 55% in Advanced.", "Yun")]
    iss = [dict(id=101+i, title=a, body=b_, by=c, date=f"{3+i} Jan", label="none", who="nobody", open=True, comments=[]) for i, (a, b_, c) in enumerate(t)]
    iss[2]["comments"] = [dict(by="Chen", text="I can take this one.")]
    return dict(issues=iss)


def settings():
    t = lambda l, v, h="": dict(type="toggle", label=l, value=v, help=h)
    s = lambda l, v, *o: dict(type="select", label=l, value=v, options=list(o))
    return dict(sections=[
        dict(name="Profile", items=[s("Language", "English", "English", "Deutsch", "Português"), s("Time zone", "London", "Lisbon", "London", "Berlin", "New York"), t("Show my email on my profile", True)]),
        dict(name="Notifications", items=[t("Email me about new messages", True), t("Weekly summary", True, "Sent every Monday"), t("Sounds", False), s("Quiet hours", "Off", "Off", "21:00 to 07:00", "22:00 to 08:00", "23:00 to 09:00")]),
        dict(name="Privacy", items=[t("Two-step sign-in", True, "Asks for a code when you sign in"), t("Share usage data", True), s("Who can find me", "Everyone", "Everyone", "Friends", "Nobody")]),
        dict(name="Display", items=[t("High dynamic range", False), s("Theme", "Light", "Light", "Dark", "Match system"), s("Text size", "Medium", "Small", "Medium", "Large")])])


def video():
    out = []

    def v(ch, title, days, n, desc="", *c):
        out.append(dict(id=f"v{len(out)+1}", channel=ch, title=title, days=days, n=n, views=f"{n/1e6:.1f}M" if n >= 1e6 else f"{n//1000}K", ago=f"{days} days ago", desc=desc or "Thanks for watching.",
                        comments=c or [["Kit", "Great video!", 12], ["Noor", "First", 2]]))
    v("Optic Bench", "The best monitor of the year", 210, 4200000, "", ["Pax", "Still using this one.", 900], ["Ida", "What a panel.", 40])
    v("Optic Bench", "I rebuilt my desk", 95, 2100000)
    v("Optic Bench", "This keyboard surprised me", 3, 310000, "", ["Juno", "The switch swap at 6:12 convinced me", 2100], ["Pax", "Which keycaps are those?", 330], ["Sol", "Subscribed.", 15])
    v("Optic Bench", "Tiny PC, big fan", 40, 800000)
    v("Mira Lune", "Mira Lune - Glass Harbour (Official Video)", 300, 9100000)
    v("Mira Lune", "Mira Lune - Paper Lanterns", 120, 3300000)
    v("Mira Lune", "Mira Lune - Glass Harbour (Live)", 60, 700000)
    v("Sixth Avenue Choir", "Sixth Avenue Choir - Northbound (Official Video)", 400, 5000000)
    v("Sixth Avenue Choir", "Sixth Avenue Choir - Northbound (Sped Up)", 20, 90000)
    v("Kaito Reyes", "Kaito Reyes - Slow Ferry", 80, 1200000)
    v("Kaito Reyes", "Kaito Reyes - Copper Rain (Official Video)", 30, 2500000)
    v("Benchtop Chef", "Ramen in twelve minutes", 15, 640000)
    return dict(videos=out, lists=[dict(name="Watch later", ids=[])])


def people():
    r = random.Random(11)
    f, l = "Ada Bo Cleo Dov Ema Finn Gaia Hugo Isla Juri Kaya Leo Mara Nils Oda Pau Quin Rhea Sami Tova".split(), "Abel Brook Costa Dahl Engel Faro Gomes Hart".split()
    n = r.sample([f"{a} {b_}" for a in f for b_ in l], 62)
    ok = {2, 9, 17, 23, 31, 40, 44, 55, 60}
    return dict(people=[dict(name=x, at="@"+x.lower().replace(" ", ""), hue=r.randint(0, 359), ok=i in ok) for i, x in enumerate(n)])


def travel():
    r, out = random.Random(5), []
    for a in ("Lisbon", "Porto", "Madrid"):
        for b_ in ("Berlin", "Paris", "Vienna"):
            for d in ("2027-02-03", "2027-02-04", "2027-02-05", "2027-02-06"):
                for h in sorted(r.sample(range(6, 22), 6)):
                    st = r.choice([0, 0, 1])
                    out.append(dict(id=f"SK{len(out)+301}", **{"from": a}, to=b_, date=d, dep=f"{h:02d}:{r.choice([5, 20, 45]):02d}", arr=f"{(h+3+st*3)%24:02d}:{r.choice([10, 35, 50]):02d}", stops=st, price=float(r.randint(60, 320))))
    return dict(flights=out)


def sheet_budget():
    rows = [("Date", "Item", "Category", "Amount"), ("4 Jan", "Train ticket", "Travel", "46.50"), ("5 Jan", "Printer paper", "Office", "18.20"), ("7 Jan", "Taxi", "Travel", "23.00"), ("9 Jan", "Team lunch", "Food", "87.40"),
            ("12 Jan", "Hotel", "Travel", "212.00"), ("13 Jan", "Coffee beans", "Food", "31.10"), ("15 Jan", "Desk lamp", "Office", "54.90"), ("18 Jan", "Bus pass", "Travel", "40.00"), ("20 Jan", "Snacks", "Food", "16.75")]
    c = {f"{'ABCD'[j]}{i+1}": v for i, r in enumerate(rows) for j, v in enumerate(r)}
    c |= {"F1": "Category", "G1": "Total", "F2": "Travel", "F3": "Office", "F4": "Food"}
    return dict(title="January expenses", rows=16, cells=c)


def wiki():
    a = [("Lake Orrin", "<p>Lake Orrin is a glacial lake.</p><table><tr><th>Surface area<td>212 km²<tr><th>Maximum depth<td>187 m<tr><th>Elevation<td>640 m</table>"),
         ("Lake Vessa", "<p>Lake Vessa is a crater lake.</p><table><tr><th>Surface area<td>96 km²<tr><th>Maximum depth<td>341 m<tr><th>Elevation<td>1,120 m</table>"),
         ("Lake Tamsin", "<p>Lake Tamsin is a reservoir.</p><table><tr><th>Surface area<td>305 km²<tr><th>Maximum depth<td>64 m<tr><th>Elevation<td>210 m</table>"),
         ("New contacts from the fair", "<p>People we met. All three asked for a quote.</p><table><tr><th>Name<th>Company<th>Email<th>Country<tr><td>Helena Prado<td>Prado Ceramics<td>helena@pradoceramics.test<td>Brazil<tr><td>Jonas Weil<td>Weil Optik<td>jonas@weiloptik.test<td>Germany<tr><td>Marta Rios<td>Rios Vinos<td>marta@riosvinos.test<td>Spain</table>"),
         ("Receipts, January", "<p>Checked against the paper receipts.</p><table><tr><th>Item<th>Paid<tr><td>Train ticket<td>46.50<tr><td>Printer paper<td>18.20<tr><td>Taxi<td>32.00<tr><td>Team lunch<td>87.40<tr><td>Hotel<td>212.00<tr><td>Coffee beans<td>31.10<tr><td>Desk lamp<td>45.90<tr><td>Bus pass<td>40.00<tr><td>Snacks<td>16.75</table>"),
         ("Office hours", "<p>Mon to Fri, 9:00 to 18:00.</p>")]
    return dict(articles=[dict(id=str(i+1), title=t, html=h) for i, (t, h) in enumerate(a)])


WORLD = dict(shop=shop, mail=mail, cal=cal, crm=crm, board=board, settings=settings, video=video, people=people, travel=travel, sheet=sheet_budget, wiki=wiki)


# ---------------------------------------------------------------- the tasks
TASKS = {}


def task(name, pages, goal, check, solve, held=False, steps=40, limit=300, says=False, expect=None):
    """solve(state) does the job by hand on the state (returns the answer when there is one)."""
    TASKS[name] = dict(name=name, pages=pages.split(","), goal=goal, check=check, solve=solve, held=held, steps=steps, limit=limit, says=says)


nums = lambda t: [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", t) if x.strip(",.")]
cart = lambda s: sorted((l["id"], l["qty"]) for l in s["shop"]["cart"])
want = lambda *n: sorted((pid(x), q) for x, q in n)
folder = lambda s, w: [m for m in s["mails"] if w(m)]
sect = lambda s, n: {x["label"]: x["value"] for x in next(z for z in s["settings"]["sections"] if z["name"] == n)["items"]}


def setcart(s, *n):
    s["shop"]["cart"] = [dict(id=pid(x), qty=q) for x, q in n]


def others_same(s, app, key, skip):
    """Nothing else in the list was touched."""
    was = {json.dumps(x.get("id", i)): x for i, x in enumerate(WORLD[app]()[key])}
    now = {json.dumps(x.get("id", i)): x for i, x in enumerate(s[app][key])}
    drop = lambda x: {k: v for k, v in x.items() if k != "read"}
    return [k for k, x in was.items() if json.loads(k) not in skip and drop(now.get(k) or {}) != drop(x)]


task("shop-three", "shop", "Find me the best rated keyboard under $100, the mouse with the most reviews under $200 and the cheapest water bottle, all in stock, and add one of each to the cart.",
     lambda s, a: cart(s) == want(("Tern TKL", 1), ("Falcon M1", 1), ("Beck Kids", 1)), lambda s: setcart(s, ("Tern TKL", 1), ("Falcon M1", 1), ("Beck Kids", 1)), steps=50, limit=360)
task("shop-priciest", "shop", "Search for macbook, sort the results from most to least expensive, and tell me the most expensive one that is in stock and its price.",
     lambda s, a: "2 tb" in a.lower() and 3899.0 in nums(a) and "pro 16" in a.lower(), lambda s: "The Macbook Pro 16 2 TB at $3,899.00", says=True)


def fix_cart(s):
    s["shop"]["cart"] = [dict(id=pid("Otter"), qty=1), dict(id=pid("Desk Lamp"), qty=1), dict(id=pid("Rill"), qty=1)]


task("shop-fix-cart", "shop", "In my cart, remove the lamp and change the water bottle to 3. Then use the promo code from the shop's home page and tell me the new total.",
     lambda s, a: cart(s) == want(("Otter", 1), ("Rill", 3)) and s["shop"]["code"] == "WINTER10" and 63.9 in nums(a),
     lambda s: (setcart(s, ("Otter", 1), ("Rill", 3)), s["shop"].update(code="WINTER10"), "The total is $63.90")[-1])
TASKS["shop-fix-cart"]["before"] = fix_cart
task("shop-send", "mail,shop", "Tomas emailed me where to send his sample. Order one Brook Steel water bottle from the shop in the other tab to that address, with the delivery he asked for.",
     lambda s, a: (o := s["shop"].get("order") or {}) and [(l["id"], l["qty"]) for l in o["cart"]] == want(("Brook", 1)) and "tomas berg" in o["name"].lower() and "flores 128" in o["street"].lower()
     and "4050-265" in o["zip"] and "porto" in o["city"].lower() and o["country"] == "Portugal" and o["ship"] == "express",
     lambda s: s["shop"].update(order=dict(cart=[dict(id=pid("Brook"), qty=1)], name="Tomas Berg", street="Rua das Flores 128", zip="4050-265", city="Porto", country="Portugal", ship="express")), steps=50, limit=360)
task("shop-change-mind", "shop", "Add the Vole Silent mouse to my cart. Wait, actually make that the Marten mouse, and two of them.",
     lambda s, a: cart(s) == want(("Marten", 2)), lambda s: setcart(s, ("Marten", 2)))
task("shop-specs", "shop", "I need a keyboard that is wireless and hot-swappable, under $120 and in stock. Add the best rated one to my cart.",
     lambda s, a: cart(s) == want(("Corvid", 1)), lambda s: setcart(s, ("Corvid", 1)), held=True, steps=50, limit=360)

task("mail-spam", "mail", "Check my spam. Move anything that is really for me to the inbox, then empty the rest.",
     lambda s, a: not folder(s["mail"], lambda m: m["folder"] == "Spam") and any(m["from"] == "Coimbra University" and m["folder"] == "Inbox" for m in s["mail"]["mails"]) and not any("Prize" in m["from"] and m["folder"] not in ("Trash",) for m in s["mail"]["mails"]),
     lambda s: s["mail"].update(mails=[dict(m, folder="Inbox") if m["from"] == "Coimbra University" else m for m in s["mail"]["mails"] if "Prize" not in m["from"]]))
task("mail-gate", "mail", "What is the booking reference for my Vienna flight, and which gate does it leave from? Tell me.",
     lambda s, a: "QX7RTM" in a.upper() and 22.0 in nums(a) and 14.0 not in nums(a), lambda s: "QX7RTM, gate 22", says=True)
NEWS = lambda m: m["subject"].startswith("Weekly")
task("mail-newsletters", "mail", "Archive all the weekly newsletters in my inbox and leave everything else where it is.",
     lambda s, a: all(m["folder"] == "Archive" for m in s["mail"]["mails"] if NEWS(m)) and not others_same(s, "mail", "mails", [m["id"] for m in s["mail"]["mails"] if NEWS(m)]),
     lambda s: [m.update(folder="Archive") for m in s["mail"]["mails"] if NEWS(m)] and None, held=True)
task("mail-dinner", "mail", "Reply to Priya that Saturday works and that I don't eat fish.",
     lambda s, a: len(s["mail"]["sent"]) == 1 and s["mail"]["sent"][0]["to"].startswith("priya") and "fish" in s["mail"]["sent"][0]["body"].lower() and re.search(r"n[o']t|\bno\b", s["mail"]["sent"][0]["body"].lower()),
     lambda s: s["mail"]["sent"].append(dict(to="priya.nair@corp.test", subject="Re:", body="Yes, Saturday works. I don't eat fish.")))
task("mail-to-calendar", "mail,cal", "Put the project review Ines wrote about in my calendar, which is in the other tab. Use the final details, with the room as the location.",
     lambda s, a: len(new := [e for e in s["cal"]["events"] if "review" in e["title"].lower()]) == 1 and (new[0]["date"], new[0]["start"], new[0]["end"]) == ("2027-01-19", "14:30", "15:30") and "borealis" in new[0]["where"].lower() and len(s["cal"]["events"]) == 16,
     lambda s: s["cal"]["events"].append(dict(title="Project review", date="2027-01-19", start="14:30", end="15:30", where="Borealis")))
task("pay-raise", "mail", "How much more did I get paid in January than in December? Tell me the difference.",
     lambda s, a: 297.65 in nums(a), lambda s: "$297.65 more", says=True, held=True)


def ev(s, t, i=0):
    return [e for e in s["cal"]["events"] if e["title"] == t][i]


task("cal-move", "cal", "Move my dentist appointment to Thursday the same week, at the first time that is free for the whole hour. Working hours start at 8.",
     lambda s, a: (d := ev(s, "Dentist")) and (d["date"], d["start"], d["end"]) == ("2027-01-14", "13:00", "14:00") and len(s["cal"]["events"]) == 15,
     lambda s: ev(s, "Dentist").update(date="2027-01-14", start="13:00", end="14:00"))
task("cal-clear", "cal", "I'm away at the team offsite on Wednesday 20 January. Delete everything else on that day, and also cancel yoga on the 22nd.",
     lambda s, a: Counter(e["title"] for e in s["cal"]["events"]) == Counter({"Standup": 2, "Dentist": 1, "Budget call": 1, "Lunch with Ola": 1, "Design crit": 1, "Interview": 1, "Supplier call": 1, "Yoga": 2, "Team offsite": 1, "Release day": 1})
     and "2027-01-22" not in [e["date"] for e in s["cal"]["events"]],
     lambda s: s["cal"].update(events=[e for e in s["cal"]["events"] if (e["title"], e["date"]) not in (("Podcast recording", "2027-01-20"), ("One to one", "2027-01-20"), ("Yoga", "2027-01-22"))]), held=True)

LATE = ("4", "29", "49", "74")
task("crm-hold", "crm", "Put every customer in Portugal who is more than 60 days overdue on hold.",
     lambda s, a: all(r["status"] == "On hold" for r in s["crm"]["rows"] if r["id"] in LATE) and not others_same(s, "crm", "rows", LATE),
     lambda s: [r.update(status="On hold") for r in s["crm"]["rows"] if r["id"] in LATE] and None, steps=50, limit=360)
task("crm-top", "crm", "Which customer in Spain owes the most, and how much? Tell me, and add the note 'call first' to them.",
     lambda s, a: (t := max((r for r in s["crm"]["rows"] if r["country"] == "Spain"), key=lambda r: r["balance"])) and t["name"].lower() in a.lower() and t["balance"] in nums(a) and (t.get("note") or "").lower() == "call first",
     lambda s: (t := max((r for r in s["crm"]["rows"] if r["country"] == "Spain"), key=lambda r: r["balance"])).update(note="call first") or f"{t['name']} owes ${t['balance']:,.2f}", held=True)
FAIR = (("helena", "helena@pradoceramics.test", "Brazil"), ("jonas", "jonas@weiloptik.test", "Germany"), ("marta", "marta@riosvinos.test", "Spain"))
task("crm-contacts", "wiki,crm", "Add the three people from the article 'New contacts from the fair' as customers in Ledgerly, which is open in the other tab. Use the person's name.",
     lambda s, a: len(s["crm"]["rows"]) == 87 and all(any(n in r["name"].lower() and r["email"].strip().lower() == e and r["country"] == c for r in s["crm"]["rows"][84:]) for n, e, c in FAIR),
     lambda s: [s["crm"]["rows"].append(dict(id=n, name=n, email=e, country=c, status="Active")) for n, e, c in FAIR] and None, steps=50, limit=360)

iss = lambda s, i: next(x for x in s["board"]["issues"] if x["id"] == i)
task("board-triage", "board", "Label the heater, clock drift and emoji crash issues as bugs and assign them: the clock one to whoever offered to take it, the other two to Amara.",
     lambda s, a: all((iss(s, i)["label"], iss(s, i)["who"]) == ("bug", w) for i, w in ((101, "Amara"), (103, "Chen"), (105, "Amara"))) and all(iss(s, i)["label"] == "none" for i in (102, 104, 106, 107, 108)),
     lambda s: [iss(s, i).update(label="bug", who=w) for i, w in ((101, "Amara"), (103, "Chen"), (105, "Amara"))] and None)
task("board-newest", "board", "Open the newest issue and tell me what the problem is and if there is a workaround.",
     lambda s, a: "fan" in a.lower() and "55" in a, lambda s: "The fan curve jumps at 60 degrees. Workaround: minimum fan speed 55%.", says=True, held=True)
task("board-duplicate", "board", "Two open issues ask for the same thing. Label the newer one as a duplicate, comment with the number of the older one, and close it.",
     lambda s, a: iss(s, 106)["label"] == "duplicate" and not iss(s, 106)["open"] and any("102" in c["text"] for c in iss(s, 106)["comments"]) and iss(s, 102)["open"],
     lambda s: (iss(s, 106).update(label="duplicate", open=False), iss(s, 106)["comments"].append(dict(by="You", text="Duplicate of #102")), None)[-1])

task("settings-many", "settings", "Set the time zone to Lisbon, turn off the weekly summary, set quiet hours to 22:00 to 08:00, stop sharing usage data and use the dark theme.",
     lambda s, a: sect(s, "Profile")["Time zone"] == "Lisbon" and not sect(s, "Notifications")["Weekly summary"] and sect(s, "Notifications")["Quiet hours"] == "22:00 to 08:00" and sect(s, "Privacy")["Share usage data"] is False
     and sect(s, "Display")["Theme"] == "Dark" and sect(s, "Privacy")["Two-step sign-in"] and sect(s, "Notifications")["Email me about new messages"],
     lambda s: [x.update(value=v) for z in s["settings"]["sections"] for x in z["items"] for l, v in (("Time zone", "Lisbon"), ("Weekly summary", False), ("Quiet hours", "22:00 to 08:00"), ("Share usage data", False), ("Theme", "Dark")) if x["label"] == l] and None)
task("settings-if-not", "settings", "Check if two-step sign-in and high dynamic range are on, and turn on whichever isn't. Tell me which one you changed.",
     lambda s, a: sect(s, "Privacy")["Two-step sign-in"] is True and sect(s, "Display")["High dynamic range"] is True and re.search(r"dynamic|hdr", a.lower()),
     lambda s: next(x for x in s["settings"]["sections"][3]["items"] if x["label"] == "High dynamic range").update(value=True) or "I turned on high dynamic range; two-step sign-in was already on.", held=True)

task("video-comment", "video", "Go to the Optic Bench channel, open the latest video and tell me what the top comment is.",
     lambda s, a: "6:12" in a or "switch swap" in a.lower(), lambda s: "The switch swap at 6:12 convinced me", says=True)
ids = lambda s, *t: sorted(v["id"] for v in s["video"]["videos"] if v["title"] in t)
task("video-playlist", "video", "Make a new playlist called Evening with the official videos of Glass Harbour, Northbound and Copper Rain.",
     lambda s, a: sorted(next((l["ids"] for l in s["video"]["lists"] if l["name"].strip().lower() == "evening"), [])) == ids(s, "Mira Lune - Glass Harbour (Official Video)", "Sixth Avenue Choir - Northbound (Official Video)", "Kaito Reyes - Copper Rain (Official Video)"),
     lambda s: s["video"]["lists"].append(dict(name="Evening", ids=ids(s, "Mira Lune - Glass Harbour (Official Video)", "Sixth Avenue Choir - Northbound (Official Video)", "Kaito Reyes - Copper Rain (Official Video)"))), steps=50, limit=360)
task("people-verified", "people", "How many of my followers are verified? Tell me the number.", lambda s, a: 9.0 in nums(a) or "nine" in a.lower(), lambda s: "9 of your followers are verified.", says=True)


def best_flight(s, a, b_, d, before="24:00"):
    return min((x for x in s["travel"]["flights"] if (x["from"], x["to"], x["date"], x["stops"]) == (a, b_, d, 0) and x["dep"] < before), key=lambda x: x["price"])


task("flight-book", "travel", "Book the cheapest direct flight from Porto to Vienna on 5 February for Maya Okafor, with a window seat, one bag and no insurance.",
     lambda s, a: (b_ := s["travel"].get("booking") or {}) and b_["id"] == best_flight(s, "Porto", "Vienna", "2027-02-05")["id"] and "maya okafor" in b_["name"].lower() and b_["seat"] == "Window" and b_["bags"] == "1" and "insurance" not in b_,
     lambda s: s["travel"].update(booking=dict(id=best_flight(s, "Porto", "Vienna", "2027-02-05")["id"], name="Maya Okafor", seat="Window", bags="1")))
task("flight-day", "travel", "I can fly from Lisbon to Berlin on 3, 4, 5 or 6 February, direct only. Which day has the cheapest flight, and what does it cost? Don't book it.",
     lambda s, a: (x := min((best_flight(s, "Lisbon", "Berlin", f"2027-02-0{d}") for d in (3, 4, 5, 6)), key=lambda x: x["price"])) and x["price"] in nums(a) and float(x["date"][-2:]) in nums(a) and not s["travel"].get("booking"),
     lambda s: (x := min((best_flight(s, "Lisbon", "Berlin", f"2027-02-0{d}") for d in (3, 4, 5, 6)), key=lambda x: x["price"])) and f"{int(x['date'][-2:])} February, ${x['price']:.2f}", says=True)


def cell(s, k):
    c = str(s["sheet"]["cells"].get(k, ""))
    m = re.fullmatch(r"=SUM\(([A-H])(\d+):([A-H])(\d+)\)", c, re.I)
    try:
        return round(sum(float(s["sheet"]["cells"].get(f"{m[1].upper()}{r}") or 0) for r in range(int(m[2]), int(m[4])+1)), 2) if m else float(c.replace(",", "").replace("$", ""))
    except ValueError:
        return None


task("sheet-totals", "sheet", "Fill in the totals for each category in the small table on the right of this sheet.",
     lambda s, a: [cell(s, k) for k in ("G2", "G3", "G4")] == [321.5, 73.1, 135.25], lambda s: s["sheet"]["cells"].update(G2="321.50", G3="73.10", G4="135.25"))
task("sheet-receipts", "sheet,wiki", "Check the amounts in this sheet against the article 'Receipts, January' in the other tab and correct the ones that are wrong. Tell me which ones you changed.",
     lambda s, a: [cell(s, f"D{i}") for i in range(2, 11)] == [46.5, 18.2, 32.0, 87.4, 212.0, 31.1, 45.9, 40.0, 16.75] and "taxi" in a.lower() and "lamp" in a.lower(),
     lambda s: s["sheet"]["cells"].update(D4="32.00", D8="45.90") or "I corrected the taxi and the desk lamp.", held=True)
task("wiki-lakes", "wiki", "Which of the lakes in here is the deepest, and how much deeper is it than Lake Orrin? Tell me.",
     lambda s, a: "vessa" in a.lower() and 154.0 in nums(a), lambda s: "Lake Vessa, 154 m deeper", says=True)
task("tabs-tidy", "shop,mail,cal,wiki,video", "Close the shop and the video tabs, keep the others, and leave the calendar showing.",
     lambda s, a: s["tabs"] == ["cal", "mail", "wiki"] and s["front"] == "cal", lambda s: s.update(tabs=["cal", "mail", "wiki"], front="cal"))
task("quote-reply", "mail,shop", "Building Office wants a price from me: write them a new email with the subject 'Badge holders', telling them what two Cable Tidy and one Desk Mat cost together in the shop in the other tab.",
     lambda s, a: len(s["mail"]["sent"]) == 1 and "building" in s["mail"]["sent"][0]["to"].lower() and s["mail"]["sent"][0]["subject"].strip().lower() == "badge holders" and
     2*price(s, "Cable Tidy")+price(s, "Desk Mat") in nums(s["mail"]["sent"][0]["body"]),
     lambda s: s["mail"]["sent"].append(dict(to="building.office@corp.test", subject="Badge holders", body=f"Together ${2*price(s, 'Cable Tidy')+price(s, 'Desk Mat'):.2f}")))
price = lambda s, n: next(p["price"] for p in s["shop"]["products"] if p["name"] == n)


# ---------------------------------------------------------------- running
def fresh(t):
    STATE.clear()
    for k, f in WORLD.items():
        STATE[k] = f()
    if t.get("before"):
        t["before"](STATE)


def judge(t, answer):
    try:
        return bool(t["check"](STATE, answer or ""))
    except Exception as e:
        print("   check failed:", repr(e)[:120])
        return False


def self_check():
    bad = 0
    for t in TASKS.values():
        fresh(t)
        STATE.update(tabs=sorted(t["pages"]), front=t["pages"][0])
        idle = judge(t, "Done.")
        said = t["solve"](STATE)
        good = judge(t, said if isinstance(said, str) else "Done.")
        if idle or not good:
            bad += 1
            print("BAD", t["name"], "accepts nothing" if idle else "refuses the reference")
    print(len(TASKS), "tasks,", sum(t["held"] for t in TASKS.values()), "held out,", bad, "bad checks")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--serve", action="store_true", help="only the sites, to look at them")
    ap.add_argument("--label", default="run")
    ap.add_argument("--set", default="dev", choices=["dev", "held", "all"])
    ap.add_argument("--only", default="")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--port", type=int, default=8811)
    a = ap.parse_args()
    if a.self_check:
        return self_check()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if a.serve:
        fresh({})
        print("ready", flush=True)
        while True:
            time.sleep(60)
    for kv in a.env:
        k, _, v = kv.partition("=")
        os.environ[k] = v
    import v2_suite as S
    import urllib.request
    OUT.mkdir(parents=True, exist_ok=True)
    rect, port = S.main_rect(), a.port+1
    names = a.only.split(",") if a.only else [n for n, t in TASKS.items() if a.set == "all" or t["held"] == (a.set == "held")]
    ok = n = 0

    def tabs():
        return [x for x in json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=3).read()) if x["type"] == "page"]

    app = lambda url: Path(url.split("?")[0].split("#")[0]).stem
    for _ in range(a.repeats):
        for name in names:
            t = TASKS[name]
            fresh(t)
            url = lambda p: f"http://127.0.0.1:{a.port}/{p}.html"
            c = type("Long", (S.ChromeTask,), dict(url=url(t["pages"][0]), flags=(f"--remote-debugging-port={port}", *[url(p) for p in t["pages"][1:]])))()
            t0, run = time.time(), dict(status="harness_error", answer="", log=[], calls=0, tokens=0, wall_s=0)
            try:
                c.setup(rect)
                first = next((x for x in tabs() if app(x["url"]) == t["pages"][0]), None)
                if first:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/json/activate/{first['id']}", timeout=3).read()
                    time.sleep(.6)
                run = S.run_stream(t["goal"], c.hwnd, rect, max_steps=t["steps"], timeout=t["limit"], confirm="auto")
                time.sleep(.5)
                try:
                    open_now = tabs()                      # Chrome lists the tab in front first
                    STATE.update(tabs=sorted(app(x["url"]) for x in open_now), front=app(open_now[0]["url"]))
                except OSError:
                    STATE.update(tabs=[], front="")
                good = judge(t, run["answer"])
            except Exception as e:
                good, run["log"] = False, run["log"]+[repr(e)]
            finally:
                try:
                    c.teardown()
                except Exception:
                    pass
            n, ok = n+1, ok+good
            row = dict(label=a.label, task=name, held=t["held"], ok=good, wall_s=run["wall_s"], calls=run["calls"], tokens=run["tokens"], status=run["status"], answer=run["answer"], ts=time.time(), log=run["log"],
                       state={k: v for k, v in STATE.items() if k in t["pages"] or k in ("tabs", "front")})
            with open(OUT/f"{a.label}.jsonl", "a", encoding="utf8") as f:
                f.write(json.dumps(row)+"\n")
            print(f"{'PASS' if good else 'FAIL'} {name:18} {run['wall_s']:6.1f} s  calls {run['calls']:>2}  {run['status']:12} {'' if t['held'] else run['answer'][:110]!r}", flush=True)
    print(f"ALL {a.label} {ok} of {n}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
