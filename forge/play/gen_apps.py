"""DeepSeek writes small websites with their own tasks and checks. python gen_apps.py OUT N [START]"""
import asyncio, json, os, pathlib, re, sys, time
import aiohttp

KEY = pathlib.Path("F:/Slipstream/.secrets/fireworks_api_key.key").read_text().strip()
URL, MODEL = "https://api.fireworks.ai/inference/v1/chat/completions", os.environ.get("NX_TEACHER", "accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast")
HERE = pathlib.Path(__file__).parent
SPENT = [0.0]


async def say(http, messages, effort="none", most=600, heat=0., tries=4):
    for k in range(tries):
        try:
            async with http.post(URL, json=dict(model=MODEL, messages=messages, max_tokens=most, temperature=heat, reasoning_effort=effort),
                                 headers={"Authorization": "Bearer "+KEY, "User-Agent": "client/1.0"}, timeout=aiohttp.ClientTimeout(total=240)) as r:
                d = await r.json(content_type=None)
                if r.status == 200:
                    SPENT[0] += (d.get("usage") or {}).get("cost") or 0
                    return d["choices"][0]["message"].get("content") or ""
                if r.status in (400, 401, 402, 403, 404):
                    raise RuntimeError(f"{r.status} {str(d)[:200]}")
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            pass
        await asyncio.sleep(1.5*2**k)
    raise RuntimeError("no answer after retries")

IDEAS = """public library loans and holds|gym class booking|recipe box with shopping list|pet adoption shelter|car rental|concert tickets and seats|hotel bookings admin|restaurant table reservations|online pharmacy refills|job board with applications|
company expense reports|time tracking and timesheets|invoice manager|inventory of a warehouse|school gradebook|university course enrolment|doctor appointment portal|apartment rental listings|used car marketplace|photo print shop|
flower delivery|grocery delivery|coffee subscription|music streaming playlists|podcast app|video platform with channels|social network feed with posts and comments|discussion forum|question and answer site|news reader with saved articles|
email client|team chat with channels|contact book|notes app with folders|to-do lists with projects|kanban board|bug tracker|code hosting with releases and issues|password vault of fake entries|cloud file storage with folders and sharing|
calendar with invitations|meeting room booking|travel itinerary planner|train tickets|bus passes and top-ups|flight check-in|parcel tracking and returns|post office forms|bank account with fake transfers|budget planner|
stock portfolio with fake orders|charity donations|event invitations with guest lists|wedding planner|survey builder|form builder|website builder settings|domain name registrar|web hosting dashboard|smart home controls|
phone plan account|internet provider account and tickets|electricity usage portal|city permits office|tax form helper|insurance claims|vehicle service booking|bicycle shop with configurator|furniture shop|clothing shop with sizes and returns|
electronics shop with comparison|bookshop with reviews|toy shop with gift wrap|wine cellar log|garden planner|weather station dashboard|sports league tables and fixtures|fantasy football team|chess club ladder|quiz league|
language flashcards|online course with lessons|museum visits and audio guides|cinema showtimes|board game collection|video game store wishlists|achievement tracker|fitness log|meal planner with calories|sleep and habit tracker|
hospital ward staffing|volunteer shifts|human resources leave requests|recruiting pipeline|sales pipeline crm|customer support tickets|help center admin|newsletter campaigns|ad campaign manager|analytics dashboard with filters|
user and role administration|api keys and webhooks console|server monitoring with alerts|print queue|asset loans of laptops|lost and found office|parking permits|marina berths|camping site pitches|ski passes and rentals|
farm produce boxes|bakery pre-orders|catering quotes|tailor orders|repair shop jobs|property maintenance requests|real estate agent viewings|art auction bids|stamp collection|genealogy tree records|
translation jobs|movie watchlist and ratings|recipe site with comments|travel reviews|local events guide|carpool rides|taxi dispatch|drone fleet|laboratory samples|clinical trial visits""".replace("\n", "").split("|")
STYLES = ["dense, table-heavy, an old enterprise look", "modern cards, few words, many icon buttons that have aria-labels", "a consumer site with banners, promotions and related items", "a sidebar admin panel with nested sections",
          "a mobile-like narrow layout with a bottom navigation", "a text-heavy community site with user names, dates and counters everywhere", "a wizard-like flow with steps and Back / Continue", "a settings-heavy product with tabs, toggles and a save bar"]


def code(text):
    m = re.search(r"```(?:js|javascript)?\s*\n(.*)```", text, re.S)
    return (m[1] if m else text).strip()


async def one(http, i, out, gate, lock):
    async with gate:
        two = i % 4 == 3
        words = (f"Website: {IDEAS[i % len(IDEAS)]}" + (f" plus a second, different site in another tab: {IDEAS[(i*7+13) % len(IDEAS)]}. APP.tabs has 2 entries (different page names and titles, draw() handles both, each page has its own header and "
                 "name). At least 6 of the 10 tasks need reading on one site and acting on the other; the wording says it is in the other tab." if two else ". APP.tabs has 1 entry.") +
                 f"\nStyle: {STYLES[(i*5+i//8) % len(STYLES)]}.\nInvent the names yourself; variation number {i}.")
        start = time.time()
        text = code(await say(http, [{"role": "system", "content": lock}, {"role": "user", "content": words}], "none", 30000, .7))
        (out/f"a{i:03d}.js").write_text(text, "utf8")
        print(f"a{i:03d} {IDEAS[i % len(IDEAS)][:30]:30} {len(text):6} letters {time.time()-start:5.1f} s  ${SPENT[0]:.2f}", flush=True)


async def main():
    out, n, at = pathlib.Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0
    out.mkdir(parents=True, exist_ok=True)
    spec, gate = (HERE/"SPEC.md").read_text("utf8"), asyncio.Semaphore(16)
    async with aiohttp.ClientSession() as http:
        got = await asyncio.gather(*(one(http, i, out, gate, spec) for i in range(at, at+n) if not (out/f"a{i:03d}.js").exists()), return_exceptions=True)
    for g in got:
        if g:
            print("failed:", repr(g)[:200])

if __name__ == "__main__":
    asyncio.run(main())
