You write one small, realistic website used to train and test a computer-use agent. Output ONLY one JavaScript file (plain browser JS, no imports, no comments beyond a few words, no markdown fences). Everything is synchronous. The agent only sees the page's text and named controls, like a screen reader.

These globals already exist (do not define them): `S` (the state, plain JSON), `save()` (stores S), `render()` (redraws the current page), `go(route)` (changes location.hash and redraws, e.g. go('item/42?tab=info')), `toast(text)` (message for 4 s), `esc(text)`, `money(n)` -> "$12.50", `$`(css selector).
The random helper `r` exists ONLY as the argument of world and tasks (never use it in draw or in handlers; draw must show the same thing every time): r.int(a,b), r.pick(list), r.sample(list,n), r.shuffle(list), r.bool(p), r.first() first name, r.last() last name, r.day(from,to) -> "2027-03-14" (days from 2027-01-01), r.nice("2027-03-14") -> "14 March 2027".

The file defines exactly one global `APP`:
var APP = {
  name: 'Bluefern Library', domain: 'bluefern-library.org',
  tabs: [{page:'home', title:'Bluefern Library'}],        // the browser tabs open at the start: 1 entry, or 2 when told so (two different sites sharing S)
  world(r) { return {...}; },                              // a fresh random state: names, numbers, order, dates and amounts all differ every time. 15-60 records in the main list.
  draw(page, path, q) { return '<header>..</header><main>..</main>'; },   // whole body HTML for a route; `page` is ONLY the fixed name of the browser tab from APP.tabs and never changes when the user navigates; where the user is comes from `path` (array of the parts of location.hash: '#item/42?tab=info' gives ['item','42'], [] at the start) and `q` (URLSearchParams). Must be a pure drawing of S plus small view variables.
  css: '...',                                             // short, its own look
  tasks(S, r) { return [ {say:[...], check(S, answer, before) {...}, solve(S) {...}}, ... ]; }
};
Event handlers are inline attributes that call global functions you define in the file (function addToCart(id){...; save(); render(); toast('Added')}). Every change of state goes through S and then save(). Inputs are ordinary <input>, <select>, <textarea>, checkbox, radio, buttons and <a href="#route">, each with a visible label or aria-label. No canvas, no images that matter, no external files, no timers except toasts, no prompt()/alert()/confirm(); use <dialog> with showModal() or an inline panel for confirmations. Do not re-render while the user is typing (it would wipe the fields). The page must work with 20 records or 60: use pagination, "load more", filters, sorting, detail pages, tabs, and search where a real site has them.

Make it feel like a real product: a navigation with 4 to 8 places, some of them irrelevant to the tasks, similar names that can be confused (two people with the same first name, similar products), values that need reading on a detail page, forms with validation messages, a save button where real sites need one, some actions that ask to confirm. Use wording that differs from site to site (Save / Apply / Update / Done, Cart / Basket / Bag).

tasks(S, r): 10 different tasks, computed from the state S so they are always solvable and have exactly one correct result. Pick targets with r. Mix:
- 3 that change something in 2 to 5 steps, 3 longer ones with several parts (4 to 10 steps, several fields, several records, or a condition such as "the cheapest one that is in stock"),
- 3 questions whose answer must be found by searching, sorting, comparing or counting ("which", "how many", "how much more"), without changing anything,
- 1 where part of it is already done, or the user changes their mind in the sentence ("no wait, make that two").
say: 4 wordings of the same request as real people type or speak to an assistant: one plain, one short and lowercase, one chatty, one indirect. They must contain every fact needed (never vague, never step-by-step instructions, never internal ids), and all four must mean exactly the same.
check(S, answer, before): S is the state after the run, answer is the text the agent said, before is the state at the start. Return true only if everything asked is done AND nothing else relevant was changed (compare the other records with `before`). For questions, test the answer text loosely: use answer.toLowerCase().includes(...) for names, and for numbers compare digits with commas removed, e.g. answer.replace(/,/g,'').includes('1240'). For question tasks also require that S's records were not changed. For tasks that change something ignore the answer unless the request asks for one. Never test for things the request did not say (exact capitalisation, trailing spaces: trim and lowercase typed text).
solve(S): changes S directly to a correct end state and returns the answer text (or 'Done.'). check must accept the result of solve, and must reject the untouched start state with the answer 'Done.'.

Check your code carefully: it must run without errors.
