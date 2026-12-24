"""The `json` example: extract a record from prose into schema-valid JSON.

Synthetic and seeded, so it needs no licence and can't be in any model's
pretraining data. Three record kinds (order, event, contact) are drawn from
typed fields and written into prose by templates, with distractor numbers,
mixed date and time formats, and optional fields that are sometimes absent
(the right answer is then the empty string).

An absent optional field is the empty string, not null: the schemas then
have no type unions, which keeps them inside the subset nanoserve's
constrained decoder supports, so base, tuned and constrained decoding can be
compared on the same task.

The held-out split uses different templates from training (and different
seeds), so a held-out gain means the extraction transferred to new
phrasings, not that the model memorized template positions. One part is
shared: each kind has three clauses for its optional field, and both splits
draw from the same three.
"""

from __future__ import annotations

import datetime as dt
import json
import random

SYSTEM = (
    "You extract structured data from text. Reply with exactly one JSON object "
    "that matches the given JSON schema: no prose, no markdown, no code fences. "
    'Use "" for a field the text does not mention.'
)

FIRST = (
    "Maya Ana Liam Noah Priya Diego Chen Fatima Omar Elena Kenji Zoe Arjun "
    "Sofia Lucas Amara Ivan Grace Mateo Leila Hugo Nia Ravi Clara Tomas Yuki "
    "Aisha Felix Ingrid Kwame"
).split()
LAST = (
    "Patel Garcia Kim Okafor Novak Rossi Tanaka Silva Haddad Larsen Mehta "
    "Dubois Moreau Kowalski Nguyen Fischer Costa Sato Ibrahim Walsh Reyes "
    "Brennan Lindqvist Park Adeyemi Varga Kaur Romero Ito Hart"
).split()
CITIES = (
    "Lisbon|Toronto|Nairobi|Osaka|Denver|Krakow|Austin|Lyon|Pune|Melbourne|"
    "Bogota|Leeds|Seoul|Porto|Accra|Calgary|Valencia|Tucson|Gdansk|Chennai|"
    "Dublin|Hanoi|Boise|Bergen|Cusco"
).split("|")
PRODUCTS = (
    "desk lamps|notebooks|running shoes|coffee beans|USB cables|yoga mats|"
    "printer ink|wool socks|phone cases|tea sets|bike lights|water bottles"
).split("|")
EVENT_WORDS = (
    "Data|Design|Climate|Robotics|Founders|Jazz|Poetry|Chess|Health|Security|"
    "Open Source|Film|Gardening|Startup|Math"
).split("|")
EVENT_KINDS = "Summit|Meetup|Workshop|Night|Forum|Hackathon|Festival|Clinic".split("|")
CURRENCIES = {"USD": "$", "EUR": "€", "GBP": "£"}
ROLES = ("engineer", "designer", "manager", "analyst", "sales")
ROLE_WORDS = {
    "engineer": ("engineer", "software engineer"),
    "designer": ("designer", "product designer"),
    "manager": ("manager", "team manager"),
    "analyst": ("analyst", "data analyst"),
    "sales": ("sales rep", "account executive"),
}

SCHEMAS = {
    "order": {
        "type": "object",
        "properties": {
            "customer": {"type": "string", "description": "full name"},
            "order_date": {"type": "string", "description": "YYYY-MM-DD"},
            "total": {"type": "number", "description": "amount, no symbol"},
            "currency": {"enum": ["USD", "EUR", "GBP"]},
            "quantity": {"type": "integer"},
            "express": {"type": "boolean"},
            "coupon": {"type": "string", "description": 'code, or "" if none'},
        },
        "required": [
            "customer",
            "order_date",
            "total",
            "currency",
            "quantity",
            "express",
            "coupon",
        ],
        "additionalProperties": False,
    },
    "event": {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "date": {"type": "string", "description": "YYYY-MM-DD"},
            "start_time": {"type": "string", "description": "HH:MM, 24-hour"},
            "city": {"type": "string"},
            "capacity": {"type": "integer"},
            "virtual": {"type": "boolean"},
            "organizer": {"type": "string", "description": 'name, or "" if none'},
        },
        "required": [
            "title",
            "date",
            "start_time",
            "city",
            "capacity",
            "virtual",
            "organizer",
        ],
        "additionalProperties": False,
    },
    "contact": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "email": {"type": "string"},
            "city": {"type": "string"},
            "role": {"enum": list(ROLES)},
            "start_year": {"type": "integer"},
            "remote": {"type": "boolean"},
            "manager": {"type": "string", "description": 'name, or "" if none'},
        },
        "required": [
            "name",
            "email",
            "city",
            "role",
            "start_year",
            "remote",
            "manager",
        ],
        "additionalProperties": False,
    },
}


# --- surface forms ---------------------------------------------------------


def _date(r: random.Random, d: dt.date) -> str:
    m = d.strftime("%B")
    return r.choice(
        [
            f"{m} {d.day}, {d.year}",
            f"{d.day} {m} {d.year}",
            f"{m[:3]} {d.day}, {d.year}",
            d.isoformat(),
            f"{m} {d.day}{_suffix(d.day)}, {d.year}",
        ]
    )


def _suffix(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _time(r: random.Random, h: int, mi: int) -> str:
    h12 = h % 12 or 12
    ap = "am" if h < 12 else "pm"
    return r.choice(
        [
            f"{h:02d}:{mi:02d}",
            f"{h12}:{mi:02d} {ap}",
            f"{h12}:{mi:02d}{ap.upper()}",
            f"{h12}:{mi:02d} {ap.upper()}",
        ]
    )


def _money(r: random.Random, amount: float, cur: str) -> str:
    sym = CURRENCIES[cur]
    a = f"{amount:,.2f}"
    return r.choice([f"{sym}{a}", f"{a} {cur}", f"{cur} {a}", f"{sym}{a} {cur}"])


def _count(r: random.Random, n: int) -> str:
    words = "zero one two three four five six seven eight nine ten twelve".split()
    if n <= 10 and r.random() < 0.4:
        return words[n]
    return str(n)


def _name(r: random.Random) -> str:
    return f"{r.choice(FIRST)} {r.choice(LAST)}"


def _date_draw(r: random.Random) -> dt.date:
    return dt.date(2024, 1, 1) + dt.timedelta(days=r.randrange(0, 900))


# --- records ---------------------------------------------------------------


def _order(r: random.Random) -> tuple[dict, dict]:
    cur = r.choice(list(CURRENCIES))
    f = {
        "customer": _name(r),
        "order_date": _date_draw(r).isoformat(),
        "total": round(r.uniform(5, 2500), 2),
        "currency": cur,
        "quantity": r.randint(1, 40),
        "express": r.random() < 0.4,
        "coupon": r.choice(["SAVE10", "WELCOME5", "SPRING24", "VIP20", "FREESHIP"])
        if r.random() < 0.45
        else "",
    }
    s = {
        "c": f["customer"],
        "d": _date(r, dt.date.fromisoformat(f["order_date"])),
        "t": _money(r, f["total"], cur),
        "q": _count(r, f["quantity"]),
        "p": r.choice(PRODUCTS),
        "x": r.choice(["express shipping", "next-day delivery", "rush shipping"])
        if f["express"]
        else r.choice(["standard shipping", "regular ground delivery"]),
        "k": f["coupon"],
        "n": str(r.randint(10000, 99999)),
        "b": str(r.randint(2, 9)),
    }
    return f, s


def _event(r: random.Random) -> tuple[dict, dict]:
    h, mi = r.randint(7, 21), r.choice([0, 15, 30, 45])
    f = {
        "title": f"{r.choice(EVENT_WORDS)} {r.choice(EVENT_KINDS)}",
        "date": _date_draw(r).isoformat(),
        "start_time": f"{h:02d}:{mi:02d}",
        "city": r.choice(CITIES),
        "capacity": r.choice([20, 25, 30, 40, 50, 60, 75, 80, 100, 120, 150, 200]),
        "virtual": r.random() < 0.35,
        "organizer": _name(r) if r.random() < 0.5 else "",
    }
    s = {
        "ti": f["title"],
        "d": _date(r, dt.date.fromisoformat(f["date"])),
        "tm": _time(r, h, mi),
        "ci": f["city"],
        "cap": str(f["capacity"]),
        "v": r.choice(["streamed online", "held virtually", "online-only"])
        if f["virtual"]
        else r.choice(["in person", "on site"]),
        "o": f["organizer"],
        "n": str(r.randint(2, 12)),
        "y": (lambda k: f"{k}{_suffix(k)}")(r.randint(2, 15)),
    }
    return f, s


def _contact(r: random.Random) -> tuple[dict, dict]:
    first, last = r.choice(FIRST), r.choice(LAST)
    role = r.choice(ROLES)
    ro = r.choice(ROLE_WORDS[role])
    f = {
        "name": f"{first} {last}",
        "email": f"{first.lower()}.{last.lower()}@{r.choice(['acme.io', 'northwind.com', 'globex.org', 'initech.net'])}",
        "city": r.choice(CITIES),
        "role": role,
        "start_year": r.randint(2012, 2025),
        "remote": r.random() < 0.4,
        "manager": _name(r) if r.random() < 0.5 else "",
    }
    s = {
        "na": f["name"],
        "fi": first,
        "e": f["email"],
        "ci": f["city"],
        "ro": ro,
        "aro": ("an " if ro[0] in "aeiou" else "a ") + ro,
        "sy": str(f["start_year"]),
        "rm": r.choice(["works remotely", "is fully remote", "is remote"])
        if f["remote"]
        else r.choice(["works from the office", "is office-based"]),
        "m": f["manager"],
        "n": str(r.randint(100, 999)),
        "a": str(r.randint(24, 61)),
    }
    return f, s


# --- templates -------------------------------------------------------------
# Each template is (kind, text, optional clause). The optional clause is
# added only when its field is present; every other field's value always
# appears in the text. Templates 0-9 of each kind are training templates,
# 10-13 are held-out templates.

ORDER_T = [
    "{c} placed order #{n} on {d}: {q} {p} for {t}, sent by {x}.",
    "Order #{n} ({d}). Customer: {c}. Items: {q} x {p}. Total charged: {t}. Shipping: {x}.",
    "On {d}, {c} bought {q} {p}. The bill came to {t} and they chose {x}.",
    "Hi team, {c} just ordered {q} {p} ({t}) on {d}. Please ship with {x}. Ref #{n}.",
    "Receipt #{n}\nDate: {d}\nBuyer: {c}\nQty: {q} {p}\nAmount: {t}\nDelivery: {x}",
    "{c} called on {d} to order {q} {p}; we quoted {t} including {x}. It ships in {b} boxes.",
    "Purchase logged {d} for {c}: {q} units of {p}, {t} total, {x}.",
    "We received {c}'s order (#{n}) on {d} for {q} {p}. Total: {t}. {x} selected.",
    "Invoice for {c}, dated {d}: {p} x{q}, grand total {t}, shipping method {x}.",
    "New order from {c}! {q} {p}, {t}, placed {d}, {x}. Order number {n}.",
    "Can you confirm the order {c} made on {d}? It was {q} {p}, {t}, with {x}. Ticket {n}.",
    "Summary: buyer {c} | date {d} | {q} {p} | {t} | {x} | packed in {b} boxes",
    "{d} — {c} ordered {p} ({q} of them). Charge: {t}. Shipping choice: {x}.",
    "Note from support (case {n}): {c} purchased {q} {p} for {t} on {d} and asked for {x}.",
]
ORDER_OPT = [
    " Coupon {k} was applied.",
    " They used the code {k}.",
    " Discount code: {k}.",
]

EVENT_T = [
    "The {ti} takes place in {ci} on {d}, starting at {tm}. It is {v} and capped at {cap} attendees.",
    "Save the date: {ti}, {d}, {tm}, {ci}. Seats: {cap}. Format: {v}.",
    "Join us for the {ti}! {d} at {tm} in {ci}. Only {cap} spots, {v}. Doors open {n} minutes early.",
    "Event: {ti}\nWhen: {d}, {tm}\nWhere: {ci}\nCapacity: {cap}\nFormat: {v}",
    "This year's {ti} (our {y} edition) will be {v} in {ci} on {d}, beginning {tm}, room for {cap} people.",
    "Reminder that the {ti} starts at {tm} on {d}. Location {ci}, {v}, max {cap} guests.",
    "{ci} hosts the {ti} on {d}. Kickoff {tm}. It's {v}; {cap} tickets available.",
    "We are excited to announce the {ti} on {d} in {ci}. Starts {tm}, {v}, limited to {cap} participants.",
    "Calendar: {d} {tm} — {ti} ({ci}), {v}, {cap} max.",
    "The {ti} is set for {d} at {tm}. Venue city: {ci}. {cap} seats, {v}. Expect {n} speakers.",
    "Quick update on the {ti}: it moves to {d}, still {tm}, still in {ci}, {v}, cap {cap}.",
    "RSVP open for the {ti} — {ci}, {d}, {tm}. {v}. We can take {cap} people this time.",
    "{d}, {tm}: the {ti} returns to {ci} for the {y} time. Format {v}, {cap} attendees max.",
    "Flyer text: {ti} / {ci} / {d} / {tm} / {v} / capacity {cap}",
]
EVENT_OPT = [
    " Organized by {o}.",
    " The organizer is {o}.",
    " Questions go to {o}, who is running it.",
]

CONTACT_T = [
    "{na} is {aro} based in {ci} who joined in {sy} and {rm}. Email: {e}.",
    "Name: {na}\nEmail: {e}\nCity: {ci}\nRole: {ro}\nStarted: {sy}\nRemote: {rm}",
    "Meet {fi}! {na} has worked as {aro} since {sy}, lives in {ci}, and {rm}. Reach them at {e}.",
    "New hire record: {na} ({e}), {ro}, {ci} office region, start year {sy}; {rm}.",
    "{na}, {ro}, {ci}. Joined {sy}. {rm}. Contact {e}. Desk {n}.",
    "Directory entry for {na}: {ro} in {ci}, with us since {sy}, {rm}, email {e}.",
    "From HR: {na} ({e}) started as {aro} in {sy}. Based in {ci}; {rm}.",
    "{na} ({a}) {rm}, out of {ci}, as our {ro} since {sy}. Email {e}.",
    "Profile — {na} · {ro} · {ci} · since {sy} · {rm} · {e}",
    "Please add {na} to the {ci} list: {ro}, joined {sy}, {rm}, {e}.",
    "Intro: this is {na}, {aro} from {ci}. They came on board in {sy}, {rm}, and you can email {e}.",
    "Badge request #{n}: {na}, {e}, role {ro}, site {ci}, start {sy}, {rm}.",
    "{fi} {rm}. Full name {na}; {ro} in {ci} since {sy}; email {e}.",
    "Org chart update: {na} ({ro}, {ci}, joined {sy}) {rm}. Mail: {e}.",
]
CONTACT_OPT = [
    " Reports to {m}.",
    " Their manager is {m}.",
    " {m} manages them.",
]

KINDS = {
    "order": (_order, ORDER_T, ORDER_OPT, "k"),
    "event": (_event, EVENT_T, EVENT_OPT, "o"),
    "contact": (_contact, CONTACT_T, CONTACT_OPT, "m"),
}
TRAIN_TEMPLATES = range(0, 10)
HELDOUT_TEMPLATES = range(10, 14)
SIZES = {"train": 3000, "heldout": 300}
SEED_BASE = {"train": 0, "heldout": 1_000_000}


def make_row(seed: int, split: str) -> dict:
    """One example, a pure function of (seed, split)."""
    r = random.Random(f"rlsmith-json-{split}-{seed}")
    kind = r.choice(list(KINDS))
    draw, templates, opts, opt_key = KINDS[kind]
    fields, slots = draw(r)
    ids = TRAIN_TEMPLATES if split == "train" else HELDOUT_TEMPLATES
    tid = r.choice(list(ids))
    if "x{q}" in templates[tid]:  # "x5", never "xfive"
        slots = dict(slots, q=str(fields["quantity"]))
    text = templates[tid].format(**slots)
    if slots[opt_key]:
        text += r.choice(opts).format(**slots)
    return {
        "id": f"{split}-{seed}",
        "kind": kind,
        "template": tid,
        "text": text,
        "schema": SCHEMAS[kind],
        "fields": fields,
    }


def rows(split: str, n: int | None = None) -> list[dict]:
    """The split's rows (train: 3,000; held-out: 300 unless n is given)."""
    n = SIZES[split] if n is None else n
    return [make_row(SEED_BASE[split] + i, split) for i in range(n)]


def prompt(row: dict) -> list[dict]:
    schema = json.dumps(row["schema"], separators=(",", ":"))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Schema: {schema}\n\nText:\n{row['text']}"},
    ]


def schema(row: dict) -> dict:
    """The row's JSON schema, for constrained decoding."""
    return row["schema"]
