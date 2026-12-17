"""Phrasing templates for planner training data, split into train and test.

The test templates are the benchmark's own: the six fare templates of `prv.bench.fare.TEMPLATES` and the
fare-rule phrasings of `prv.bench.policy.TEMPLATES`, plus personalised and composite templates defined here.
No training query may use them, so the test set measures phrasings the planner never saw (design 5.2).
Train templates express every field the test templates express, in other words, and add what the test
templates never show (infants, "earliest").

Every template writes every field its plan sets: a field missing from the query would teach the model to
invent it. The test fare templates cannot write infants or "earliest", so test plans never use them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from prv.bench.fare import TEMPLATES as BENCH_FARE
from prv.bench.policy import TEMPLATES as BENCH_POLICY
from prv.normalize.dates import MONTHS, to_gds
from prv.schema import SearchPlan


@dataclass(frozen=True)
class PlanSpec:
    """A gold plan plus the words a template needs to write it."""

    plan: SearchPlan
    origin_name: str | None = None   # city name, or the code when no plain name reads back to it
    dest_name: str | None = None
    carrier: str | None = None       # policy questions
    fare_code: str | None = None     # policy questions: a fare basis or brand
    policy_kind: str | None = None


@dataclass(frozen=True)
class Template:
    name: str
    plan_type: str                   # fare | policy | personalised | composite
    style: str                       # gds | loose | plain
    render: Callable[[PlanSpec], str]
    shape: str | None = None         # composite only: rules (fare + rule question) | group | alternative


POLICY_KINDS: tuple[str, ...] = tuple(BENCH_POLICY)


def _fare(spec: PlanSpec) -> SearchPlan:
    return spec.plan.steps[0] if spec.plan.steps else spec.plan


def _names(spec: PlanSpec, p: SearchPlan) -> tuple[str, str]:
    return spec.origin_name or p.origin, spec.dest_name or p.dest


def _k(amount: int) -> str:
    return f"{amount / 1000:g}k"


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _party_gds(p: SearchPlan, sep: str = " ") -> str:
    parts = [f"{p.pax.adt}ADT"]
    if p.pax.chd:
        parts.append(f"{p.pax.chd}CHD")
    if p.pax.inf:
        parts.append(f"{p.pax.inf}INF")
    return sep.join(parts)


def _party_words(p: SearchPlan, joiner: str = ", ", last: str = " and ") -> str:
    """'3 pax' for adults only; else '2 adults, 1 child and 1 infant'."""
    if not (p.pax.chd or p.pax.inf):
        return f"{p.pax.adt} pax"
    parts = [_plural(p.pax.adt, "adult", "adults")]
    if p.pax.chd:
        parts.append(_plural(p.pax.chd, "child", "children"))
    if p.pax.inf:
        parts.append(_plural(p.pax.inf, "infant", "infants"))
    return joiner.join(parts[:-1]) + last + parts[-1]


def _party_plain(p: SearchPlan) -> str:
    parts = [_plural(p.pax.adt, "adult", "adults")]
    if p.pax.chd:
        parts.append(_plural(p.pax.chd, "kid", "kids"))
    if p.pax.inf:
        parts.append(_plural(p.pax.inf, "baby", "babies"))
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _earliest(p: SearchPlan) -> bool:
    return p.sort == "departure"


# ---- train fare templates ---------------------------------------------------------------------------------

def _tr_gds_glued(spec: PlanSpec) -> str:
    p = _fare(spec)
    text = f"{p.origin}{p.dest} {to_gds(p.date)} {_party_gds(p)}"
    if p.date_flex_days:
        text += f" ±{p.date_flex_days}D"
    if p.baggage_kg:
        text += f" BAGGAGE {p.baggage_kg}KG"
    if p.max_price_per_pax:
        text += f" UPTO {p.max_price_per_pax}"
    if p.airline:
        text += f" CARRIER {p.airline}"
    return text + (" EARLIEST" if _earliest(p) else " LOWEST FARE")


def _tr_gds_slash(spec: PlanSpec) -> str:
    p = _fare(spec)
    text = f"{p.origin}/{p.dest} {p.date.day}{MONTHS[p.date.month - 1]} ADT{p.pax.adt}"
    if p.pax.chd:
        text += f" CHD{p.pax.chd}"
    if p.pax.inf:
        text += f" INF{p.pax.inf}"
    if p.date_flex_days:
        text += f" {p.date_flex_days} DAYS EITHER SIDE"
    if p.baggage_kg:
        text += f" {p.baggage_kg}KG BAG"
    if p.max_price_per_pax:
        text += f" BELOW {p.max_price_per_pax}/PAX"
    if p.airline:
        text += f" {p.airline} FLIGHTS ONLY"
    return text + (" FIRST FLIGHT" if _earliest(p) else "")


def _tr_gds_iso(spec: PlanSpec) -> str:
    p = _fare(spec)
    text = f"{p.date.isoformat()} {p.origin} {p.dest} {p.pax.adt} ADT"
    if p.pax.chd:
        text += f" {p.pax.chd} CHD"
    if p.pax.inf:
        text += f" {p.pax.inf} INF"
    if p.date_flex_days:
        text += f" FLEX {p.date_flex_days} DAYS EACH WAY"
    if p.baggage_kg:
        text += f" MIN {p.baggage_kg}KG"
    if p.max_price_per_pax:
        text += f" MAX INR {p.max_price_per_pax}"
    if p.airline:
        text += f" AIRLINE {p.airline}"
    return text + (" EARLIEST DEP" if _earliest(p) else " CHEAPEST FARE")


def _tr_gds_k(spec: PlanSpec) -> str:
    p = _fare(spec)
    text = f"{p.origin}-{p.dest} {to_gds(p.date)} {_party_gds(p, '/')}"
    if p.baggage_kg:
        text += f" {p.baggage_kg}KG"
    if p.max_price_per_pax:
        text += f" {_k(p.max_price_per_pax).upper()} MAX"
    if p.airline:
        text += f" ONLY {p.airline}"
    if p.date_flex_days:
        text += f" {p.date_flex_days}D FLEX"
    return text + (" FIRST AVAIL" if _earliest(p) else " BEST PRICE")


def _tr_loose_short(spec: PlanSpec) -> str:
    p = _fare(spec)
    text = f"{p.origin.lower()} {p.dest.lower()} {p.date.day} {MONTHS[p.date.month - 1].lower()} {_party_words(p, ' ', ' ')}"
    if p.baggage_kg:
        text += f" {p.baggage_kg}kg baggage"
    if p.max_price_per_pax:
        text += f" upto {p.max_price_per_pax}"
    if p.airline:
        text += f" only on {p.airline}"
    if p.date_flex_days:
        text += f" dates flexible by {p.date_flex_days} days"
    return text + (" earliest pls" if _earliest(p) else " best fare pls")


def _tr_loose_need(spec: PlanSpec) -> str:
    p = _fare(spec)
    text = f"pls check {p.origin.lower()} to {p.dest.lower()} {p.date.day:02d}/{p.date.month:02d} for {_party_words(p)}"
    if p.baggage_kg:
        text += f", {p.baggage_kg} kgs check in"
    if p.max_price_per_pax:
        text += f", budget {_k(p.max_price_per_pax)} per head"
    if p.airline:
        text += f", {p.airline} carrier only"
    if p.date_flex_days:
        text += f", {p.date_flex_days} days flex"
    return text + (", earliest one" if _earliest(p) else ", cheapest")


def _tr_loose_city(spec: PlanSpec) -> str:
    p = _fare(spec)
    origin, dest = _names(spec, p)
    text = f"{origin} to {dest} {p.date.day} {MONTHS[p.date.month - 1].title()} {_party_words(p, ' + ', ' + ')}"
    if p.baggage_kg:
        text += f" with {p.baggage_kg} kilo luggage"
    if p.max_price_per_pax:
        text += f" max ₹{p.max_price_per_pax:,} pp"
    if p.airline:
        text += f" fly {p.airline}"
    if p.date_flex_days:
        text += f" can shift {p.date_flex_days} days"
    return text + (" first available" if _earliest(p) else " lowest")


def _tr_plain_book(spec: PlanSpec) -> str:
    p = _fare(spec)
    origin, dest = _names(spec, p)
    which = "the earliest flight" if _earliest(p) else "a good fare"
    text = f"I need {which} from {origin} to {dest} on {p.date.day} {p.date:%B} for {_party_plain(p)}"
    if p.baggage_kg:
        text += f", carrying {p.baggage_kg} kg of luggage"
    if p.max_price_per_pax:
        text += f", spending no more than ₹{p.max_price_per_pax} per traveller"
    if p.airline:
        text += f", flying with {p.airline}"
    if p.date_flex_days:
        text += f", give or take {p.date_flex_days} days"
    return text + "."


def _tr_plain_iso(spec: PlanSpec) -> str:
    p = _fare(spec)
    origin, dest = _names(spec, p)
    which = "the earliest" if _earliest(p) else "the cheapest"
    text = f"Show {which} options {origin} → {dest} for {p.date.isoformat()}, {_party_plain(p)}"
    if p.baggage_kg:
        text += f", {p.baggage_kg} kg bags"
    if p.max_price_per_pax:
        text += f", at most {p.max_price_per_pax} rupees each"
    if p.airline:
        text += f", airline {p.airline}"
    if p.date_flex_days:
        text += f", dates ±{p.date_flex_days} days"
    return text + "."


def _tr_plain_question(spec: PlanSpec) -> str:
    p = _fare(spec)
    origin, dest = _names(spec, p)
    text = f"Do you have {origin}-{dest} on {p.date:%B} {p.date.day} for {_party_plain(p)}?"
    if p.baggage_kg:
        text += f" Need {p.baggage_kg}kg."
    if p.max_price_per_pax:
        text += f" Up to {_k(p.max_price_per_pax)} per person."
    if p.airline:
        text += f" {p.airline} please."
    if p.date_flex_days:
        text += f" Dates can move {p.date_flex_days} days."
    if _earliest(p):
        text += " Earliest one."
    return text


def _tr_mixed_from(spec: PlanSpec) -> str:
    p = _fare(spec)
    origin, dest = _names(spec, p)
    text = f"{_party_words(p)} from {origin} to {dest} on {p.date.day:02d}/{p.date.month:02d}"
    if p.baggage_kg:
        text += f" with {p.baggage_kg}kg"
    if p.max_price_per_pax:
        text += f" under {p.max_price_per_pax} each"
    if p.airline:
        text += f" {p.airline} flight"
    if p.date_flex_days:
        text += f" flexi {p.date_flex_days} days"
    return text + (" earliest dep" if _earliest(p) else "")


TRAIN_FARE = [
    Template("tr_gds_glued", "fare", "gds", _tr_gds_glued),
    Template("tr_gds_slash", "fare", "gds", _tr_gds_slash),
    Template("tr_gds_iso", "fare", "gds", _tr_gds_iso),
    Template("tr_gds_k", "fare", "gds", _tr_gds_k),
    Template("tr_loose_short", "fare", "loose", _tr_loose_short),
    Template("tr_loose_need", "fare", "loose", _tr_loose_need),
    Template("tr_loose_city", "fare", "loose", _tr_loose_city),
    Template("tr_mixed_from", "fare", "loose", _tr_mixed_from),
    Template("tr_plain_book", "fare", "plain", _tr_plain_book),
    Template("tr_plain_iso", "fare", "plain", _tr_plain_iso),
    Template("tr_plain_question", "fare", "plain", _tr_plain_question),
]


def _bench_fare(render) -> Callable[[PlanSpec], str]:
    def wrapped(spec: PlanSpec) -> str:
        p = _fare(spec)
        origin, dest = _names(spec, p)
        return render(p, origin, dest)
    return wrapped


TEST_FARE = [Template(name, "fare", style, _bench_fare(render))
             for style, entries in BENCH_FARE.items() for name, render in entries]


# ---- policy -----------------------------------------------------------------------------------------------

_TRAIN_POLICY = [
    ("tr_pol_refund_possible", "loose", "{c} fare {f} refund possible?"),
    ("tr_pol_refund_policy", "loose", "refund policy for {c} {f}"),
    ("tr_pol_date_changed", "plain", "{c} {f}: can the date be changed?"),
    ("tr_pol_change_charges", "gds", "DATE CHANGE CHARGES {c} {f}"),
    ("tr_pol_canx_charges", "loose", "cancellation charges for {c} {f} ticket"),
    ("tr_pol_no_show", "gds", "{c} {f} NO-SHOW PENALTY?"),
    ("tr_pol_baggage", "loose", "what's the baggage allowance on {c} {f}"),
    ("tr_pol_fare_rules", "gds", "{c} FARE RULES {f}"),
    ("tr_pol_min_stay", "plain", "Tell me the minimum stay requirement for {c} {f}."),
    ("tr_pol_advance", "loose", "how many days advance purchase for {c} {f}"),
    ("tr_pol_max_stay", "gds", "{c} {f} MAXIMUM STAY?"),
]


def _policy(fmt: str) -> Callable[[PlanSpec], str]:
    return lambda spec: fmt.format(c=spec.carrier, f=spec.fare_code)


TRAIN_POLICY = [Template(name, "policy", style, _policy(fmt)) for name, style, fmt in _TRAIN_POLICY]
TEST_POLICY = [Template(f"policy_{kind}_{style}", "policy", style, _policy(fmt))
               for kind, styles in BENCH_POLICY.items() for style, fmt in styles.items()]


# ---- personalised -----------------------------------------------------------------------------------------

def _agency(fmt: str) -> Callable[[PlanSpec], str]:
    return lambda spec: fmt.format(a=spec.plan.agency_id)


TRAIN_PERSONALISED = [
    Template("tr_ag_top_fares", "personalised", "loose", _agency("{a} top fares this week")),
    Template("tr_ag_recommend_routes", "personalised", "loose", _agency("recommend routes for {a}")),
    Template("tr_ag_book_next", "personalised", "plain", _agency("What should agency {a} book next?")),
    Template("tr_ag_suggestions", "personalised", "loose", _agency("{a} suggestions pls")),
    Template("tr_ag_deals", "personalised", "gds", _agency("PERSONALISED DEALS {a}")),
    Template("tr_ag_usual", "personalised", "plain", _agency("Show {a} the routes they usually sell.")),
]
TEST_PERSONALISED = [
    Template("te_ag_recommendations", "personalised", "gds", _agency("{a} RECOMMENDATIONS")),
    Template("te_ag_best_options", "personalised", "plain", _agency("Suggest the best options for agent {a}.")),
    Template("te_ag_picks", "personalised", "loose", _agency("best picks for {a}")),
]


# ---- composite --------------------------------------------------------------------------------------------

def _then(fare_render: Callable[[PlanSpec], str], suffix: str) -> Callable[[PlanSpec], str]:
    return lambda spec: fare_render(spec) + suffix


_TRAIN = {t.name: t.render for t in TRAIN_FARE}
_TEST = {t.name: t.render for t in TEST_FARE}

TRAIN_COMPOSITE = [
    Template("tr_comp_rules_glued", "composite", "gds", _then(_TRAIN["tr_gds_glued"], " CANX CHARGES?"), "rules"),
    Template("tr_comp_rules_short", "composite", "loose", _then(_TRAIN["tr_loose_short"], " refund possible?"), "rules"),
    Template("tr_comp_rules_book", "composite", "plain",
             _then(_TRAIN["tr_plain_book"], " Also, can the date be changed later?"), "rules"),
    Template("tr_comp_rules_from", "composite", "loose",
             _then(_TRAIN["tr_mixed_from"], ", what's the no-show penalty?"), "rules"),
    Template("tr_comp_group_slash", "composite", "gds", _TRAIN["tr_gds_slash"], "group"),
    Template("tr_comp_group_iso", "composite", "plain", _TRAIN["tr_plain_iso"], "group"),
    Template("tr_comp_alt_need", "composite", "loose",
             _then(_TRAIN["tr_loose_need"], ", if sold out suggest alternative"), "alternative"),
    Template("tr_comp_alt_iso", "composite", "gds", _then(_TRAIN["tr_gds_iso"], " ELSE NEXT AVAIL"), "alternative"),
    Template("tr_comp_alt_question", "composite", "plain",
             _then(_TRAIN["tr_plain_question"], " Otherwise suggest another option."), "alternative"),
]
TEST_COMPOSITE = [
    Template("te_comp_rules_plain", "composite", "plain", _then(_TEST["plain_a"], " Is it refundable?"), "rules"),
    Template("te_comp_rules_gds", "composite", "gds", _then(_TEST["gds_a"], " CANX FEE?"), "rules"),
    Template("te_comp_group_loose", "composite", "loose", _TEST["loose_a"], "group"),
    Template("te_comp_alt_gds", "composite", "gds", _then(_TEST["gds_b"], " IF SOLD OUT ALTERNATIVE"), "alternative"),
]


# ---- fresh: held out from training AND never used to tune the rule-based planner ---------------------------
# Written on 11 Dec 2026, before either planner was run on them, and not changed after seeing results. The
# test templates above are the ones the rule planner was refined against in Phase 1 (it scores about 98% on
# them, 50% on the train phrasings), so this set is the fair comparison for RQ3. Every fresh fare template
# writes every field, infants and "earliest" included.

def _ordinal(day: int) -> str:
    suffix = "th" if 11 <= day % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return f"{day}{suffix}"


def _fr_gds_avail(spec: PlanSpec) -> str:
    p = _fare(spec)
    text = f"AVL {p.origin} {p.dest} {to_gds(p.date)} ADT/{p.pax.adt}"
    if p.pax.chd:
        text += f" CNN/{p.pax.chd}"
    if p.pax.inf:
        text += f" INF/{p.pax.inf}"
    if p.date_flex_days:
        text += f" RANGE {p.date_flex_days}D"
    if p.baggage_kg:
        text += f" FBA {p.baggage_kg}K"
    if p.max_price_per_pax:
        text += f" FARE<{p.max_price_per_pax}"
    if p.airline:
        text += f" /A{p.airline}"
    return text + (" EARLIEST FIRST" if _earliest(p) else " SORT FARE")


def _fr_gds_dash(spec: PlanSpec) -> str:
    p = _fare(spec)
    text = f"{p.origin}-{p.dest}/{to_gds(p.date)}/{_party_gds(p, '+')}"
    if p.baggage_kg:
        text += f"/BAG{p.baggage_kg}"
    if p.max_price_per_pax:
        text += f"/MAXFARE {p.max_price_per_pax}"
    if p.airline:
        text += f"/CXR {p.airline}"
    if p.date_flex_days:
        text += f"/+{p.date_flex_days}-{p.date_flex_days}DAYS"
    return text + ("/EARLY DEP" if _earliest(p) else "/LOW")


def _fr_loose_chat(spec: PlanSpec) -> str:
    p = _fare(spec)
    who = [_plural(p.pax.adt, "grown-up", "grown-ups")]
    if p.pax.chd:
        who.append(_plural(p.pax.chd, "kid", "kids"))
    if p.pax.inf:
        who.append(_plural(p.pax.inf, "lap infant", "lap infants"))
    text = (f"hey can u check {p.origin.lower()}-{p.dest.lower()} {_ordinal(p.date.day)} "
            f"{MONTHS[p.date.month - 1].lower()} for {', '.join(who)}")
    if p.baggage_kg:
        text += f", bag {p.baggage_kg} kg"
    if p.max_price_per_pax:
        text += f", within {_k(p.max_price_per_pax)}"
    if p.airline:
        text += f", stick to {p.airline}"
    if p.date_flex_days:
        text += f", can do {p.date_flex_days} days before or after"
    return text + (", earliest flight" if _earliest(p) else ", cheapest one")


def _fr_loose_codes(spec: PlanSpec) -> str:
    p = _fare(spec)
    text = f"{p.origin.lower()}{p.dest.lower()} {to_gds(p.date).lower()} x{p.pax.adt}"
    if p.pax.chd:
        text += f" +{p.pax.chd}chd"
    if p.pax.inf:
        text += f" +{p.pax.inf}inf"
    if p.max_price_per_pax:
        text += f" <{p.max_price_per_pax}"
    if p.baggage_kg:
        text += f" {p.baggage_kg}kgs"
    if p.airline:
        text += f" {p.airline} airline"
    if p.date_flex_days:
        text += f" window {p.date_flex_days} days"
    return text + (" first one out" if _earliest(p) else "")


def _fr_plain_email(spec: PlanSpec) -> str:
    p = _fare(spec)
    origin, dest = _names(spec, p)
    who = [_plural(p.pax.adt, "adult", "adults")]
    if p.pax.chd:
        who.append(_plural(p.pax.chd, "child (age 6)", "children (ages 5 and 8)"))
    if p.pax.inf:
        who.append(_plural(p.pax.inf, "infant", "infants"))
    which = "the earliest departure" if _earliest(p) else "the lowest fare"
    text = (f"Dear team, kindly quote {which} from {origin} to {dest} on {p.date:%d %b %Y} for "
            f"{', '.join(who[:-1]) + ' and ' + who[-1] if len(who) > 1 else who[0]}.")
    if p.max_price_per_pax:
        text += f" Fare not exceeding INR {p.max_price_per_pax:,} per passenger."
    if p.baggage_kg:
        text += f" {p.baggage_kg} kg checked baggage included."
    if p.airline:
        text += f" Operated by {p.airline}."
    if p.date_flex_days:
        text += f" We can travel {p.date_flex_days} days earlier or later."
    return text


def _fr_plain_spoken(spec: PlanSpec) -> str:
    p = _fare(spec)
    origin, dest = _names(spec, p)
    text = (f"Client needs to get to {dest} from {origin} on the {_ordinal(p.date.day)} of {p.date:%B}, "
            f"{_party_plain(p)}")
    if p.max_price_per_pax:
        text += f"; keep it under {p.max_price_per_pax} rupees a head"
    if p.baggage_kg:
        text += f"; needs {p.baggage_kg} kilos of baggage"
    if p.airline:
        text += f"; has to be {p.airline}"
    if p.date_flex_days:
        text += f"; a {p.date_flex_days}-day margin on dates is fine"
    return text + ("; earliest possible." if _earliest(p) else "; whatever is cheapest.")


FRESH_FARE = [
    Template("fr_gds_avail", "fare", "gds", _fr_gds_avail),
    Template("fr_gds_dash", "fare", "gds", _fr_gds_dash),
    Template("fr_loose_chat", "fare", "loose", _fr_loose_chat),
    Template("fr_loose_codes", "fare", "loose", _fr_loose_codes),
    Template("fr_plain_email", "fare", "plain", _fr_plain_email),
    Template("fr_plain_spoken", "fare", "plain", _fr_plain_spoken),
]

_FRESH_POLICY = [
    ("fr_pol_cxl_rules", "gds", "{c}/{f} CXL RULES"),
    ("fr_pol_refund_conditions", "plain", "Need the refund conditions for {c} fare basis {f}."),
    ("fr_pol_deducted", "loose", "if pax cancels {c} {f} how much gets deducted"),
    ("fr_pol_reissue", "gds", "{c} {f} REISSUE CHARGES?"),
    ("fr_pol_changeable", "plain", "Is the {f} fare on {c} changeable?"),
    ("fr_pol_stay", "plain", "Minimum and maximum stay for {c} {f}?"),
    ("fr_pol_ap", "gds", "{c} {f} AP REQUIREMENT"),
    ("fr_pol_no_shows", "loose", "what happens if my pax no shows on {c} {f}"),
]
FRESH_POLICY = [Template(name, "policy", style, _policy(fmt)) for name, style, fmt in _FRESH_POLICY]

FRESH_PERSONALISED = [
    Template("fr_ag_trending", "personalised", "loose", _agency("{a} - what's trending for them?")),
    Template("fr_ag_pull_up", "personalised", "plain", _agency("Pull up recommendations, agency {a}.")),
    Template("fr_ag_profile", "personalised", "gds", _agency("{a} PROFILE FARES")),
]

_FRESH = {t.name: t.render for t in FRESH_FARE}
FRESH_COMPOSITE = [
    Template("fr_comp_rules_email", "composite", "plain",
             _then(_FRESH["fr_plain_email"], " Please also confirm the cancellation charges."), "rules"),
    Template("fr_comp_rules_chat", "composite", "loose",
             _then(_FRESH["fr_loose_chat"], " and whats the date change fee"), "rules"),
    Template("fr_comp_group_dash", "composite", "gds", _FRESH["fr_gds_dash"], "group"),
    Template("fr_comp_alt_spoken", "composite", "plain",
             _then(_FRESH["fr_plain_spoken"], " If that's full, show the next best option."), "alternative"),
]


TEMPLATES: dict[str, dict[str, list[Template]]] = {
    "train": {"fare": TRAIN_FARE, "policy": TRAIN_POLICY, "personalised": TRAIN_PERSONALISED,
              "composite": TRAIN_COMPOSITE},
    "test": {"fare": TEST_FARE, "policy": TEST_POLICY, "personalised": TEST_PERSONALISED,
             "composite": TEST_COMPOSITE},
    "fresh": {"fare": FRESH_FARE, "policy": FRESH_POLICY, "personalised": FRESH_PERSONALISED,
              "composite": FRESH_COMPOSITE},
}
SPLIT_TEMPLATES = {"train": "train", "dev": "train", "test": "test", "fresh": "fresh"}  # item split -> templates
