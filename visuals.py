"""Shared colors, and the characters and scenes drawn as SVG/HTML strings.

Color is never the only cue: moves carry letters, archetypes differ in body shape,
strategies have a hat and a short code, and conflict lines are dashed.

Streamlit strips inline SVG from HTML, so drawings are embedded as images (as_img).
"""

from __future__ import annotations

import base64
import math
from html import escape
from typing import Sequence

from config import C_TYPE, LW_TYPE, C, D, U
from live import (
    ANGRY, ANNOYED, APART, CONFLICT, COOL, DISAPPOINTED, HAPPY, NEUTRAL, SHOCKED, SMUG, TOGETHER,
    Ring, Round, feeling,
)

INK, MUTED, RULE, CARD, PAGE = "#1E293B", "#64748B", "#E2E8F0", "#FFFFFF", "#FAFAFA"
ARCHETYPE_COLORS = {C_TYPE: "#1E40AF", LW_TYPE: "#D97706"}
MIXED_COLOR = "#8B5CF6"
# Collaborators, Lone Wolves, Mixed: the order used by every line chart
SERIES = (*ARCHETYPE_COLORS.values(), MIXED_COLOR)
ACTION_COLORS = {C: "#047857", D: "#BE123C", U: "#64748B"}
ACTION_NAMES = {C: "Cooperate", D: "Defect", U: "Exit"}
MOOD_STYLES = {  # stroke, opacity, dash pattern, legend text
    TOGETHER: ("#059669", 0.35, "", "mostly cooperated"),
    CONFLICT: ("#BE123C", 0.35, "5 4", "mostly clashed"),
    APART: ("#64748B", 0.13, "", "mostly worked alone"),
}
ARCHETYPE_NAMES = {C_TYPE: "Collaborator", LW_TYPE: "Lone Wolf"}

CSS = f"""
<style>
.st-key-card_play, .st-key-card_ring {{ background: {CARD}; }}
.st-key-move_C button, .st-key-move_D button, .st-key-move_U button {{
  color: #fff; border: none; }}
.st-key-move_C button {{ background: {ACTION_COLORS[C]}; }}
.st-key-move_D button {{ background: {ACTION_COLORS[D]}; }}
.st-key-move_U button {{ background: {ACTION_COLORS[U]}; }}
.st-key-move_C button:hover, .st-key-move_D button:hover, .st-key-move_U button:hover {{
  color: #fff; filter: brightness(1.12); }}
.ipd-ring {{ position: relative; max-width: 640px; margin: auto; }}
.ipd-ring span {{ position: absolute; width: 8%; height: 8%; transform: translate(-50%, -50%);
  border-radius: 50%; }}
.ipd-strip {{ overflow-x: auto; font-size: .8rem; color: {MUTED}; }}
.ipd-strip div {{ display: flex; gap: 3px; align-items: center; margin: 3px 0; }}
.ipd-strip b {{ flex: 0 0 22px; height: 22px; border-radius: 4px; color: #fff;
  text-align: center; line-height: 22px; font-size: .75rem; }}
.ipd-strip span {{ flex: 0 0 42px; }}
.ipd-census {{ width: 100%; border-collapse: collapse; font-size: .85rem; color: {INK}; }}
.ipd-census td {{ padding: 1px 6px; border: none; vertical-align: middle; }}
.ipd-census img {{ width: 34px; height: 40px; display: block; }}
.ipd-census .gone {{ opacity: .35; }}
.ipd-census i {{ display: inline-block; height: 10px; margin-right: 2px; border-radius: 2px; }}
</style>
"""

# Lives inside each SVG, because page styles do not reach into images
SVG_STYLE = (
    "<style>.new{animation:pop .45s ease-out;transform-box:fill-box;transform-origin:center}"
    "@keyframes pop{from{transform:scale(.2);opacity:0}}"
    "@media (prefers-reduced-motion:reduce){.new{animation:none}}</style>"
)

# Drawn for a head whose top edge is at y = -18. All share a dark outline.
_LINE = f'stroke="{INK}" stroke-width="1.5" stroke-linejoin="round"'
HATS = {
    "AlwaysCooperate": (  # pink halo
        '<ellipse cx="0" cy="-26" rx="13" ry="4.5" fill="none" stroke="#EC4899" stroke-width="4"/>'
        '<ellipse cx="0" cy="-26.6" rx="13" ry="4.5" fill="none" stroke="#F9A8D4" stroke-width="1.5"/>'
    ),
    "AlwaysDefect": (  # red horns
        f'<path d="M-16 -9 Q-23 -20 -17 -32 Q-14 -22 -5 -16 Z" fill="#EF4444" {_LINE}/>'
        f'<path d="M16 -9 Q23 -20 17 -32 Q14 -22 5 -16 Z" fill="#EF4444" {_LINE}/>'
    ),
    "AlwaysUnbothered": (  # violet headphones
        f'<path d="M-20 0 A20 22 0 0 1 20 0" fill="none" stroke="{INK}" stroke-width="6"/>'
        '<path d="M-20 0 A20 22 0 0 1 20 0" fill="none" stroke="#A78BFA" stroke-width="3"/>'
        f'<rect x="-25" y="-6" width="9" height="15" rx="4" fill="#7C3AED" {_LINE}/>'
        f'<rect x="16" y="-6" width="9" height="15" rx="4" fill="#7C3AED" {_LINE}/>'
    ),
    "TitForTat": (  # teal fedora, yellow band
        f'<path d="M-12 -14 L-10 -32 Q-5 -35 0 -31 Q5 -35 10 -32 L12 -14 Z" fill="#14B8A6" {_LINE}/>'
        '<path d="M-11.6 -17 L-11 -22 L11 -22 L11.6 -17 Z" fill="#FDE047"/>'
        f'<ellipse cx="0" cy="-14" rx="21" ry="3.5" fill="#0D9488" {_LINE}/>'
    ),
    "WalkAway": (  # green cap, peak to the side
        f'<path d="M-15 -11 A15 16 0 0 1 15 -11 Z" fill="#22C55E" {_LINE}/>'
        '<path d="M-4 -12 Q-4 -22 0 -26 Q4 -22 4 -12 Z" fill="#BBF7D0"/>'
        f'<path d="M7 -14 Q22 -17 29 -11 Q18 -9 7 -10 Z" fill="#15803D" {_LINE}/>'
        f'<circle cx="0" cy="-27" r="2" fill="#15803D" {_LINE}/>'
    ),
    "RetaliateThenWithdraw": (  # silver helmet, red plume
        f'<path d="M-2 -26 Q-4 -41 14 -38 Q22 -35 20 -26 Q12 -33 3 -25 Z" fill="#DC2626" {_LINE}/>'
        f'<path d="M-18 -9 A18 18 0 0 1 18 -9 Z" fill="#CBD5E1" {_LINE}/>'
        f'<rect x="-19" y="-13" width="38" height="4.5" rx="2" fill="#94A3B8" {_LINE}/>'
    ),
    "ArchetypeOpportunist": (  # gold crown with jewels
        f'<path d="M-14 -12 L-17 -31 L-7 -22 L0 -35 L7 -22 L17 -31 L14 -12 Z" fill="#FACC15" {_LINE}/>'
        '<circle cx="-7.5" cy="-16" r="2" fill="#E11D48"/><circle cx="0" cy="-16" r="2" fill="#06B6D4"/>'
        '<circle cx="7.5" cy="-16" r="2" fill="#E11D48"/>'
    ),
    "TeamTrial": (  # orange hard hat, white ridge
        f'<path d="M-15 -13 A15 16 0 0 1 15 -13 Z" fill="#FB923C" {_LINE}/>'
        f'<path d="M-3.5 -13 L-3.5 -30 Q0 -33 3.5 -30 L3.5 -13 Z" fill="#FFFFFF" {_LINE}/>'
        f'<rect x="-21" y="-15" width="42" height="5" rx="2.5" fill="#F97316" {_LINE}/>'
    ),
    "CoolingOff": (  # striped ice-blue bobble hat
        f'<path d="M-16 -12 A16 18 0 0 1 16 -12 Z" fill="#38BDF8" {_LINE}/>'
        '<path d="M-14 -20 L-9 -25 L-5 -20 L0 -25 L5 -20 L9 -25 L14 -20" fill="none" stroke="#fff"'
        ' stroke-width="2.2"/>'
        f'<rect x="-18" y="-16" width="36" height="6" rx="3" fill="#E0F2FE" {_LINE}/>'
        f'<circle cx="0" cy="-33" r="5" fill="#FFFFFF" {_LINE}/>'
    ),
}

FACE_TINTS = {C_TYPE: "#DBEAFE", LW_TYPE: "#FEF3C7"}


def _eyes(radius: float, pupil: float, dx: float = 0, dy: float = 0) -> str:
    return "".join(
        f'<circle cx="{x}" cy="0" r="{radius}" fill="#fff" stroke="{INK}" stroke-width=".8"/>'
        f'<circle cx="{x + dx}" cy="{dy}" r="{pupil}" fill="{INK}"/>'
        for x in (-6, 6)
    )


def _strokes(path: str, width: float = 2) -> str:
    return (
        f'<path d="{path}" fill="none" stroke="{INK}" stroke-width="{width}" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
    )


def _lids(tint: str) -> str:
    """Half-closed eyelids over the eyes."""
    return "".join(
        f'<path d="M{x - 5} 0 A5 5 0 0 1 {x + 5} 0 Z" fill="{tint}"/>' for x in (-6, 6)
    ) + _strokes("M-10.5 0 L-1.5 0 M1.5 0 L10.5 0", 1.4)


def face(feeling: str, tint: str) -> str:
    """Eyes, brows and mouth, drawn on a light patch so they read on any body color."""
    return {
        NEUTRAL: _eyes(4.2, 2) + _strokes("M-3.5 9 Q0 10.5 3.5 9", 1.6),
        HAPPY: (
            _strokes("M-10 1.5 Q-6 -5 -2 1.5 M2 1.5 Q6 -5 10 1.5", 2.2)
            + f'<path d="M-7 5.5 Q0 7 7 5.5 Q6 13.5 0 13.5 Q-6 13.5 -7 5.5 Z" fill="#9F1239" {_LINE}/>'
            '<path d="M-3.5 12.2 Q0 8.5 3.5 12.2 Q0 14 -3.5 12.2 Z" fill="#FB7185"/>'
            '<circle cx="-11" cy="5" r="2.2" fill="#F9A8D4"/><circle cx="11" cy="5" r="2.2" fill="#F9A8D4"/>'
        ),
        SMUG: (
            _eyes(4, 2, 1.2, 0.6) + _strokes("M-11.5 -6.5 L-2 -2.5 M11.5 -6.5 L2 -2.5", 2.4)
            + f'<path d="M-6 8 Q3 11 10 5 Q7 13.5 0 12.5 Q-4 12 -6 8 Z" fill="#fff" {_LINE}/>'
            + _strokes("M0 9.4 L0 12.4 M4 8.6 L4 11.9", 0.9)
        ),
        SHOCKED: (
            _eyes(5.4, 1.5) + _strokes("M-12 -5.5 Q-8 -8.5 -3.5 -8 M12 -5.5 Q8 -8.5 3.5 -8", 1.8)
            + _strokes("M-5 12.5 Q0 6.5 5 12.5", 2.2)
            + '<path d="M11.5 5 Q15 10 11.5 11.5 Q8 10 11.5 5 Z" fill="#38BDF8" stroke="#0369A1"'
            ' stroke-width=".6"/>'
        ),
        ANGRY: (
            _eyes(3.8, 1.9, 0, 0.8) + _strokes("M-12 -6.5 L-1.5 -1.5 M12 -6.5 L1.5 -1.5", 3)
            + f'<rect x="-7" y="7" width="14" height="5.5" rx="1.5" fill="#fff" {_LINE}/>'
            + _strokes("M-3.5 7 L-3.5 12.5 M0 7 L0 12.5 M3.5 7 L3.5 12.5", 0.9)
        ),
        COOL: (
            f'<path d="M-13 -4 L13 -4 L12 1 Q11 5 7 5 Q2.5 5 1.5 -1 L-1.5 -1 Q-2.5 5 -7 5 '
            f'Q-11 5 -12 1 Z" fill="{INK}"/>'
            '<path d="M-9.5 -2.5 L-6.5 -2.5 L-9 2 Z M4.5 -2.5 L7.5 -2.5 L5 2 Z" fill="#94A3B8"/>'
            + _strokes("M-4 9.5 Q1 12 5 8.5", 2)
        ),
        DISAPPOINTED: (
            _eyes(4.2, 1.8, 0, 1.8) + _lids(tint)
            + _strokes("M-11 -4 L-4 -6.5 M11 -4 L4 -6.5", 1.6) + _strokes("M-4 11 Q0 8 4 11", 2)
        ),
        ANNOYED: (
            _eyes(4.2, 1.8, 1.6, 1.8) + _lids(tint)
            + _strokes("M-11.5 -5 L-2.5 -3 M11.5 -5 L2.5 -3", 2.4)
            + _strokes("M-6 10 L-3 8.5 L0 10.5 L3 8.5 L6 10", 1.8)
        ),
    }[feeling]


def code(strategy: str) -> str:
    """Short label from the capitals: TitForTat -> TFT."""
    return "".join(ch for ch in strategy if ch.isupper()) or strategy[:3]


def character(archetype: str, strategy: str | None = None, feeling: str = NEUTRAL) -> str:
    """One agent centred on (0, 0), about 36 wide. Round: Collaborator. Square: Lone Wolf."""
    fill, tint = ARCHETYPE_COLORS[archetype], FACE_TINTS[archetype]
    body = (
        f'<circle r="18" fill="{fill}"/><ellipse cy="3" rx="15" ry="12.5" fill="{tint}"/>'
        if archetype == C_TYPE
        else f'<rect x="-17.5" y="-17.5" width="35" height="35" rx="6" fill="{fill}"/>'
        f'<rect x="-14.5" y="-9" width="29" height="24" rx="5" fill="{tint}"/>'
    )
    return body + face(feeling, tint) + HATS.get(strategy, "")


def _svg(view_box: str, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view_box}" '
        f'font-family="sans-serif">{SVG_STYLE}{body}</svg>'
    )


def as_img(svg: str, alt: str, style: str = "display:block;margin:auto;width:100%") -> str:
    data = base64.b64encode(svg.encode()).decode()
    return f'<img src="data:image/svg+xml;base64,{data}" alt="{escape(alt)}" style="{style}"/>'


def _text(x: float, y: float, text: str, size: int = 14, color: str = INK, weight: int = 400) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="middle" font-size="{size}" '
        f'font-weight="{weight}" fill="{color}">{escape(text)}</text>'
    )


def duel(my_archetype: str, archetype: str, strategy: str, last: Round | None) -> str:
    """You on the left, the strategy on the right, and the latest moves between them."""
    left, right, mid = 130, 510, 320
    parts = []
    if last:
        if U in (last.my_move, last.their_move):
            stroke, _, dash, _ = MOOD_STYLES[APART]
            parts.append(f'<line x1="{mid}" y1="35" x2="{mid}" y2="165" stroke="{stroke}" stroke-width="3"/>')
        else:
            pair = TOGETHER if last.my_move == last.their_move == C else CONFLICT
            stroke, _, dash, _ = MOOD_STYLES[pair]
            parts.append(
                f'<line x1="{left + 60}" y1="100" x2="{right - 60}" y2="100" stroke="{stroke}" '
                f'stroke-width="4" stroke-dasharray="{dash}"/>'
            )
    mine, theirs = NEUTRAL, NEUTRAL
    if last:
        mine = feeling(last.my_move, last.their_move)
        theirs = feeling(last.their_move, last.my_move)
    for x, arch, strat, name, mood in (
        (left, my_archetype, None, "You", mine), (right, archetype, strategy, strategy, theirs),
    ):
        drawing = character(arch, strat, mood)
        parts.append(f'<g transform="translate({x} 105) scale(2.5)">{drawing}</g>')
        parts.append(_text(x, 176, name, 16, weight=700))
        parts.append(_text(x, 195, ARCHETYPE_NAMES[arch], 13, MUTED))
    label = f"You face {strategy}"
    if last:
        for x, move, score in (
            (left + 108, last.my_move, last.my_score), (right - 108, last.their_move, last.their_score),
        ):
            parts.append(
                f'<g class="new"><rect x="{x - 42}" y="58" width="84" height="26" rx="13" '
                f'fill="{ACTION_COLORS[move]}"/>{_text(x, 76, ACTION_NAMES[move], 13, "#fff", 700)}'
                f'{_text(x, 134, f"+{score:g}", 24, weight=700)}</g>'
            )
        label = (
            f"You played {ACTION_NAMES[last.my_move]} for {last.my_score:g}; {strategy} played "
            f"{ACTION_NAMES[last.their_move]} for {last.their_score:g}. "
            f"You look {mine}; {strategy} looks {theirs}"
        )
    else:
        parts.append(_text(mid, 105, "Make your first move", 15, MUTED))
    return as_img(
        _svg("0 0 640 205", "".join(parts)), label,
        "display:block;margin:auto;width:100%;max-width:640px",
    )


def moves_strip(rounds: Sequence[Round], limit: int = 30) -> str:
    """The latest moves as two rows of lettered tiles."""
    recent = rounds[-limit:]
    first = len(rounds) - len(recent) + 1

    def row(name: str, move: str, score: str) -> str:
        tiles = "".join(
            f'<b style="background:{ACTION_COLORS[getattr(r, move)]}" '
            f'title="Round {n}: {getattr(r, score):g}">{getattr(r, move)}</b>'
            for n, r in enumerate(recent, first)
        )
        return f"<div><span>{name}</span>{tiles}</div>"

    return (
        '<div class="ipd-strip" style="display:block">'
        + row("You", "my_move", "my_score") + row("Them", "their_move", "their_score") + "</div>"
    )


def agent_note(ring: Ring, seat: int) -> str:
    """Tooltip for one agent in the ring."""
    agent = ring.agents[seat]
    note = f"{agent.strategy}, {ARCHETYPE_NAMES[agent.archetype]}"
    if ring.last is None:
        return note
    if seat in ring.last.replaced:
        old = ring.last.replaced[seat][0]
        return f"{note}. New: replaced {old.strategy}, {ARCHETYPE_NAMES[old.archetype]}"
    return f"{note}. Averaged {ring.last.scores[seat]:.2f}"


def ring_picture(ring: Ring) -> str:
    """Everyone in a circle, joined by how each pair behaved in the last generation."""
    n, centre, radius = len(ring.agents), 320, 250
    seats = []
    for i in range(n):
        angle = 2 * math.pi * i / n - math.pi / 2
        seats.append((math.cos(angle), math.sin(angle)))
    parts = []
    # Before the first generation nobody has met, so the lines are neutral
    moods = ring.last.moods if ring.last else {
        (i, j): APART for i in range(n) for j in range(i + 1, n)
    }
    for (i, j), mood in sorted(moods.items(), key=lambda item: item[1] != APART):
        stroke, opacity, dash, _ = MOOD_STYLES[mood]
        (x1, y1), (x2, y2) = seats[i], seats[j]
        parts.append(
            f'<line x1="{centre + radius * x1:.1f}" y1="{centre + radius * y1:.1f}" '
            f'x2="{centre + radius * x2:.1f}" y2="{centre + radius * y2:.1f}" stroke="{stroke}" '
            f'stroke-opacity="{opacity}" stroke-dasharray="{dash}"/>'
        )
    replaced = ring.last.replaced if ring.last else {}
    hotspots = []
    for i, agent in enumerate(ring.agents):
        x, y = centre + radius * seats[i][0], centre + radius * seats[i][1]
        halo = f'<circle r="25" fill="{PAGE}" stroke="{RULE}"/>'
        if i in replaced:
            halo = f'<circle r="25" fill="#fff" stroke="{INK}" stroke-width="2.5"/>'
        parts.append(
            f'<g transform="translate({x:.1f} {y:.1f})"><g class="{"new" if i in replaced else ""}">'
            f"{halo}{character(agent.archetype, agent.strategy)}</g></g>"
        )
        hotspots.append(
            f'<span title="{escape(agent_note(ring, i))}" '
            f'style="left:{x / 6.4:.1f}%;top:{y / 6.4:.1f}%"></span>'
        )
        parts.append(_text(
            centre + (radius + 47) * seats[i][0], centre + (radius + 47) * seats[i][1] + 4,
            code(agent.strategy), 12, INK, 700,
        ))
    parts.append(
        f'<rect x="{centre - 72}" y="{centre - 27}" width="144" height="48" rx="8" fill="#fff" '
        f'fill-opacity=".9"/>' + _text(centre, centre + 5, f"Generation {ring.generation}", 20, INK, 700)
    )
    alive = ", ".join(
        f"{sum(by.values())} {s}" for s, by in ring.counts().items() if sum(by.values())
    )
    picture = as_img(_svg("0 0 640 640", "".join(parts)), f"Generation {ring.generation}: {alive}")
    return f'<div class="ipd-ring">{picture}{"".join(hotspots)}</div>'


def census(ring: Ring) -> str:
    """Legend and head count in one: each strategy's hat, code, name and numbers."""
    rows = []
    for strategy, by_archetype in ring.counts().items():
        total = sum(by_archetype.values())
        # Draw the hat on whichever archetype currently wears it most
        archetype = max(by_archetype, key=by_archetype.get)
        bars = "".join(
            f'<i title="{ARCHETYPE_NAMES[a]}: {count}" '
            f'style="background:{ARCHETYPE_COLORS[a]};width:{5 * count}px"></i>'
            for a, count in by_archetype.items() if count
        )
        portrait = as_img(_svg("-30 -42 60 64", character(archetype, strategy)), "", "")
        rows.append(
            f'<tr class="{"" if total else "gone"}"><td>{portrait}</td><td><b>{code(strategy)}</b></td>'
            f"<td>{escape(strategy)}</td><td>{total}</td><td>{bars}</td></tr>"
        )
    return f'<table class="ipd-census">{"".join(rows)}</table>'


def ring_key() -> str:
    """Legend for bodies and lines."""
    bodies = "".join(
        as_img(_svg("-20 -20 40 40", character(a)), "", "width:18px")
        + f"<span>{ARCHETYPE_NAMES[a]}</span>"
        for a in ARCHETYPE_COLORS
    )
    lines = "".join(
        as_img(
            _svg("0 0 28 10", f'<line x1="0" y1="5" x2="28" y2="5" stroke="{stroke}" '
                 f'stroke-width="2.5" stroke-dasharray="{dash}"/>'),
            "", "width:28px",
        )
        + f"<span>{text}</span>"
        for stroke, _, dash, text in MOOD_STYLES.values()
    )
    return (
        f'<div style="display:flex;flex-wrap:wrap;gap:4px 8px;align-items:center;'
        f'justify-content:center;font-size:.8rem;color:{MUTED}">{bodies}{lines}</div>'
    )
