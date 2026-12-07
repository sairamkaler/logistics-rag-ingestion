"""Generate 30 synthetic logistics PDFs that match the Postgres logistics database.

The PDFs hold what the database does not: contract terms, policies, hub facts,
incident narratives. Every number they print (charts, tables, commentary) is
computed from the database at generation time, so a RAG answer never
contradicts a SQL answer. Re-run after the data changes.

Metric definitions match MCP_Server/sql_server/semantic/logistics/*.sql:
  * months and days are IST calendar days on booked_at
  * on-time rate = delivered shipments delivered on/before promised_date (IST day)
  * freight revenue excludes cancelled shipments
  * the 'delayed' status is a manual flag, not the same as late

Usage (needs: pip install reportlab matplotlib asyncpg):
    LOGISTICS_DB_URL=postgresql://mcp_agent_ro:...@localhost:5434/logistics_db \
    python scripts/generate_logistics_pdfs.py [--out data/documents] [--only SLA-GATI,...]

All content is synthetic. The carrier names are real companies, but every
contract term, rate, incident and hub fact here is invented for testing.
"""

import argparse
import asyncio
import os
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import asyncpg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image, KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

ORG = "Acme Freight Operations"
DISCLAIMER = ("Synthetic test document: fictional terms and events, not issued by or affiliated "
              "with any carrier named in it.")

# ---------------------------------------------------------------- palette (dataviz reference, light mode)
TEXT, TEXT2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
CARRIERS = ["BlueDart Express", "Delhivery", "Gati", "Container Corp", "Maersk Line"]
CARRIER_COLOR = dict(zip(CARRIERS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
SERIES1 = "#2a78d6"
ORIGINS = ["Bengaluru", "Chennai", "Delhi", "Hyderabad", "Mumbai"]
DESTS = ["Ahmedabad", "Jaipur", "Kochi", "Kolkata", "Pune"]
MONTH_NAME = {"2026-04": "April 2026", "2026-05": "May 2026", "2026-06": "June 2026", "2026-07": "July 2026",
              "2026-08": "August 2026", "2026-09": "September 2026", "2026-10": "October 2026"}
MONTH_SHORT = {k: v[:3] for k, v in MONTH_NAME.items()}

# ---------------------------------------------------------------- contract terms (single source of truth)
WEIGHT_BANDS = [(0, 250), (250, 500), (500, 750), (750, 1000)]
CARRIER_TERMS = {
    "BlueDart Express": dict(id="SLA-BLUEDART", mode="air", target=0.88, credit_per_pt=0.015, cap=0.10,
                             rates=[62, 56, 51, 47], min_charge=900, fuel=0.14, liability_per_kg=450,
                             claim_days=7, ref="ACME/CA/2026/011"),
    "Delhivery": dict(id="SLA-DELHIVERY", mode="road", target=0.80, credit_per_pt=0.010, cap=0.08,
                      rates=[54, 49, 45, 42], min_charge=650, fuel=0.11, liability_per_kg=250,
                      claim_days=10, ref="ACME/CA/2026/012"),
    "Gati": dict(id="SLA-GATI", mode="road", target=0.82, credit_per_pt=0.010, cap=0.08,
                 rates=[57, 52, 48, 44], min_charge=700, fuel=0.11, liability_per_kg=250,
                 claim_days=10, ref="ACME/CA/2026/013"),
    "Container Corp": dict(id="SLA-CONCOR", mode="rail", target=0.78, credit_per_pt=0.008, cap=0.06,
                           rates=[58, 53, 49, 45], min_charge=1200, fuel=0.07, liability_per_kg=180,
                           claim_days=14, ref="ACME/CA/2026/014"),
    "Maersk Line": dict(id="SLA-MAERSK", mode="sea", target=0.80, credit_per_pt=0.008, cap=0.06,
                        rates=[55, 50, 46, 43], min_charge=1500, fuel=0.09, liability_per_kg=150,
                        claim_days=21, ref="ACME/CA/2026/015"),
}
SEGMENT_TERMS = {
    "enterprise": dict(id="SEG-ENTERPRISE", label="Enterprise", target=0.85, cancel_limit=0.12,
                       first_response="2 business hours", owner="Key Account Manager",
                       review="monthly service review", credit="5% of the affected shipment's freight"),
    "sme": dict(id="SEG-SME", label="SME", target=0.80, cancel_limit=0.13, first_response="4 business hours",
                owner="SME Desk Lead", review="quarterly service review", credit="INR 500 voucher per late shipment"),
    "retail": dict(id="SEG-RETAIL", label="Retail", target=0.78, cancel_limit=0.15,
                   first_response="1 business day", owner="Retail Support Team", review="no scheduled review",
                   credit="none (refund of express upgrade only)"),
}
CANCEL_FEES = [("More than 48 hours before pickup", "0%"), ("24 to 48 hours before pickup", "10% of quoted freight"),
               ("Less than 24 hours before pickup", "25% of quoted freight"),
               ("After pickup (return to origin)", "100% of quoted freight + return leg")]

CITY_XY = {  # approximate longitude, latitude: schematic only
    "Delhi": (77.1, 28.6), "Jaipur": (75.8, 26.9), "Ahmedabad": (72.6, 23.0), "Kolkata": (88.4, 22.6),
    "Mumbai": (72.9, 19.1), "Pune": (73.9, 18.5), "Hyderabad": (78.5, 17.4), "Bengaluru": (77.6, 12.97),
    "Chennai": (80.3, 13.1), "Kochi": (76.3, 9.9)}
LABEL_OFFSET = {"Mumbai": (-0.5, 0.2, "right"), "Pune": (0.5, -0.9, "left"), "Bengaluru": (-0.5, -0.9, "right"),
                "Chennai": (0.5, 0.0, "left"), "Kochi": (0.5, -0.6, "left"), "Ahmedabad": (-0.5, 0.2, "right"),
                "Hyderabad": (0.5, 0.25, "left")}


# ================================================================ data
@dataclass
class Stats:
    n: int = 0
    delivered: int = 0
    ontime: int = 0
    transit_sum: float = 0.0
    revenue: float = 0.0
    cancelled: int = 0
    delayed: int = 0
    open_n: int = 0
    weight: float = 0.0

    @property
    def ot(self):
        return self.ontime / self.delivered if self.delivered else None

    @property
    def transit(self):
        return self.transit_sum / self.delivered if self.delivered else None

    @property
    def cancel_rate(self):
        return self.cancelled / self.n if self.n else None


class Cube:
    """Shipments aggregated by carrier, segment, origin, dest, month; filter and re-sum in Python."""

    DIMS = ("carrier", "segment", "origin", "dest", "month")

    def __init__(self, rows):
        self.rows = rows

    def s(self, **f) -> Stats:
        out = Stats()
        for r in self.rows:
            if all((r[k] in v) if isinstance(v, (set, list, tuple)) else r[k] == v for k, v in f.items()):
                for fld in Stats.__dataclass_fields__:
                    setattr(out, fld, getattr(out, fld) + float(r[fld]) if fld in ("transit_sum", "revenue", "weight")
                            else getattr(out, fld) + int(r[fld]))
        return out

    def by(self, dim, **f):
        keys = sorted({r[dim] for r in self.rows})
        return {k: self.s(**{dim: k}, **f) for k in keys}


CUBE_SQL = """
select c.carrier_name carrier, cu.segment, s.origin_city origin, s.dest_city dest,
       to_char(s.booked_at at time zone 'Asia/Kolkata', 'YYYY-MM') as month,
       count(*) n,
       count(*) filter (where s.status = 'delivered') delivered,
       count(*) filter (where s.status = 'delivered'
                        and (s.delivered_at at time zone 'Asia/Kolkata')::date <= s.promised_date) ontime,
       coalesce(sum(extract(epoch from s.delivered_at - s.booked_at) / 86400)
                filter (where s.status = 'delivered'), 0) transit_sum,
       coalesce(sum(s.freight_cost) filter (where s.status <> 'cancelled'), 0) revenue,
       count(*) filter (where s.status = 'cancelled') cancelled,
       count(*) filter (where s.status = 'delayed') delayed,
       count(*) filter (where s.status in ('booked', 'in_transit')) open_n,
       coalesce(sum(s.weight_kg) filter (where s.status <> 'cancelled'), 0) weight
from logistics.shipments s
join logistics.carriers c on c.carrier_id = s.carrier_id
join logistics.customers cu on cu.customer_id = s.customer_id
group by 1, 2, 3, 4, 5
"""


async def load_data(url):
    con = await asyncpg.connect(url)
    try:
        d = {"cube": Cube([dict(r) for r in await con.fetch(CUBE_SQL)])}
        d["weights"] = [float(r[0]) for r in await con.fetch("select weight_kg from logistics.shipments")]
        d["band_rows"] = [dict(r) for r in await con.fetch("""
            select width_bucket(weight_kg, array[250, 500, 750]) band, count(*) n,
                   round(avg(freight_cost)) avg_cost, round(sum(freight_cost) / sum(weight_kg), 2) per_kg
            from logistics.shipments group by 1 order by 1""")]
        d["customers"] = [dict(r) for r in await con.fetch("""
            select cu.customer_id, cu.customer_name, cu.segment, cu.city, cu.signup_date,
                   count(s.shipment_id) n,
                   coalesce(sum(s.freight_cost) filter (where s.status <> 'cancelled'), 0) revenue
            from logistics.customers cu left join logistics.shipments s on s.customer_id = cu.customer_id
            group by 1, 2, 3, 4, 5""")]
        d["examples"] = [dict(r) for r in await con.fetch("""
            (select shipment_id, status, (booked_at at time zone 'Asia/Kolkata')::date booked, promised_date,
                    (delivered_at at time zone 'Asia/Kolkata')::date delivered, 'on time' verdict
             from logistics.shipments where status = 'delivered'
               and (delivered_at at time zone 'Asia/Kolkata')::date = promised_date order by shipment_id limit 1)
            union all
            (select shipment_id, status, (booked_at at time zone 'Asia/Kolkata')::date, promised_date,
                    (delivered_at at time zone 'Asia/Kolkata')::date, 'late'
             from logistics.shipments where status = 'delivered'
               and (delivered_at at time zone 'Asia/Kolkata')::date > promised_date order by shipment_id limit 1)
            union all
            (select shipment_id, status, (booked_at at time zone 'Asia/Kolkata')::date, promised_date, null, 'late'
             from logistics.shipments where status = 'delayed' order by shipment_id limit 1)
            union all
            (select shipment_id, status, (booked_at at time zone 'Asia/Kolkata')::date, promised_date, null,
                    'excluded'
             from logistics.shipments where status = 'cancelled' order by shipment_id limit 1)""")]
        d["range"] = dict(await con.fetchrow("""
            select min((booked_at at time zone 'Asia/Kolkata')::date) lo,
                   max((booked_at at time zone 'Asia/Kolkata')::date) hi from logistics.shipments"""))
    finally:
        await con.close()
    return d


# ================================================================ formatting helpers
def pct(x, d=1):
    return "n/a" if x is None else f"{x * 100:.{d}f}%"


def inr(x):
    """Indian digit grouping: 5,04,17,880."""
    s = f"{round(x):d}"
    if len(s) <= 3:
        return "INR " + s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return "INR " + ",".join(parts + [tail])


def lakh(x):
    return f"INR {x / 1e5:.2f} lakh"


def credit_for(actual, target, per_pt, cap):
    """Service credit share of monthly freight: per full point below target, capped."""
    if actual is None or actual >= target:
        return 0, 0.0
    pts = int((target - actual) * 100 + 1e-9)
    return pts, min(pts * per_pt, cap)


# ================================================================ charts
class Charts:
    def __init__(self, folder: Path):
        self.folder = folder
        self.i = 0
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                             "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
                             "axes.spines.top": False, "axes.spines.right": False})

    def _save(self, fig):
        self.i += 1
        p = self.folder / f"fig_{self.i:03d}.png"
        fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return p

    def hbar(self, labels, values, colors_, fmt=pct, targets=None, xlabel="", xmax=None, size=(6.4, 2.6)):
        fig, ax = plt.subplots(figsize=size)
        y = range(len(labels))[::-1]
        ax.barh(list(y), values, color=colors_, height=0.62, edgecolor="white", linewidth=2)
        top = xmax or max(values) * 1.18
        for i, (yi, v) in enumerate(zip(y, values)):
            x = max(v, targets[i]) if targets else v
            ax.text(x + top * 0.012, yi, fmt(v), va="center", fontsize=8.5, color=TEXT)
        if targets:
            for yi, t in zip(y, targets):
                ax.plot([t, t], [yi - 0.42, yi + 0.42], color=TEXT, linewidth=2)
            ax.plot([], [], color=TEXT, linewidth=2, label="Contract target")
            ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=8)
        ax.set_yticks(list(y), labels)
        ax.set_xlim(0, top)
        ax.set_xlabel(xlabel)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        if fmt is pct:
            ax.xaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
        return self._save(fig)

    def vbar(self, labels, values, color=SERIES1, fmt=lambda v: f"{v:,.0f}", ylabel="", size=(6.4, 2.6),
             highlight=None):
        fig, ax = plt.subplots(figsize=size)
        cols = [color] * len(values)
        bars = ax.bar(labels, values, color=cols, width=0.6, edgecolor="white", linewidth=2)
        if highlight is not None:
            bars[highlight].set_hatch("///")
            bars[highlight].set_edgecolor(TEXT)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt(v), ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_ylabel(ylabel)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(0, max(values) * 1.18)
        return self._save(fig)

    def lines(self, x, series: dict, colors_: dict, ref=None, ref_label="Target", ylabel="On-time rate",
              size=(6.4, 2.9), is_pct=True, shade=None):
        fig, ax = plt.subplots(figsize=size)
        if shade is not None:
            ax.axvspan(shade - 0.4, shade + 0.4, color="#f0efec", zorder=0)
        for name, ys in series.items():
            xs = [i for i, v in enumerate(ys) if v is not None]
            ax.plot(xs, [ys[i] for i in xs], color=colors_[name], linewidth=2, marker="o", markersize=4,
                    label=name, markeredgecolor="white", markeredgewidth=1)
        if ref is not None:
            ax.axhline(ref, color=TEXT2, linewidth=1.2, linestyle=(0, (4, 3)))
            ax.text(-0.3, ref, f"{ref_label} ", va="bottom", ha="left", fontsize=8, color=TEXT2)
        ax.set_xticks(range(len(x)), x)
        ax.set_ylabel(ylabel)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        if is_pct:
            ax.yaxis.set_major_locator(MultipleLocator(0.05))
            ax.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
        if len(series) > 1:
            ax.legend(frameon=False, fontsize=8, ncol=min(5, len(series)), loc="upper center",
                      bbox_to_anchor=(0.5, -0.14))
        return self._save(fig)

    def hist(self, values, edges, size=(6.4, 2.6)):
        fig, ax = plt.subplots(figsize=size)
        ax.hist(values, bins=[e for e in range(0, 1001, 50)], color=SERIES1, edgecolor="white", linewidth=2)
        for e in edges:
            ax.axvline(e, color=TEXT2, linewidth=1.2, linestyle=(0, (4, 3)))
        for i, (lo, hi) in enumerate(WEIGHT_BANDS):
            ax.text((lo + hi) / 2, ax.get_ylim()[1] * 0.97, f"Band {chr(65 + i)}", ha="center", va="top",
                    fontsize=8, color=TEXT2)
        ax.set_xlabel("Shipment weight (kg)")
        ax.set_ylabel("Shipments")
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        return self._save(fig)

    def credit_curve(self, terms, size=(6.4, 2.4)):
        fig, ax = plt.subplots(figsize=size)
        pts = list(range(0, 13))
        ys = [min(p * terms["credit_per_pt"], terms["cap"]) for p in pts]
        ax.step(pts, ys, where="post", color=SERIES1, linewidth=2)
        ax.set_xlabel("Full percentage points below the on-time target in a month")
        ax.set_ylabel("Credit (share of monthly freight)")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.text(12, terms["cap"], f"cap {terms['cap'] * 100:.0f}%", ha="right", va="bottom", fontsize=8,
                color=TEXT2)
        return self._save(fig)

    def network(self, highlight_origin=None, lanes=None, lane_labels=None, size=(5.6, 5.0)):
        """Schematic lane map: 5 origin hubs to 5 destination cities. Positions are approximate."""
        fig, ax = plt.subplots(figsize=size)
        lanes = lanes or [(o, d) for o in ORIGINS for d in DESTS]
        for o in ORIGINS:
            for d in DESTS:
                if (o, d) in lanes:
                    continue
                (x1, y1), (x2, y2) = CITY_XY[o], CITY_XY[d]
                ax.plot([x1, x2], [y1, y2], color=GRID, linewidth=0.8, zorder=1)
        for i, (o, d) in enumerate(lanes):
            (x1, y1), (x2, y2) = CITY_XY[o], CITY_XY[d]
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=2,
                        arrowprops=dict(arrowstyle="-|>", color=SERIES1, lw=1.6 if lane_labels else 1.0,
                                        shrinkA=6, shrinkB=6, alpha=0.9))
            if lane_labels:
                f = (0.4, 0.5, 0.4, 0.7, 0.75)[i % 5]  # stagger so labels on converging lanes do not collide
                ax.text(x1 + f * (x2 - x1), y1 + f * (y2 - y1), lane_labels[i], fontsize=7.5, color=TEXT,
                        ha="center", va="center", zorder=4,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GRID, lw=0.6))
        for c, (x, y) in CITY_XY.items():
            is_o = c in ORIGINS
            ax.scatter([x], [y], s=120 if c == highlight_origin else 60, zorder=3,
                       color=TEXT if is_o else "white", edgecolor=TEXT, linewidth=1.4,
                       marker="s" if is_o else "o")
            dx, dy, ha = LABEL_OFFSET.get(c, (0.45, 0.35, "left"))
            ax.text(x + dx, y + dy, c, fontsize=8.5, color=TEXT, ha=ha,
                    fontweight="bold" if c == highlight_origin else "normal", zorder=4)
        ax.scatter([], [], marker="s", color=TEXT, label="Origin hub")
        ax.scatter([], [], marker="o", color="white", edgecolor=TEXT, label="Destination city")
        ax.legend(frameon=False, loc="lower right", fontsize=8)
        ax.set_xlim(68.5, 91)
        ax.set_ylim(8.5, 30)
        ax.set_aspect("equal")
        ax.axis("off")
        return self._save(fig)

    def flow(self, steps, size=(6.4, None), decision_notes=None):
        """Vertical process flow: list of step labels; decision_notes maps index -> side note."""
        h = size[1] or 0.85 * len(steps) + 0.3
        fig, ax = plt.subplots(figsize=(size[0], h))
        n = len(steps)
        for i, label in enumerate(steps):
            y = n - 1 - i
            box = FancyBboxPatch((0.18, y - 0.3), 0.64, 0.6, boxstyle="round,pad=0.02,rounding_size=0.08",
                                 fc="#eef4fc" if i else SERIES1, ec=SERIES1, lw=1.2)
            ax.add_patch(box)
            ax.text(0.5, y, label, ha="center", va="center", fontsize=8.5, wrap=True,
                    color="white" if i == 0 else TEXT)
            if i < n - 1:
                ax.annotate("", xy=(0.5, y - 0.68), xytext=(0.5, y - 0.32),
                            arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1.2))
            if decision_notes and i in decision_notes:
                ax.text(0.84, y, decision_notes[i], ha="left", va="center", fontsize=7.5, color=TEXT2)
        ax.set_xlim(0, 1.25)
        ax.set_ylim(-0.6, n - 0.4)
        ax.axis("off")
        return self._save(fig)

    def decision_tree(self):
        """How a shipment is classified for the on-time metric."""
        fig, ax = plt.subplots(figsize=(6.6, 3.6))

        def box(x, y, t, fc="#eef4fc", w=0.26, h=0.14, tc=TEXT):
            ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.03",
                                        fc=fc, ec=SERIES1, lw=1.1))
            ax.text(x, y, t, ha="center", va="center", fontsize=7.8, color=tc)

        def arrow(a, b, label=""):
            ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1.1))
            if label:
                ax.text((a[0] + b[0]) / 2 + 0.01, (a[1] + b[1]) / 2, label, fontsize=7.5, color=TEXT2)

        box(0.5, 0.9, "Shipment booked\n(IST booking day sets the month)", fc=SERIES1, w=0.36, tc="white")
        box(0.5, 0.64, "Status = cancelled?")
        box(0.15, 0.38, "Excluded from\non-time and late")
        box(0.62, 0.38, "Delivered?")
        box(0.38, 0.1, "Delivered IST date\n<= promised_date?", w=0.28)
        box(0.86, 0.1, "Promised date passed?\n-> LATE (counts in\nlate shipments only)", w=0.27, h=0.18)
        arrow((0.5, 0.83), (0.5, 0.71))
        arrow((0.4, 0.6), (0.2, 0.45), "yes")
        arrow((0.55, 0.57), (0.6, 0.45), "no")
        arrow((0.56, 0.31), (0.42, 0.17), "yes")
        arrow((0.68, 0.31), (0.82, 0.19), "no")
        ax.text(0.38, -0.02, "yes -> ON TIME   |   no -> LATE", ha="center", fontsize=7.8, color=TEXT)
        ax.set_xlim(0, 1.03)
        ax.set_ylim(-0.08, 1)
        ax.axis("off")
        return self._save(fig)

    def timeline(self, events, size=(6.6, 2.2)):
        fig, ax = plt.subplots(figsize=size)
        n = len(events)
        ax.plot([0, n - 1], [0, 0], color=MUTED, linewidth=1.5, zorder=1)
        for i, (when, what) in enumerate(events):
            ax.scatter([i], [0], s=50, color=SERIES1, zorder=2, edgecolor="white", linewidth=1.5)
            up = i % 2 == 0
            ax.text(i, 0.25 if up else -0.25, f"{when}\n{what}", ha="center", va="bottom" if up else "top",
                    fontsize=7.3, color=TEXT, wrap=True)
        ax.set_xlim(-0.6, n - 0.4)
        ax.set_ylim(-1.2, 1.2)
        ax.axis("off")
        return self._save(fig)


# ================================================================ PDF builder
SS = getSampleStyleSheet()
ST = {
    "title": ParagraphStyle("t", parent=SS["Title"], fontName="Helvetica-Bold", fontSize=18, leading=22,
                            alignment=TA_LEFT, spaceAfter=4, textColor=colors.HexColor(TEXT)),
    "sub": ParagraphStyle("s", parent=SS["Normal"], fontSize=9.5, leading=13, textColor=colors.HexColor(TEXT2),
                          spaceAfter=8),
    "h2": ParagraphStyle("h2", parent=SS["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, leading=16,
                         spaceBefore=10, spaceAfter=4, textColor=colors.HexColor(TEXT)),
    "h3": ParagraphStyle("h3", parent=SS["Heading3"], fontName="Helvetica-Bold", fontSize=10.5, leading=14,
                         spaceBefore=6, spaceAfter=2, textColor=colors.HexColor(TEXT)),
    "p": ParagraphStyle("p", parent=SS["Normal"], fontSize=9.8, leading=14, spaceAfter=6,
                        textColor=colors.HexColor(TEXT)),
    "cap": ParagraphStyle("c", parent=SS["Normal"], fontSize=8.8, leading=12, spaceBefore=2, spaceAfter=10,
                          textColor=colors.HexColor(TEXT2)),
    "cell": ParagraphStyle("cell", parent=SS["Normal"], fontSize=8.5, leading=11),
    "cellb": ParagraphStyle("cellb", parent=SS["Normal"], fontName="Helvetica-Bold", fontSize=8.5, leading=11),
    "cells": ParagraphStyle("cells", parent=SS["Normal"], fontSize=7.8, leading=10),
    "cellbs": ParagraphStyle("cellbs", parent=SS["Normal"], fontName="Helvetica-Bold", fontSize=7.8, leading=10),
}


class Doc:
    def __init__(self, doc_id, title, kind, meta):
        self.doc_id, self.title, self.kind = doc_id, title, kind
        self.story = [Paragraph(escape(title), ST["title"]),
                      Paragraph(escape(f"{ORG}  |  Document ID: {doc_id}  |  {kind}"), ST["sub"])]
        self.n_fig = self.n_tab = 0
        self.kv([(k, v) for k, v in meta.items()])

    def h(self, text):
        self.story.append(Paragraph(escape(text), ST["h2"]))

    def h3(self, text):
        self.story.append(Paragraph(escape(text), ST["h3"]))

    def p(self, text):
        self.story.append(Paragraph(escape(text), ST["p"]))

    def bullets(self, items):
        self.story.append(ListFlowable(
            [ListItem(Paragraph(escape(t), ST["p"]), leftIndent=12) for t in items],
            bulletType="bullet", start="-", leftIndent=12, bulletFontSize=9))

    def kv(self, pairs):
        rows = [[Paragraph(escape(k), ST["cellb"]), Paragraph(escape(str(v)), ST["cell"])] for k, v in pairs]
        t = Table(rows, colWidths=[42 * mm, 128 * mm])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)),
                               ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
        self.story += [t, Spacer(1, 8)]

    def table(self, header, rows, caption, widths=None, small=False):
        self.n_tab += 1
        hs, cs = (ST["cellbs"], ST["cells"]) if small else (ST["cellb"], ST["cell"])
        data = [[Paragraph(escape(str(c)), hs) for c in header]]
        data += [[Paragraph(escape(str(c)), cs) for c in r] for r in rows]
        t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f0efec")),
                               ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c3c2b7")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                               ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
        cap = Paragraph(escape(f"Table {self.n_tab}: {caption}"), ST["cap"])
        self.story.append(KeepTogether([cap, t, Spacer(1, 10)]))

    def figure(self, png, caption, width_mm=160):
        self.n_fig += 1
        from PIL import Image as PILImage
        with PILImage.open(png) as im:
            w, h = im.size
        width = width_mm * mm
        img = Image(str(png), width=width, height=width * h / w)
        img.hAlign = "LEFT"
        self.story.append(KeepTogether([img, Paragraph(escape(f"Figure {self.n_fig}: {caption}"), ST["cap"])]))

    def build(self, path: Path):
        def footer(canvas, doc):
            canvas.saveState()
            canvas.setFont("Helvetica", 7)
            canvas.setFillColor(colors.HexColor(MUTED))
            canvas.drawString(18 * mm, 11.5 * mm, f"{ORG} | {self.doc_id}")
            canvas.drawRightString(192 * mm, 11.5 * mm, f"Page {doc.page}")
            canvas.drawString(18 * mm, 8 * mm, DISCLAIMER)
            canvas.restoreState()

        SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                          bottomMargin=18 * mm, title=self.title, author=ORG, subject=self.kind,
                          keywords=f"{self.doc_id}, synthetic").build(self.story, onFirstPage=footer,
                                                                      onLaterPages=footer)


# ================================================================ document content
class Builder:
    def __init__(self, data, charts: Charts):
        self.d, self.c, self.cube = data, charts, data["cube"]
        self.months = sorted({r["month"] for r in self.cube.rows})
        self.lo, self.hi = data["range"]["lo"], data["range"]["hi"]
        self.period = f"{self.lo:%d %b %Y} to {self.hi:%d %b %Y}"
        self.net = self.cube.s()

    # ---------- shared pieces
    def month_series(self, **f):
        return [self.cube.s(month=m, **f).ot for m in self.months]

    def lane_stats(self, min_delivered=1, **f):
        out = {}
        for o in ORIGINS:
            for d in DESTS:
                s = self.cube.s(origin=o, dest=d, **f)
                if s.delivered >= min_delivered:
                    out[(o, d)] = s
        return out

    def carrier_table(self, doc, caption, **f):
        rows = []
        for c in CARRIERS:
            s = self.cube.s(carrier=c, **f)
            rows.append([c, CARRIER_TERMS[c]["mode"], s.n, s.delivered, pct(s.ot), pct(CARRIER_TERMS[c]["target"], 0),
                         f"{s.transit:.2f}" if s.transit else "n/a", s.cancelled, s.delayed, inr(s.revenue)])
        doc.table(["Carrier", "Mode", "Booked", "Delivered", "On-time", "Target", "Avg transit days", "Cancelled",
                   "Flagged delayed", "Freight revenue"], rows, caption,
                  widths=[26 * mm, 11 * mm, 15 * mm, 17 * mm, 15 * mm, 14 * mm, 16 * mm, 18 * mm, 15 * mm, 27 * mm],
                  small=True)

    def carrier_ot_chart(self, caption_suffix, doc, **f):
        vals = [self.cube.s(carrier=c, **f).ot or 0 for c in CARRIERS]
        png = self.c.hbar(CARRIERS, vals, [CARRIER_COLOR[c] for c in CARRIERS],
                          targets=[CARRIER_TERMS[c]["target"] for c in CARRIERS], xmax=1.0,
                          xlabel="Share of delivered shipments delivered on or before the promised date")
        doc.figure(png, f"On-time rate by carrier {caption_suffix}, with each carrier's contract target "
                        f"shown as a black tick.")

    def definitions_note(self, doc):
        doc.p("Definitions used in this document: on-time rate is the share of delivered shipments whose IST "
              "delivery date is on or before the promised date; cancelled and undelivered shipments are not in "
              "the on-time rate. Freight revenue excludes cancelled shipments. 'Flagged delayed' counts the manual "
              "delayed status set by the control tower, which is not the same as late (see POL-ONTIME-DEFINITION).")

    # ---------- 1-5 carrier contracts
    def sla(self, carrier):
        t = CARRIER_TERMS[carrier]
        doc = Doc(t["id"], f"Carrier Service Agreement: {carrier}", "Carrier contract (SLA)", {
            "Agreement reference": t["ref"], "Carrier": f"{carrier} ({t['mode']} freight)",
            "Shipper": ORG, "Term": "1 April 2026 to 31 March 2027, renewable for 12 months",
            "Contract owner": "Head of Carrier Management, Acme Freight Operations",
            "Status": "Active", "Note": DISCLAIMER})
        doc.h("1. Scope of services")
        doc.p(f"{carrier} carries {t['mode']} freight for {ORG} from the five Acme origin hubs (Bengaluru, Chennai, "
              f"Delhi, Hyderabad and Mumbai) to the five destination cities (Ahmedabad, Jaipur, Kochi, Kolkata and "
              f"Pune), 25 lanes in total. Every shipment is booked through the Acme transport management system, "
              f"which records the booking time, the promised delivery date and the proof-of-delivery time.")
        doc.figure(self.c.network(), f"Lanes covered by agreement {t['ref']}: every origin hub to every "
                                     f"destination city (schematic, positions approximate).", width_mm=120)
        doc.h("2. Service promise and on-time target")
        doc.p(f"The promised delivery date for every shipment is five calendar days after the IST booking date. "
              f"{carrier} commits to an on-time rate of at least {pct(t['target'], 0)} in every calendar month. "
              f"The on-time rate is measured by Acme as the share of delivered shipments whose proof-of-delivery "
              f"date (IST) is on or before the promised date. Shipments booked in a month belong to that month. "
              f"Cancelled shipments, and shipments not yet delivered at month end, are excluded from the on-time "
              f"rate, as defined in POL-ONTIME-DEFINITION.")
        doc.h("3. Service credits")
        doc.p(f"If the monthly on-time rate is below {pct(t['target'], 0)}, {carrier} grants a service credit of "
              f"{t['credit_per_pt'] * 100:.1f}% of that month's freight invoice for each full percentage point "
              f"below the target, capped at {t['cap'] * 100:.0f}% of the monthly invoice. Example: an on-time rate "
              f"of {pct(t['target'] - 0.043)} is 4 full points below target and earns a credit of "
              f"{4 * t['credit_per_pt'] * 100:.1f}% of the monthly invoice. Credits are deducted from the invoice "
              f"of the following month. Three consecutive months below target trigger a formal performance review "
              f"and Acme may reallocate up to 30% of the carrier's volume (see POL-CARRIER-ALLOCATION).")
        doc.figure(self.c.credit_curve(t), f"{carrier} service credit by points below the "
                                           f"{pct(t['target'], 0)} on-time target, capped at {t['cap'] * 100:.0f}%.")
        doc.h("4. Rate card")
        doc.p("Base freight is charged per kilogram of actual weight, by weight band (see POL-WEIGHT-BANDS). The "
              "minimum charge applies when the band rate multiplied by weight is lower. A fuel surcharge is added "
              "to the base freight and reviewed quarterly against the diesel or bunker index.")
        rows = [[f"Band {chr(65 + i)}", f"{lo} to {hi} kg", f"INR {r} per kg"]
                for i, ((lo, hi), r) in enumerate(zip(WEIGHT_BANDS, t["rates"]))]
        rows += [["Minimum charge", "any weight", inr(t["min_charge"]) + " per shipment"],
                 ["Fuel surcharge", "all bands", f"{t['fuel'] * 100:.0f}% of base freight"]]
        doc.table(["Item", "Applies to", "Rate"], rows, f"{carrier} rate card, effective 1 April 2026.",
                  widths=[40 * mm, 45 * mm, 60 * mm])
        doc.h("5. Liability, claims and cancellations")
        doc.bullets([
            f"Liability for loss or damage is limited to INR {t['liability_per_kg']} per kg of the affected "
            f"shipment, unless the shipper declared a higher value and paid the insurance surcharge.",
            f"Claims must be notified within {t['claim_days']} calendar days of delivery (or of the promised date "
            f"for lost shipments), following POL-CLAIMS.",
            "Cancellation fees charged to Acme follow the schedule in POL-CANCELLATION; the carrier cannot charge "
            "a fee for shipments cancelled more than 48 hours before pickup.",
            "The carrier must set the control-tower status to 'delayed' within 6 hours of learning that a shipment "
            "will miss its promised date, and give a revised ETA."])
        doc.h("6. Governance")
        doc.p("Performance is reviewed monthly in the Acme operations report and quarterly in the business review "
              "(QBR). Disputes on measurements are raised within 15 days of the monthly report; Acme's transport "
              "management system is the system of record for booking, promised and delivery dates.")
        return doc

    # ---------- 6 on-time definition
    def pol_ontime(self):
        doc = Doc("POL-ONTIME-DEFINITION", "Policy: How On-Time, Late and Delayed Are Measured", "Policy", {
            "Version": "2.0", "Effective from": "1 April 2026", "Owner": "Performance Analytics",
            "Applies to": "All carriers, all customer segments, all reports", "Note": DISCLAIMER})
        doc.h("1. Purpose")
        doc.p("Carrier contracts, segment commitments and every operations report use the same definitions. This "
              "policy fixes them so that a number in a report can always be reproduced from the shipment records.")
        doc.h("2. Definitions")
        doc.table(["Term", "Definition"], [
            ["Booking month", "The IST calendar month of the booking timestamp. A shipment booked at 23:30 IST on "
                              "31 July belongs to July."],
            ["Promised date", "Booking date (IST) plus five calendar days, stored on the shipment."],
            ["On-time", "A delivered shipment whose delivery date (IST) is on or before the promised date."],
            ["On-time rate", "On-time shipments divided by delivered shipments. Cancelled shipments and shipments "
                             "not yet delivered are excluded from both numerator and denominator."],
            ["Late", "A non-cancelled shipment that was delivered after its promised date, or that is still not "
                     "delivered and whose promised date is before the reporting date."],
            ["Delayed (status)", "A manual flag set by the carrier or the control tower when a shipment is expected "
                                 "to miss its date. It is NOT the same as late: a delayed shipment can still arrive "
                                 "on time, and a late one may never have been flagged."],
            ["Transit time", "Days from booking timestamp to delivery timestamp, delivered shipments only."],
            ["Freight revenue", "Sum of freight charged on shipments that are not cancelled."],
        ], "Measurement definitions used in contracts and reports.", widths=[35 * mm, 135 * mm])
        doc.figure(self.c.decision_tree(), "Decision tree: how a shipment is classified as on time, late or "
                                           "excluded.")
        doc.h("3. Worked examples from the shipment records")
        rows = []
        for e in self.d["examples"]:
            rows.append([e["shipment_id"], e["status"], e["booked"], e["promised_date"], e["delivered"] or "-",
                         e["verdict"]])
        doc.table(["Shipment ID", "Status", "Booked (IST)", "Promised", "Delivered (IST)", "Classification"], rows,
                  "Example shipments and how this policy classifies them.")
        doc.h("4. Network figures under this definition")
        n = self.net
        doc.p(f"For shipments booked {self.period}: {n.n:,} shipments were booked, {n.delivered:,} delivered, "
              f"{n.cancelled:,} cancelled and {n.delayed:,} carry the manual delayed flag. The network on-time rate "
              f"is {pct(n.ot)} of delivered shipments. Because flagged-delayed shipments have no delivery date yet "
              f"and their promised dates have passed, they all count as late on any reporting date after "
              f"{self.hi:%d %B %Y}.")
        doc.h("5. Rules for reports")
        doc.bullets(["Always state the booking window and the reporting (as-of) date for late counts.",
                     "Never report the delayed flag as a measure of lateness.",
                     "Round rates to one decimal place in reports; contracts are evaluated on full percentage points."])
        return doc

    # ---------- 7 cancellation
    def pol_cancel(self):
        doc = Doc("POL-CANCELLATION", "Policy: Shipment Cancellations and Fees", "Policy", {
            "Version": "1.3", "Effective from": "1 April 2026", "Owner": "Customer Operations",
            "Applies to": "All customer segments and carriers", "Note": DISCLAIMER})
        doc.h("1. When a shipment can be cancelled")
        doc.p("A customer can cancel a booked shipment in the portal until the carrier confirms pickup. After pickup "
              "a cancellation becomes a return-to-origin request. Cancelled shipments stay in the records with status "
              "'cancelled'; they are excluded from freight revenue and from on-time measurement.")
        doc.table(["Notice before pickup", "Fee charged to the customer"], CANCEL_FEES,
                  "Cancellation fee schedule (applies to all segments unless a contract says otherwise).",
                  widths=[70 * mm, 90 * mm])
        doc.figure(self.c.timeline([("> 48 h", "free"), ("24-48 h", "10% fee"), ("< 24 h", "25% fee"),
                                    ("after pickup", "100% + return")]),
                   "Cancellation fee tiers along the time to pickup.")
        doc.h("2. Cancellation limits by segment")
        doc.p("Each segment has a cancellation-rate ceiling (cancelled shipments as a share of all bookings in a "
              "quarter). A customer above the ceiling for two quarters is moved to prepaid booking.")
        rows = []
        for seg, st in SEGMENT_TERMS.items():
            s = self.cube.s(segment=seg)
            rows.append([st["label"], pct(st["cancel_limit"], 0), s.n, s.cancelled, pct(s.cancel_rate),
                         "above ceiling" if s.cancel_rate > st["cancel_limit"] else "within ceiling"])
        doc.table(["Segment", "Ceiling", "Bookings", "Cancelled", "Cancellation rate", "Status"], rows,
                  f"Cancellation rate by segment, shipments booked {self.period}.")
        vals = [self.cube.s(carrier=c).cancel_rate for c in CARRIERS]
        doc.figure(self.c.hbar(CARRIERS, vals, [CARRIER_COLOR[c] for c in CARRIERS], xmax=0.25,
                               xlabel="Cancelled shipments as a share of bookings"),
                   f"Cancellation rate by carrier, shipments booked {self.period}.")
        doc.h("3. Refunds")
        doc.bullets(["Prepaid freight is refunded minus the fee within 7 business days.",
                     "If the carrier caused the cancellation (no vehicle, missed pickup window) no fee is charged and "
                     "the carrier pays Acme the 25% tier as a penalty.",
                     "Repeated same-day cancellations by one customer are reviewed by the segment owner."])
        return doc

    # ---------- 8 weight bands
    def pol_weight(self):
        doc = Doc("POL-WEIGHT-BANDS", "Policy: Weight Bands, Handling and Packaging", "Policy", {
            "Version": "1.1", "Effective from": "1 April 2026", "Owner": "Hub Operations",
            "Applies to": "All origin hubs", "Note": DISCLAIMER})
        doc.h("1. Weight bands")
        doc.p("Rates in every carrier contract are set per weight band. The maximum weight for a single shipment "
              "is 1,000 kg; heavier consignments are split into several shipments.")
        names = {1: "A", 2: "B", 3: "C", 4: "D"}
        handling = {1: "Manual handling, single person, standard carton or bag",
                    2: "Two-person lift or pallet jack; corner protection",
                    3: "Palletised; forklift at loading; stretch-wrapped",
                    4: "Palletised and strapped; forklift and tail-lift vehicle; pre-booked dock slot"}
        rows = []
        for r in self.d["band_rows"]:
            b = r["band"] + 1
            lo, hi = WEIGHT_BANDS[b - 1]
            rows.append([f"Band {names[b]}", f"{lo} to {hi} kg", handling[b], r["n"], inr(r["avg_cost"]),
                         f"INR {r['per_kg']}"])
        doc.table(["Band", "Weight", "Handling rule", "Shipments", "Avg freight", "Freight per kg"], rows,
                  f"Weight bands with handling rules, and actual shipments per band ({self.period}).",
                  widths=[15 * mm, 22 * mm, 62 * mm, 18 * mm, 25 * mm, 22 * mm])
        doc.figure(self.c.hist(self.d["weights"], [250, 500, 750]),
                   "Distribution of shipment weights in 50 kg bins, with band boundaries at 250, 500 and 750 kg.")
        doc.h("2. Mode guidance by band")
        doc.bullets(["Band A and B urgent shipments may use air (BlueDart Express).",
                     "Band C and D shipments should use road or rail; sea (Maersk Line coastal service) is allowed "
                     "for Band D on Kochi, Kolkata and Ahmedabad lanes when the customer accepts the standard "
                     "five-day promise.",
                     "Any Band D shipment needs a pre-booked dock slot at the origin hub (see HUB documents)."])
        doc.h("3. Packaging and weight disputes")
        doc.p("The hub weighs every shipment at induction. If the carrier's re-weigh differs by more than 2%, the "
              "hub weight is used unless the carrier provides a calibrated weighbridge slip within 48 hours.")
        return doc

    # ---------- 9 claims
    def pol_claims(self):
        doc = Doc("POL-CLAIMS", "Policy: Loss and Damage Claims", "Policy", {
            "Version": "1.0", "Effective from": "1 April 2026", "Owner": "Risk and Claims",
            "Applies to": "All carriers", "Note": DISCLAIMER})
        doc.h("1. Process")
        doc.figure(self.c.flow(["Customer reports loss or damage", "Hub logs claim in TMS within 24 h",
                                "Evidence pack: photos, POD remarks, weight slip", "Claim notified to carrier",
                                "Carrier accepts / disputes in 10 days", "Settlement credited on next invoice"],
                               decision_notes={3: "within the carrier's\nnotice window", 4: "disputes go to\n"
                                                                                           "Head of Carrier Mgmt"}),
                   "Claims workflow from customer report to settlement.", width_mm=140)
        doc.h("2. Notice windows and liability limits")
        rows = [[c, CARRIER_TERMS[c]["mode"], f"{CARRIER_TERMS[c]['claim_days']} days",
                 f"INR {CARRIER_TERMS[c]['liability_per_kg']} per kg"] for c in CARRIERS]
        doc.table(["Carrier", "Mode", "Notice window", "Liability limit"], rows,
                  "Claim notice windows and liability limits by carrier (from the carrier agreements).",
                  widths=[40 * mm, 20 * mm, 30 * mm, 40 * mm])
        doc.p("Example: a 400 kg road shipment with Delhivery damaged beyond repair can be claimed up to "
              f"{inr(400 * CARRIER_TERMS['Delhivery']['liability_per_kg'])} (400 kg x INR "
              f"{CARRIER_TERMS['Delhivery']['liability_per_kg']}), unless a higher value was declared.")
        doc.h("3. Rules")
        doc.bullets(["A claim filed after the notice window is rejected by the carrier and absorbed by Acme.",
                     "Late delivery alone is not a damage claim; it is handled through service credits in the "
                     "carrier agreement.",
                     "Claims above INR 2,00,000 need approval from the Head of Risk."])
        return doc

    # ---------- 10 allocation
    def pol_allocation(self):
        doc = Doc("POL-CARRIER-ALLOCATION", "Policy: Carrier Allocation Rules", "Policy", {
            "Version": "1.2", "Effective from": "1 April 2026", "Owner": "Network Planning",
            "Applies to": "All bookings", "Note": DISCLAIMER})
        doc.h("1. Default allocation")
        doc.p("The booking engine suggests a carrier from the shipment's weight band, urgency and customer "
              "segment. Planners may override it with a reason code. Target share of shipments per carrier is "
              "roughly equal (about 20% each) so that no lane depends on a single carrier.")
        doc.bullets(["Urgent Band A or B shipments: BlueDart Express (air).",
                     "Standard shipments under 750 kg: Delhivery or Gati (road), alternating by lane.",
                     "Band C and D shipments: Container Corp (rail) first, Gati second.",
                     "Coastal lanes (Kochi, Kolkata, Ahmedabad) with Band D: Maersk Line (sea) allowed.",
                     "Enterprise customers may name a preferred carrier in their contract."])
        n = self.net.n
        vals = [self.cube.s(carrier=c).n / n for c in CARRIERS]
        doc.figure(self.c.hbar(CARRIERS, vals, [CARRIER_COLOR[c] for c in CARRIERS], xmax=0.3,
                               xlabel="Share of all shipments booked"),
                   f"Actual share of shipments by carrier, booked {self.period}.")
        doc.h("2. Reallocation after poor performance")
        doc.p("If a carrier misses its contract on-time target for three consecutive months, Network Planning may "
              "move up to 30% of its volume to the best-performing carrier of the same or a faster mode for the next "
              "quarter. Reallocation is announced in the quarterly business review.")
        self.carrier_table(doc, f"Carrier performance used for allocation decisions, shipments booked {self.period}.")
        return doc

    # ---------- 11 escalation
    def pol_escalation(self):
        doc = Doc("POL-ESCALATION", "Policy: Late Shipment Escalation Matrix", "Policy", {
            "Version": "1.4", "Effective from": "1 May 2026", "Owner": "Control Tower",
            "Applies to": "All shipments not delivered by the promised date", "Note": DISCLAIMER})
        doc.h("1. Trigger")
        doc.p("A shipment enters escalation when it is flagged 'delayed' or when its promised date passes without "
              "proof of delivery, whichever comes first.")
        doc.table(["Segment", "First response to customer", "Owner", "Escalate to", "Compensation"],
                  [[st["label"], st["first_response"], st["owner"],
                    {"enterprise": "Head of Customer Operations after 24 h", "sme": "Customer Operations Manager "
                     "after 48 h", "retail": "Support Supervisor after 72 h"}[seg], st["credit"]]
                   for seg, st in SEGMENT_TERMS.items()],
                  "Escalation matrix by customer segment.", widths=[22 * mm, 30 * mm, 32 * mm, 45 * mm, 42 * mm])
        doc.figure(self.c.flow(["Shipment flagged delayed or promised date passed", "Control tower contacts carrier "
                                "for revised ETA (within 2 h)", "Customer informed per segment SLA",
                                "Daily follow-up until delivered", "Close: root cause code recorded"]),
                   "Escalation steps for a late or delayed shipment.", width_mm=135)
        doc.h("2. Current load on the escalation desk")
        rows = [[st["label"], self.cube.s(segment=seg).delayed, self.cube.s(segment=seg).open_n]
                for seg, st in SEGMENT_TERMS.items()]
        doc.table(["Segment", "Shipments flagged delayed", "Booked or in transit"], rows,
                  f"Open escalation workload by segment, shipments booked {self.period}.")
        return doc

    # ---------- 12-16 hubs
    HUBS = {
        "Bengaluru": dict(area="Hoskote logistics park, east of the city", doors=18, hours="06:00 to 23:00 IST",
                          cutoff="18:00 IST", staff=64, risks=["Heavy urban congestion on the outer ring road "
                          "delays first-mile pickups between 08:00 and 11:00.", "South-west monsoon showers "
                          "June to September slow loading on open docks."]),
        "Chennai": dict(area="Sriperumbudur industrial corridor", doors=20, hours="05:00 to 23:00 IST",
                        cutoff="18:30 IST", staff=71, risks=["North-east monsoon (October to December) can close "
                        "approach roads for a day or more.", "Port-linked truck queues on the Ennore corridor."]),
        "Delhi": dict(area="Kundli-Manesar-Palwal belt, northern hub", doors=24, hours="24 hours",
                      cutoff="19:00 IST", staff=82, risks=["Dense fog December to January reduces night driving.",
                      "Summer heat (May to June) restricts daytime loading of temperature-sensitive goods."]),
        "Hyderabad": dict(area="Shamshabad, near the airport cargo terminal", doors=16, hours="06:00 to 22:00 IST",
                          cutoff="18:00 IST", staff=55, risks=["Flash flooding in low-lying approach roads during "
                          "heavy rain (July to September).", "Shared airport road traffic at peak hours."]),
        "Mumbai": dict(area="Bhiwandi warehousing cluster", doors=22, hours="24 hours", cutoff="19:00 IST",
                       staff=78, risks=["South-west monsoon (June to September) causes waterlogging and ghat "
                       "closures towards Pune.", "Random e-way bill inspections at state checkpoints "
                       "add 1 to 3 hours."]),
    }

    def hub(self, city):
        h = self.HUBS[city]
        s = self.cube.s(origin=city)
        doc = Doc(f"HUB-{city.upper()}", f"Origin Hub Profile: {city}", "Hub operations profile", {
            "Hub": f"Acme {city} origin hub", "Location": h["area"], "Operating hours": h["hours"],
            "Booking cut-off": f"{h['cutoff']} for same-day pickup", "Dock doors": h["doors"],
            "Staff": f"{h['staff']} (three shifts where open 24 hours)", "Owner": f"Hub Manager, {city}",
            "Note": DISCLAIMER})
        doc.h("1. Role in the network")
        custs = [c for c in self.d["customers"] if c["city"] == city]
        doc.p(f"The {city} hub consolidates outbound freight from {len(custs)} customers based in {city} and "
              f"dispatches it to Ahmedabad, Jaipur, Kochi, Kolkata and Pune with all five contracted carriers. "
              f"Between {self.period} it dispatched {s.n:,} shipments ({pct(s.n / self.net.n)} of the network), "
              f"of which {s.delivered:,} have been delivered with an on-time rate of {pct(s.ot)} against a network "
              f"average of {pct(self.net.ot)}.")
        doc.figure(self.c.network(highlight_origin=city, lanes=[(city, d) for d in DESTS]),
                   f"Outbound lanes from the {city} hub (schematic map, positions approximate).", width_mm=110)
        doc.h("2. Lane performance")
        rows = []
        for d in DESTS:
            ls = self.cube.s(origin=city, dest=d)
            rows.append([f"{city} to {d}", ls.n, ls.delivered, pct(ls.ot), f"{ls.transit:.2f}", ls.delayed,
                         inr(ls.revenue)])
        doc.table(["Lane", "Booked", "Delivered", "On-time", "Avg transit (days)", "Flagged delayed",
                   "Freight revenue"], rows, f"Outbound lanes from {city}, shipments booked {self.period}.")
        vals = [self.cube.s(origin=city, carrier=c).ot or 0 for c in CARRIERS]
        doc.figure(self.c.hbar(CARRIERS, vals, [CARRIER_COLOR[c] for c in CARRIERS], xmax=1.0,
                               targets=[CARRIER_TERMS[c]["target"] for c in CARRIERS],
                               xlabel="On-time rate of delivered shipments"),
                   f"On-time rate by carrier for shipments dispatched from {city}, with contract targets as "
                   f"black ticks.")
        doc.h("3. Operating rules")
        doc.bullets([f"Bookings received after {h['cutoff']} are picked up the next day; the promised date is "
                     f"still booking date plus five days, so late bookings lose a day of slack.",
                     "Band D shipments (750 to 1,000 kg) need a dock slot booked 24 hours ahead.",
                     "Carrier vehicles must report 30 minutes before their slot; a missed slot is logged against "
                     "the carrier."])
        doc.h("4. Known local risks")
        doc.bullets(h["risks"])
        return doc

    # ---------- 17-19 segments
    def segment(self, seg):
        st = SEGMENT_TERMS[seg]
        s = self.cube.s(segment=seg)
        doc = Doc(st["id"], f"Customer Segment Playbook: {st['label']}", "Segment playbook", {
            "Segment": st["label"], "Segment owner": st["owner"],
            "On-time commitment": f"{pct(st['target'], 0)} of delivered shipments per month",
            "Cancellation ceiling": pct(st["cancel_limit"], 0), "Service review": st["review"],
            "Late compensation": st["credit"], "Note": DISCLAIMER})
        custs = [c for c in self.d["customers"] if c["segment"] == seg]
        doc.h("1. Who is in this segment")
        doc.p(f"The {st['label']} segment has {len(custs)} customers across Bengaluru, Chennai, Delhi, Hyderabad "
              f"and Mumbai. Between {self.period} they booked {s.n:,} shipments ({pct(s.n / self.net.n)} of all "
              f"bookings) and generated {inr(s.revenue)} of freight revenue. Their on-time rate was {pct(s.ot)} "
              f"against the {pct(st['target'], 0)} commitment, and {pct(s.cancel_rate)} of their bookings were "
              f"cancelled.")
        top = sorted(custs, key=lambda c: -c["revenue"])[:5]
        doc.table(["Customer", "City", "Signed up", "Shipments", "Freight revenue"],
                  [[c["customer_name"], c["city"], c["signup_date"], c["n"], inr(c["revenue"])] for c in top],
                  f"Top five {st['label']} customers by freight revenue, {self.period}.")
        doc.h("2. Service commitments")
        doc.bullets([f"On-time commitment: {pct(st['target'], 0)} of delivered shipments each month.",
                     f"First response on a late shipment: {st['first_response']} (POL-ESCALATION).",
                     f"Compensation for late delivery: {st['credit']}.",
                     f"Cancellation ceiling: {pct(st['cancel_limit'], 0)} of bookings per quarter (POL-CANCELLATION).",
                     f"Account governance: {st['review']}."])
        ys = self.month_series(segment=seg)
        doc.figure(self.c.lines([MONTH_SHORT[m] for m in self.months], {st["label"]: ys}, {st["label"]: SERIES1},
                                ref=st["target"], ref_label=f"commitment {pct(st['target'], 0)}"),
                   f"{st['label']} on-time rate by booking month against the {pct(st['target'], 0)} commitment "
                   f"(April starts {self.lo:%d %b}, October ends {self.hi:%d %b}).")
        missed = [MONTH_NAME[m] for m, v in zip(self.months, ys) if v is not None and v < st["target"]]
        doc.p(f"Months below the commitment: {', '.join(missed) if missed else 'none'}.")
        self.carrier_table(doc, f"Carrier performance for {st['label']} shipments, {self.period}.", segment=seg)
        doc.h("3. Playbook")
        plays = {"enterprise": ["Assign a named Key Account Manager for each customer.",
                                "Offer BlueDart Express air upgrade at road price when a road shipment is flagged "
                                "delayed within 48 hours of booking.",
                                "Share the monthly lane scorecard with the customer's logistics head."],
                 "sme": ["Route SME bookings through the shared desk; batch updates twice a day.",
                         "Encourage bookings before the hub cut-off to protect the five-day promise.",
                         "Offer quarterly volume discounts above 40 shipments."],
                 "retail": ["Self-service tracking in the portal; proactive SMS on delayed status.",
                            "Prefer road carriers for cost; no air upgrades.",
                            "Bundle small consignments to reach Band B rates."]}
        doc.bullets(plays[seg])
        return doc

    # ---------- 20-24 monthly reports
    MONTH_CONTEXT = {
        "2026-05": "May saw the first full month of the new carrier agreements. Maersk Line reported congestion at "
                   "the coastal transshipment port in the second half of the month (see INC-2026-05-MAERSK-PORT).",
        "2026-06": "Delhivery's hub scanning system had an outage in mid-June that delayed sorting at two of its "
                   "partner hubs (see INC-2026-06-DELHIVERY-OUTAGE). Monsoon onset reached Mumbai on schedule.",
        "2026-07": "Peak south-west monsoon. Gati's road lanes were hit "
                   "by landslides and diversions on ghat sections (see INC-2026-07-GATI-MONSOON). July is the weakest month of "
                   "the period for the network.",
        "2026-08": "Recovery month. Gati restored its normal routes, and Delhivery had its best month so far.",
        "2026-09": "Pre-festive volume build-up began in the last week. BlueDart Express flagged capacity limits on "
                   "evening air uplift out of Bengaluru and Hyderabad.",
    }

    def monthly(self, m):
        s = self.cube.s(month=m)
        i = self.months.index(m)
        prev = self.cube.s(month=self.months[i - 1]) if i else None
        name = MONTH_NAME[m]
        doc = Doc(f"OPS-REPORT-{m}", f"Monthly Operations Report: {name}", "Monthly operations report", {
            "Reporting month": f"{name} (shipments booked in the month, IST)", "Prepared by": "Performance Analytics",
            "Distribution": "Operations leadership, carrier managers, segment owners", "Note": DISCLAIMER})
        doc.h("1. Summary")
        delta = (s.ot - prev.ot) * 100 if prev else 0
        doc.p(f"In {name}, {s.n:,} shipments were booked and {s.delivered:,} of them have been delivered. The "
              f"network on-time rate was {pct(s.ot)}, {abs(delta):.1f} points {'up' if delta >= 0 else 'down'} on "
              f"the previous month. Freight revenue was {inr(s.revenue)} ({lakh(s.revenue)}). {s.cancelled} "
              f"shipments were cancelled ({pct(s.cancel_rate)}) and {s.delayed} carry the manual delayed flag.")
        doc.p(self.MONTH_CONTEXT[m])
        cs = {c: self.cube.s(month=m, carrier=c) for c in CARRIERS}
        best = max(cs, key=lambda c: cs[c].ot)
        worst = min(cs, key=lambda c: cs[c].ot)
        doc.p(f"Best carrier this month: {best} at {pct(cs[best].ot)}. Weakest carrier: {worst} at "
              f"{pct(cs[worst].ot)} against its {pct(CARRIER_TERMS[worst]['target'], 0)} target.")
        doc.h("2. Carrier scorecard")
        self.carrier_ot_chart(f"for shipments booked in {name}", doc, month=m)
        self.carrier_table(doc, f"Carrier scorecard for {name}.", month=m)
        doc.h("3. Lanes and segments")
        lanes = self.lane_stats(min_delivered=5, month=m)
        worst_lanes = sorted(lanes.items(), key=lambda kv: kv[1].ot)[:5]
        doc.table(["Lane", "Delivered", "On-time", "Avg transit (days)"],
                  [[f"{o} to {d}", ls.delivered, pct(ls.ot), f"{ls.transit:.2f}"] for (o, d), ls in worst_lanes],
                  f"Five weakest lanes in {name} by on-time rate (lanes with at least 5 delivered shipments).")
        rows = []
        for seg, st in SEGMENT_TERMS.items():
            ss = self.cube.s(month=m, segment=seg)
            rows.append([st["label"], ss.n, pct(ss.ot), pct(st["target"], 0),
                         "met" if ss.ot >= st["target"] else "missed", inr(ss.revenue)])
        doc.table(["Segment", "Booked", "On-time", "Commitment", "Result", "Freight revenue"], rows,
                  f"Segment results for {name}.")
        self.definitions_note(doc)
        return doc

    # ---------- 25 QBR Q3
    def qbr(self):
        q3 = ["2026-07", "2026-08", "2026-09"]
        q2 = [m for m in self.months if m < "2026-07"]
        a, b = self.cube.s(month=q2), self.cube.s(month=q3)
        doc = Doc("QBR-2026-Q3", "Quarterly Business Review: Q3 2026 (July to September)", "Quarterly business review",
                  {"Quarter": "July 1 to September 30, 2026 (bookings, IST)", "Prepared by": "Head of Carrier Management",
                   "Audience": "Executive committee, all carriers", "Note": DISCLAIMER})
        doc.h("1. Quarter at a glance")
        doc.table(["Measure", f"Q2 ({self.lo:%d %b} to 30 Jun)", "Q3 (Jul to Sep)"], [
            ["Shipments booked", f"{a.n:,}", f"{b.n:,}"], ["Delivered", f"{a.delivered:,}", f"{b.delivered:,}"],
            ["On-time rate", pct(a.ot), pct(b.ot)], ["Avg transit (days)", f"{a.transit:.2f}", f"{b.transit:.2f}"],
            ["Cancelled", a.cancelled, b.cancelled], ["Flagged delayed", a.delayed, b.delayed],
            ["Freight revenue", inr(a.revenue), inr(b.revenue)]],
            "Q2 versus Q3 headline measures. Q2 covers bookings from the start of records.",
            widths=[45 * mm, 50 * mm, 50 * mm])
        series = {c: self.month_series(carrier=c) for c in CARRIERS}
        doc.figure(self.c.lines([MONTH_SHORT[m] for m in self.months], series, CARRIER_COLOR),
                   f"Monthly on-time rate by carrier, {self.period}. April and October are partial months with "
                   f"fewer shipments, so their rates swing more.")
        doc.h("2. Service credits earned in Q3")
        doc.p("Credits are calculated per month under each carrier agreement: the credit rate times the full "
              "percentage points below target, capped, applied to that month's freight for the carrier.")
        rows, total = [], 0.0
        for c in CARRIERS:
            t = CARRIER_TERMS[c]
            for m in q3:
                cs = self.cube.s(carrier=c, month=m)
                pts, share = credit_for(cs.ot, t["target"], t["credit_per_pt"], t["cap"])
                amt = share * cs.revenue
                total += amt
                rows.append([c, MONTH_SHORT[m], pct(cs.ot), pct(t["target"], 0), pts, f"{share * 100:.1f}%",
                             inr(cs.revenue), inr(amt)])
        doc.table(["Carrier", "Month", "On-time", "Target", "Points below", "Credit rate", "Month freight",
                   "Credit"], rows, f"Q3 service credit calculation. Total credits due to Acme: {inr(total)}.",
                  widths=[28 * mm, 13 * mm, 17 * mm, 15 * mm, 17 * mm, 17 * mm, 30 * mm, 25 * mm])
        doc.h("3. Segment commitments")
        rows = []
        for seg, st in SEGMENT_TERMS.items():
            ss = self.cube.s(month=q3, segment=seg)
            rows.append([st["label"], pct(ss.ot), pct(st["target"], 0), "met" if ss.ot >= st["target"] else "missed",
                         pct(ss.cancel_rate), pct(st["cancel_limit"], 0)])
        doc.table(["Segment", "Q3 on-time", "Commitment", "Result", "Q3 cancellation rate", "Ceiling"], rows,
                  "Q3 results against segment commitments.")
        doc.h("4. Decisions")
        streaks = []
        for c in CARRIERS:
            if all((self.cube.s(carrier=c, month=m).ot or 1) < CARRIER_TERMS[c]["target"] for m in q3):
                streaks.append(c)
        doc.bullets([
            "Carriers below target in all three Q3 months (performance review triggered under the agreement): "
            + (", ".join(streaks) if streaks else "none") + ".",
            "Gati's July monsoon disruption is accepted as force majeure for July only; credits still apply.",
            "Network Planning to propose Q4 reallocation for carriers under review, per POL-CARRIER-ALLOCATION.",
            "Lane review for the five weakest lanes continues (LANE-REVIEW-2026)."])
        return doc

    # ---------- 26-29 incidents
    INCIDENTS = [
        dict(id="INC-2026-05-MAERSK-PORT", carrier="Maersk Line", month="2026-05",
             title="Incident Report: Coastal Port Congestion Affecting Maersk Line",
             window="16 May 2026 to 31 May 2026", severity="Major",
             cause="Berth congestion at the coastal transshipment port after a crane breakdown added two to three "
                   "days of dwell time to containerised feeder services.",
             events=[("16 May", "Crane failure at berth 4"), ("18 May", "Dwell time +48 h"),
                     ("21 May", "Acme diverts urgent Band A/B to air"), ("27 May", "Second crane restored"),
                     ("31 May", "Dwell time normal")],
             actions=["Maersk to give 24-hour notice of berth delays on all coastal lanes.",
                      "Acme to cap Maersk share on Kochi and Kolkata lanes at 25% in peak months.",
                      "Credits for May applied per SLA-MAERSK."]),
        dict(id="INC-2026-06-DELHIVERY-OUTAGE", carrier="Delhivery", month="2026-06",
             title="Incident Report: Delhivery Hub Scanning System Outage",
             window="11 June 2026 to 14 June 2026", severity="Major",
             cause="A failed software update to the hub sortation and scanning system forced manual sorting at two "
                   "partner hubs for four days, creating a backlog that took another week to clear.",
             events=[("11 Jun", "Scanner update fails"), ("12 Jun", "Manual sorting begins"),
                     ("14 Jun", "System rolled back"), ("18 Jun", "Backlog 50% cleared"), ("21 Jun", "Normal")],
             actions=["Delhivery to run system updates only between 01:00 and 04:00 IST with rollback tested.",
                      "Acme control tower to receive outage alerts within 1 hour.",
                      "June credits applied per SLA-DELHIVERY where the monthly rate is below target."]),
        dict(id="INC-2026-07-GATI-MONSOON", carrier="Gati", month="2026-07",
             title="Incident Report: Monsoon Landslides on Gati Road Lanes",
             window="3 July 2026 to 28 July 2026", severity="Critical",
             cause="Heavy south-west monsoon rain caused landslides and road closures on several ghat sections of "
                  "the national highways Gati uses; trucks were diverted through longer routes adding 1 to 2 days.",
             events=[("3 Jul", "First ghat closure"), ("9 Jul", "Diversions via longer route"),
                     ("15 Jul", "Second landslide"), ("22 Jul", "One lane reopened"), ("28 Jul", "Normal routes")],
             actions=["Gati to pre-position trucks on the plains side of the ghats from 15 June each year.",
                      "Acme to shift Band C/D volume on the lanes in Table 1 to Container Corp rail during red "
                      "alerts.",
                      "Force majeure accepted for July; service credits still apply (QBR-2026-Q3)."]),
        dict(id="INC-2026-10-BLUEDART-PEAK", carrier="BlueDart Express", month="2026-10",
             title="Incident Report: BlueDart Express Pre-Festive Air Capacity Shortfall",
             window="1 October 2026 to 15 October 2026", severity="Moderate",
             cause="Pre-festive e-commerce volumes took most evening belly-hold capacity on flights out of Bengaluru "
                   "and Hyderabad; Acme shipments were rolled to next-day flights.",
             events=[("1 Oct", "Evening uplift capped"), ("4 Oct", "Rollovers start"),
                     ("8 Oct", "Extra freighter requested"), ("12 Oct", "Freighter slot added"),
                     ("15 Oct", "End of records window")],
             actions=["BlueDart to reserve a fixed Acme allocation on evening flights for October and November.",
                      "Acme to move non-urgent Band B shipments to road during festive peaks.",
                      "October is a partial month in the records (to 15 Oct); review again with full data."]),
    ]

    def incident(self, inc):
        c, m = inc["carrier"], inc["month"]
        s = self.cube.s(carrier=c, month=m)
        others = [x for x in self.months if x != m]
        base = self.cube.s(carrier=c, month=others)
        doc = Doc(inc["id"], inc["title"], "Incident report", {
            "Carrier": c, "Incident window": inc["window"], "Severity": inc["severity"],
            "Reported by": "Control Tower", "Status": "Closed", "Note": DISCLAIMER})
        doc.h("1. What happened")
        doc.p(inc["cause"])
        doc.figure(self.c.timeline(inc["events"]), f"Timeline of incident {inc['id']}.")
        doc.h("2. Impact")
        t = CARRIER_TERMS[c]
        pts, share = credit_for(s.ot, t["target"], t["credit_per_pt"], t["cap"])
        doc.p(f"For shipments booked with {c} in {MONTH_NAME[m]}: {s.n} booked, {s.delivered} delivered, "
              f"{s.delayed} flagged delayed and {s.cancelled} cancelled. The on-time rate was {pct(s.ot)}, compared "
              f"with {pct(base.ot)} for {c} in the other months and a contract target of {pct(t['target'], 0)}. "
              + (f"The month is {pts} full points below target, so a service credit of {share * 100:.1f}% of the "
                 f"month's freight ({inr(share * s.revenue)} on {inr(s.revenue)}) is due under {t['id']}."
                 if pts else f"Despite the incident the monthly rate stayed at or above target, so no credit is due."))
        lanes = self.lane_stats(min_delivered=3, carrier=c, month=m)
        worst = sorted(lanes.items(), key=lambda kv: kv[1].ot)[:5]
        doc.table(["Lane", "Delivered", "On-time", "Avg transit (days)"],
                  [[f"{o} to {d}", ls.delivered, pct(ls.ot), f"{ls.transit:.2f}"] for (o, d), ls in worst],
                  f"Most affected {c} lanes in {MONTH_NAME[m]} (lanes with at least 3 delivered shipments).")
        net = self.month_series()
        doc.figure(self.c.lines([MONTH_SHORT[x] for x in self.months],
                                {c: self.month_series(carrier=c), "Network (all carriers)": net},
                                {c: CARRIER_COLOR[c], "Network (all carriers)": MUTED},
                                ref=t["target"], ref_label=f"{c} target", shade=self.months.index(m)),
                   f"{c} monthly on-time rate against the network and its contract target; the incident month "
                   f"({MONTH_NAME[m]}) is shaded.")
        doc.h("3. Corrective actions")
        doc.bullets(inc["actions"])
        return doc

    # ---------- 30 lane review
    def lane_review(self):
        doc = Doc("LANE-REVIEW-2026", "Lane Performance Review: Weakest Lanes, April to October 2026",
                  "Network review", {"Scope": f"All 25 lanes, shipments booked {self.period}",
                                     "Prepared by": "Network Planning", "Status": "Actions in progress",
                                     "Note": DISCLAIMER})
        lanes = self.lane_stats()
        order = sorted(lanes.items(), key=lambda kv: kv[1].ot)
        doc.h("1. Findings")
        w = order[:5]
        doc.p(f"The network on-time rate is {pct(self.net.ot)}. Five lanes sit well below it: "
              + "; ".join(f"{o} to {d} ({pct(ls.ot)})" for (o, d), ls in w)
              + f". The best lane is {order[-1][0][0]} to {order[-1][0][1]} at {pct(order[-1][1].ot)}. Long-haul "
                f"lanes into Kolkata and Jaipur from the south show the highest transit times.")
        doc.figure(self.c.network(lanes=[k for k, _ in w], lane_labels=[pct(v.ot, 0) for _, v in w]),
                   "The five weakest lanes by on-time rate (labels show the on-time rate; schematic map).",
                   width_mm=115)
        labels = [f"{o[:3]}-{d[:3]}" for (o, d), _ in order]
        doc.figure(self.c.vbar(labels, [v.ot for _, v in order], fmt=lambda v: f"{v * 100:.0f}",
                               ylabel="On-time rate (%)", size=(7.2, 2.8)),
                   "On-time rate (%) for all 25 lanes, weakest first. Labels are origin-destination abbreviations "
                   "(for example Ben-Jai is Bengaluru to Jaipur).")
        rows = [[f"{o} to {d}", ls.n, ls.delivered, pct(ls.ot), f"{ls.transit:.2f}", ls.delayed]
                for (o, d), ls in order[:8]]
        doc.table(["Lane", "Booked", "Delivered", "On-time", "Avg transit (days)", "Flagged delayed"], rows,
                  "Eight weakest lanes in detail.")
        (o, d), _ = order[0]
        rows = []
        for c in CARRIERS:
            cs = self.cube.s(origin=o, dest=d, carrier=c)
            rows.append([c, cs.n, pct(cs.ot), f"{cs.transit:.2f}" if cs.transit else "n/a"])
        doc.table(["Carrier", "Booked", "On-time", "Avg transit (days)"], rows,
                  f"Carrier breakdown for the weakest lane, {o} to {d}.")
        doc.h("2. Actions")
        doc.bullets([f"Pilot a Container Corp rail block train on {o} to {d} for Band C/D freight from November.",
                     "Move the booking cut-off one hour earlier on the five weakest lanes so pickups leave the same "
                     "evening.",
                     "Add a weekly lane review between the hub managers and carrier account managers.",
                     "Re-measure in the Q4 2026 business review; target is every lane at or above 78%."])
        return doc

    # ---------- registry
    def all_docs(self):
        out = {}
        for c in CARRIERS:
            out[CARRIER_TERMS[c]["id"]] = lambda c=c: self.sla(c)
        out.update({"POL-ONTIME-DEFINITION": self.pol_ontime, "POL-CANCELLATION": self.pol_cancel,
                    "POL-WEIGHT-BANDS": self.pol_weight, "POL-CLAIMS": self.pol_claims,
                    "POL-CARRIER-ALLOCATION": self.pol_allocation, "POL-ESCALATION": self.pol_escalation})
        for city in ORIGINS:
            out[f"HUB-{city.upper()}"] = lambda city=city: self.hub(city)
        for seg, st in SEGMENT_TERMS.items():
            out[st["id"]] = lambda seg=seg: self.segment(seg)
        for m in ["2026-05", "2026-06", "2026-07", "2026-08", "2026-09"]:
            out[f"OPS-REPORT-{m}"] = lambda m=m: self.monthly(m)
        out["QBR-2026-Q3"] = self.qbr
        for inc in self.INCIDENTS:
            out[inc["id"]] = lambda inc=inc: self.incident(inc)
        out["LANE-REVIEW-2026"] = self.lane_review
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "documents"))
    ap.add_argument("--only", default="", help="comma-separated document IDs")
    args = ap.parse_args()
    url = os.environ.get("LOGISTICS_DB_URL")
    if not url:
        raise SystemExit("Set LOGISTICS_DB_URL to the logistics Postgres URL (read-only role is enough).")
    data = asyncio.run(load_data(url))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        b = Builder(data, Charts(Path(tmp)))
        docs = b.all_docs()
        wanted = [x.strip() for x in args.only.split(",") if x.strip()] or list(docs)
        for doc_id in wanted:
            doc = docs[doc_id]()
            path = out / f"{doc_id}.pdf"
            doc.build(path)
            print(f"wrote {path.name}  ({doc.n_fig} figures, {doc.n_tab} tables)")
    print(f"{len(wanted)} documents in {out}")


if __name__ == "__main__":
    main()
