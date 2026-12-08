# Write results.html, a page of Chart.js graphs, into a run folder.
#
# Draws whatever tables the folder holds: log.csv (training progress),
# profile.csv (phase timings), elo.csv / elo_*.csv (Elo per checkpoint),
# head_to_head.csv (one bar per match), ladder.csv (Edax ladder). A folder
# without log.csv but with sub-folders that have one (a sweep) gets them all
# on the same axes. --index writes runs/index.html listing every run page.
# The data is embedded in the HTML; Chart.js is loaded from a CDN.
import argparse
import csv
import glob
import json
import os

# Cap points per line and smooth the noisy per-update columns.
MAX_POINTS = 600
SMOOTH_WINDOW = 20


def read_csv(path):
    """Read a CSV file into a list of dicts, one per row."""
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def column(rows, name, scale=1.0):
    """One column of a table as floats (None where the cell is empty)."""
    values = []

    for row in rows:
        text = row.get(name, "")

        if text == "" or text is None:
            values.append(None)
        else:
            values.append(float(text) * scale)

    return values


def smooth(values, window=SMOOTH_WINDOW):
    """Moving average over the last 'window' values, skipping empty cells."""
    out = []

    for i in range(len(values)):
        chunk = values[max(0, i - window + 1):i + 1]
        chunk = [v for v in chunk if v is not None]

        if chunk:
            out.append(sum(chunk) / len(chunk))
        else:
            out.append(None)

    return out


def thin(xs, ys):
    """Keep at most MAX_POINTS evenly spaced points of a line, always including the last one."""
    if len(xs) <= MAX_POINTS:
        return xs, ys

    step = (len(xs) - 1) / (MAX_POINTS - 1)
    picked = [round(i * step) for i in range(MAX_POINTS)]

    return [xs[i] for i in picked], [ys[i] for i in picked]


def points(xs, ys):
    """Pair up two columns into {x, y} points, dropping rows where either is empty."""
    kept_x = []
    kept_y = []

    for x, y in zip(xs, ys):
        if x is not None and y is not None:
            kept_x.append(x)
            kept_y.append(y)

    kept_x, kept_y = thin(kept_x, kept_y)

    return [{"x": x, "y": y} for x, y in zip(kept_x, kept_y)]


def find_runs(folder):
    """Training logs under a folder as (label, path): its own log.csv, sub-folder logs,
    or log_<name>.csv files copied in by a comparison job."""
    own = os.path.join(folder, "log.csv")

    if os.path.exists(own):
        return [(os.path.basename(folder.rstrip("/")), own)]

    runs = []

    for path in sorted(glob.glob(os.path.join(folder, "*", "log.csv"))):
        runs.append((os.path.basename(os.path.dirname(path)), path))

    for path in sorted(glob.glob(os.path.join(folder, "log_*.csv"))):
        label = os.path.basename(path)[len("log_"):-len(".csv")]
        runs.append((label, path))

    return runs


def find_elo_tables(folder, runs):
    """Elo tables: each run's own elo.csv, plus any elo_<name>.csv copied into the folder."""
    tables = []

    for label, log_path in runs:
        # A copied log has no elo.csv next to it; its table is elo_<name>.csv below.
        if os.path.basename(log_path) != "log.csv":
            continue

        path = os.path.join(os.path.dirname(log_path), "elo.csv")

        if os.path.exists(path):
            tables.append((label, path))

    for path in sorted(glob.glob(os.path.join(folder, "elo_*.csv"))):
        label = os.path.basename(path)[len("elo_"):-len(".csv")]
        tables.append((label, path))

    return tables


def training_charts(runs):
    """Charts built from the training logs: speed, losses, entropy and score against a random player."""
    # (column, title, y label, smooth?)
    specs = [
        ("steps_per_s", "Self-play moves per second", "moves / s", True),
        ("games_per_s", "Games finished per second", "games / s", True),
        ("policy_loss", "Policy loss", "loss", True),
        ("value_loss", "Value loss", "loss", True),
        ("entropy", "Policy entropy", "nats", True),
        ("score_vs_random", "Score against a random player", "score (1 = all wins)", False),
    ]
    charts = []

    for name, title, y_label, smoothed in specs:
        lines = []

        for label, log_path in runs:
            rows = read_csv(log_path)
            minutes = column(rows, "seconds", 1 / 60)
            ys = column(rows, name)

            if smoothed:
                ys = smooth(ys)

            data = points(minutes, ys)

            if data:
                lines.append({"label": label, "data": data})

        if lines:
            charts.append({"kind": "line", "title": title, "x": "training time (minutes)",
                           "y": y_label, "lines": lines})

    return charts


# First steps of a profile are one-time set-up; left out of averages, as in profiler.py.
PROFILE_SKIP = 5


def profile_steps(rows):
    """profile.csv -> ({step: {phase: (cpu_ms, gpu_ms|None)}}, {step: (seconds, peak_mb|None, wall_ms)})."""
    phases = {}
    totals = {}

    for row in rows:
        step = int(row["step"])
        gpu = float(row["gpu_ms"]) if row["gpu_ms"] else None

        # The 'total' row carries the step's wall time and memory peak.
        if row["phase"] == "total":
            peak = float(row["peak_mb"]) if row["peak_mb"] else None
            totals[step] = (float(row["seconds"]), peak, float(row["cpu_ms"]))
        else:
            phases.setdefault(step, {})[row["phase"]] = (float(row["cpu_ms"]), gpu)

    return phases, totals


def stack_names(names):
    """Phases to stack: a phase with parts ("search.net", ...) is shown as its parts."""
    parents = {n.split(".", 1)[0] for n in names if "." in n}
    shown = []

    for name in names:
        if name in parents:
            continue
        shown.append(name)

    return shown


def profile_charts(runs):
    """Charts from profile.csv (written with --profile): where each step's time goes, per run."""
    profiles = []

    for label, run in runs:
        path = os.path.join(run, "profile.csv")
        if os.path.exists(path):
            profiles.append((label,) + profile_steps(read_csv(path)))

    if not profiles:
        return []

    names = []
    # Phase names in order of first appearance, 'other' always last.
    for _, phases, _ in profiles:
        for step_phases in phases.values():
            for name in step_phases:
                if name not in names:
                    names.append(name)
    if "other" in names:
        names.remove("other")
        names.append("other")
    shown = stack_names(names)

    charts = []
    # One stacked bar per run, for the CPU clock and for the GPU timers.
    for clock, index in (("CPU", 0), ("GPU", 1)):
        series = {name: [] for name in shown}
        labels = []
        any_value = False

        for label, phases, _ in profiles:
            steady = [s for s in phases if s > PROFILE_SKIP] or list(phases)
            labels.append(label)

            for name in shown:
                values = [phases[s][name][index] for s in steady if name in phases[s]]
                values = [v for v in values if v is not None]
                if values:
                    any_value = True
                # Averaged over all steady steps, so a phase that runs every 100 steps
                # counts as 1/100 of its time.
                series[name].append(round(sum(values) / max(len(steady), 1), 3))

        if not any_value:
            continue
        if clock == "CPU":
            title = "Time per step by phase (ms, wall clock)"
        else:
            title = "GPU time per step by phase (ms, first GPU)"
        # 'search.net' -> 'search: net'; a phase keeps one colour across charts;
        # phases that are always 0 are dropped.
        stacks = [{"label": name.replace(".", ": "), "values": series[name], "color": shown.index(name)}
                  for name in shown if any(series[name])]
        charts.append({"kind": "stack", "title": title, "x": "ms per step", "labels": labels, "stacks": stacks})

    # A single run also gets phase time over training. eval is a rare spike
    # that would hide everything else, so it stays out of this chart.
    if len(profiles) == 1:
        label, phases, totals = profiles[0]
        steps = sorted(s for s in phases if s in totals)
        minutes = [totals[s][0] / 60 for s in steps]
        lines = []

        for name in shown:
            if name == "eval":
                continue
            ys = [phases[s][name][0] if name in phases[s] else None for s in steps]
            data = points(minutes, smooth(ys))
            if data:
                lines.append({"label": name.replace(".", ": "), "data": data, "color": shown.index(name)})
        charts.append({"kind": "line", "title": "Phase time during training (ms per step, smoothed)",
                       "x": "job time (minutes)", "y": "ms per step", "lines": lines})

    # Peak GPU memory per step, for runs that measured it.
    memory = []
    for label, _, totals in profiles:
        steps = sorted(totals)
        data = points([totals[s][0] / 60 for s in steps], [totals[s][1] for s in steps])
        if data:
            memory.append({"label": label, "data": data})
    if memory:
        charts.append({"kind": "line", "title": "Peak GPU memory per step", "x": "job time (minutes)",
                       "y": "MB", "lines": memory})

    return charts


# Template for the interactive profile explorer.
PROFILE_PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "profile_page.html")


def profile_page_data(runs):
    """Everything the interactive profile page needs: every step of every profiled run, phase by phase."""
    out = []

    for label, run in runs:
        path = os.path.join(run, "profile.csv")
        if not os.path.exists(path):
            continue
        phases, totals = profile_steps(read_csv(path))
        steps = sorted(totals)

        names = []
        for s in steps:
            for name in phases.get(s, {}):
                if name not in names:
                    names.append(name)
        if "other" in names:
            names.remove("other")
            names.append("other")

        # One phase's per-step times on one clock; None where it did not run.
        def times(name, index):
            values = []
            for s in steps:
                cell = phases.get(s, {}).get(name)
                if cell is None or cell[index] is None:
                    values.append(None)
                else:
                    values.append(round(cell[index], 3))
            return values

        cpu = {name: times(name, 0) for name in names}
        gpu = {}
        for name in names:
            series = times(name, 1)
            if any(v is not None for v in series):
                gpu[name] = series

        peak = [totals[s][1] for s in steps]
        out.append({"label": label, "phases": names, "step": steps,
                    "sec": [round(totals[s][0], 2) for s in steps],
                    "total": [round(totals[s][2], 3) for s in steps],
                    "cpu": cpu, "gpu": gpu or None,
                    "peak": peak if any(p is not None for p in peak) else None})

    return out


def write_profile_page(folder, runs, title):
    """Write profile.html, the interactive explorer. Returns True if there was a profile to show."""
    data = profile_page_data(runs)
    if not data:
        return False

    with open(PROFILE_PAGE) as fh:
        page = fh.read()
    payload = json.dumps({"title": title, "skip": PROFILE_SKIP, "runs": data}, separators=(",", ":"))
    # A run name must not be able to close the <script> early.
    payload = payload.replace("</", "<\\/")
    page = page.replace("__TITLE__", title).replace("__DATA__", payload)

    out_path = os.path.join(folder, "profile.html")
    with open(out_path, "w") as fh:
        fh.write(page)
    print(f"wrote {out_path} ({len(data)} profiled run{'s' if len(data) > 1 else ''})")
    return True


def elo_charts(tables):
    """Elo above a random player, against training time and against training compute."""
    # (column, scale, x label, title): Elo against time, then against compute.
    axes = [
        ("seconds", 1 / 60, "training time (minutes)", "Elo against training time"),
        ("flops", 1e-15, "training compute (PFLOPs)", "Elo against training compute"),
    ]
    charts = []

    for x_name, scale, x_label, title in axes:
        lines = []

        for label, path in tables:
            rows = read_csv(path)
            data = points(column(rows, x_name, scale), column(rows, "elo"))
            lines.append({"label": label, "data": data})

        if lines:
            charts.append({"kind": "line", "title": title, "x": x_label, "y": "Elo above random",
                           "lines": lines, "dots": True})

    return charts


def head_to_head_chart(folder):
    """One horizontal bar per match in head_to_head.csv: A's score, with 50% marked as even."""
    path = os.path.join(folder, "head_to_head.csv")

    if not os.path.exists(path):
        return []

    rows = read_csv(path)
    labels = [row["label"] for row in rows]
    scores = [float(row["score"]) * 100 for row in rows]

    return [{"kind": "bars", "title": "Head-to-head: A's score (%)", "x": "score (%)",
             "labels": labels, "values": scores}]


def ladder_chart(folder):
    """Edax ladder score against training time, one line per run in ladder.csv."""
    path = os.path.join(folder, "ladder.csv")

    if not os.path.exists(path):
        return []

    by_run = {}

    for row in read_csv(path):
        point = {"x": float(row["seconds"]) / 60, "y": float(row["ladder"])}
        by_run.setdefault(row["run"], []).append(point)

    lines = []

    for run, data in by_run.items():
        lines.append({"label": run, "data": sorted(data, key=lambda p: p["x"])})

    return [{"kind": "line", "title": "Edax ladder score", "x": "training time (minutes)",
             "y": "levels beaten", "lines": lines, "dots": True}]


# Graph page template. __TITLE__, __CHARTS__ and __LINKS__ are filled in by main().
PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
/* light theme: page, cards, text, borders, and the line colours in order */
:root { --bg: #f5f7f6; --panel: #ffffff; --fg: #18201c; --muted: #58635e; --line: #d9e1dc;
        --colors: #1f7a5c, #b4532a, #3b6ea5, #8a5aa6, #c28a1e, #4f8c4f, #2f8f9d, #a33b5b, #6b7a2e, #8a918d; }
/* dark theme when the system asks for it */
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #111614; --panel: #19201d; --fg: #e5ece8; --muted: #9aa6a0; --line: #2b3531; color-scheme: dark } }
/* dark theme when the page is forced to dark */
:root[data-theme="dark"] { --bg: #111614; --panel: #19201d; --fg: #e5ece8; --muted: #9aa6a0; --line: #2b3531; color-scheme: dark }
/* page background and text */
body { margin: 0; padding: 24px 16px 48px; background: var(--bg); color: var(--fg);
       font: 14px/1.5 "IBM Plex Sans", "Helvetica Neue", Arial, sans-serif; }
/* one centred column */
main { max-width: 1100px; margin: 0 auto; }
/* the title and the line under it */
h1 { font-size: 22px; margin: 0 0 4px; }
.sub { color: var(--muted); margin: 0 0 20px; font-size: 13px; }
.sub a { color: var(--fg); font-weight: 600; }
/* chart cards in a grid that wraps on small screens */
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px; height: 300px; position: relative; }
</style>
</head>
<body>
<main>
  <h1>__TITLE__</h1>
  <p class="sub">Graphs only. The written results are in the project README.__LINKS__</p>
  <div class="grid" id="grid"></div>
</main>
<!-- Chart.js draws the graphs -->
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<script>
const CHARTS = __CHARTS__;                      // the chart descriptions written by report.py
const charts = [];                              // the charts drawn so far, so they can be redrawn
const tok = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();   // read a CSS token

// Draw (or redraw) every chart in the current theme's colours
function draw() {
  charts.forEach(c => c.destroy());             // remove the old charts
  charts.length = 0;                            // and forget them
  const grid = document.getElementById("grid"); // the card grid
  grid.innerHTML = "";                          // start empty
  const colors = tok("--colors").split(",").map(s => s.trim());   // the line colours in order
  const fg = tok("--fg"), muted = tok("--muted"), line = tok("--line");   // theme colours
  Chart.defaults.color = muted;                 // default text colour
  Chart.defaults.borderColor = line;            // default grid colour
  const base = { responsive: true, maintainAspectRatio: false, animation: false };   // fill the card, no animation

  CHARTS.forEach(spec => {                      // every chart
    const card = document.createElement("div"); // its card
    card.className = "card";                    // styled as above
    const canvas = document.createElement("canvas");   // where Chart.js draws
    card.appendChild(canvas);                   // into the card
    grid.appendChild(card);                     // into the grid
    const title = { display: true, text: spec.title, color: fg, font: { size: 14 } };   // the chart title

    if (spec.kind === "line") {                 // lines against a numeric axis
      const datasets = spec.lines.map((l, i) => ({   // one dataset per line, coloured in order (or by its fixed colour)
        label: l.label, data: l.data, borderColor: colors[(l.color ?? i) % colors.length], backgroundColor: colors[(l.color ?? i) % colors.length],
        borderWidth: 2, pointRadius: spec.dots ? 3 : 0, tension: 0 }));
      charts.push(new Chart(canvas, { type: "line", data: { datasets },
        options: Object.assign({}, base, {
          plugins: { title, legend: { display: datasets.length > 1, labels: { color: fg, boxWidth: 10 } } },   // legend only if several lines
          scales: { x: { type: "linear", title: { display: true, text: spec.x } },
                    y: { title: { display: true, text: spec.y } } } }) }));
    } else if (spec.kind === "stack") {         // one stacked horizontal bar per run, a colour per phase
      const datasets = spec.stacks.map((s, i) => ({   // one dataset per phase, coloured in order
        label: s.label, data: s.values, backgroundColor: colors[(s.color ?? i) % colors.length] }));
      const share = ctx => {                    // the hovered phase's share of its bar, in percent
        const total = ctx.chart.data.datasets.reduce((sum, d) => sum + (d.data[ctx.dataIndex] || 0), 0);
        return total ? (100 * ctx.parsed.x / total).toFixed(0) : "0";
      };
      charts.push(new Chart(canvas, { type: "bar", data: { labels: spec.labels, datasets },
        options: Object.assign({}, base, { indexAxis: "y",
          plugins: { title, legend: { labels: { color: fg, boxWidth: 10 } },   // the phase names
            tooltip: { callbacks: { label: ctx =>      // "play: 12.3 ms (41%)"
              `${ctx.dataset.label}: ${ctx.parsed.x.toFixed(1)} ms (${share(ctx)}%)` } } },
          scales: { x: { stacked: true, title: { display: true, text: spec.x } },
                    y: { stacked: true, ticks: { color: fg } } } }) }));
    } else {                                    // horizontal bars with a dashed line at 50%
      charts.push(new Chart(canvas, { type: "bar",
        data: { labels: spec.labels, datasets: [{ data: spec.values, backgroundColor: colors[0] },
          { type: "line", data: spec.values.map(() => 50), borderColor: muted, borderDash: [4, 4], pointRadius: 0, borderWidth: 1 }] },
        options: Object.assign({}, base, { indexAxis: "y",
          plugins: { title, legend: { display: false } },
          scales: { x: { min: 0, max: 100, title: { display: true, text: spec.x } }, y: { ticks: { color: fg } } } }) }));
    }
  });
}

draw();                                         // draw once when the page loads
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);   // redraw on a theme change
</script>
</body>
</html>
"""


# Index page template, one table per job kind. __GROUPS__ is filled in by write_index().
INDEX = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Runs</title>
<style>
/* the same light and dark tokens as the graph pages */
:root { --bg: #f5f7f6; --panel: #ffffff; --fg: #18201c; --muted: #58635e; --line: #d9e1dc; --link: #1f7a5c; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #111614; --panel: #19201d; --fg: #e5ece8; --muted: #9aa6a0; --line: #2b3531; --link: #4fc39a; color-scheme: dark } }
:root[data-theme="dark"] { --bg: #111614; --panel: #19201d; --fg: #e5ece8; --muted: #9aa6a0; --line: #2b3531; --link: #4fc39a; color-scheme: dark }
body { margin: 0; padding: 24px 16px 48px; background: var(--bg); color: var(--fg);
       font: 14px/1.5 "IBM Plex Sans", "Helvetica Neue", Arial, sans-serif; }
main { max-width: 1000px; margin: 0 auto; }
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 16px; margin: 24px 0 8px; }
.sub { color: var(--muted); margin: 0 0 8px; font-size: 13px; }
a { color: var(--link); }
table { border-collapse: collapse; width: 100%; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; }
th, td { text-align: left; padding: 6px 12px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; }
td.g { color: var(--muted); font-size: 13px; }
</style>
</head>
<body>
<main>
  <h1>Runs</h1>
  <p class="sub">Every job folder with a graph page, grouped by job kind. The written results are in the project README.</p>
__GROUPS__
</main>
</body>
</html>
"""


def graph_titles(page_path):
    """The chart titles written into a results.html, read back from its data."""
    with open(page_path) as fh:
        text = fh.read()

    # The chart specs sit in the page as one JSON line; read them back for the index.
    start = text.find("const CHARTS = ")
    end = text.find(";", start)
    charts = json.loads(text[start + len("const CHARTS = "):end])

    return [c["title"] for c in charts]


def write_index(runs_folder):
    """Write runs/index.html: a table of every job folder that has a results.html, grouped by kind."""
    groups = {}

    for name in sorted(os.listdir(runs_folder)):
        page = os.path.join(runs_folder, name, "results.html")

        if not os.path.exists(page):
            continue

        # Group by the part before the job id (compare_123 -> compare).
        kind = name.rsplit("_", 1)[0]
        groups.setdefault(kind, []).append((name, graph_titles(page)))

    sections = []

    for kind in sorted(groups):
        rows = []

        for name, titles in groups[kind]:
            link = f'<a href="{name}/results.html">{name}</a>'
            rows.append(f"<tr><td>{link}</td><td class=\"g\">{', '.join(titles)}</td></tr>")

        table = "<table><tr><th>Run</th><th>Graphs</th></tr>" + "".join(rows) + "</table>"
        sections.append(f"<h2>{kind} ({len(rows)})</h2>\n{table}")

    out_path = os.path.join(runs_folder, "index.html")

    with open(out_path, "w") as fh:
        fh.write(INDEX.replace("__GROUPS__", "\n".join(sections)))

    print(f"wrote {out_path} ({sum(len(g) for g in groups.values())} runs)")


def main():
    p = argparse.ArgumentParser(description="Write a page of graphs into a run folder")
    p.add_argument("folder", help="a run folder (log.csv inside) or a job folder with sub-runs")
    p.add_argument("--title", default="", help="page title (default: the folder name)")
    p.add_argument("--index", action="store_true", help="instead: write index.html listing every run page in the folder")
    args = p.parse_args()

    folder = args.folder.rstrip("/")

    if args.index:
        write_index(folder)
        return

    runs = find_runs(folder)

    charts = []
    charts += training_charts(runs)
    charts += profile_charts(runs)
    charts += elo_charts(find_elo_tables(folder, runs))
    charts += head_to_head_chart(folder)
    charts += ladder_chart(folder)

    if not charts:
        raise SystemExit(f"nothing to draw in {folder}: no log.csv, elo.csv, head_to_head.csv or ladder.csv")

    title = args.title or os.path.basename(folder)
    # Profiled runs also get the interactive explorer, linked from the graph page.
    if write_profile_page(folder, runs, title):
        links = ' <a href="profile.html">Explore the profile interactively &rarr;</a>'
    else:
        links = ""
    page = PAGE.replace("__TITLE__", title).replace("__CHARTS__", json.dumps(charts))
    page = page.replace("__LINKS__", links)

    out_path = os.path.join(folder, "results.html")

    with open(out_path, "w") as fh:
        fh.write(page)

    print(f"wrote {out_path} ({len(charts)} graphs)")


if __name__ == "__main__":
    main()
