# ---------------------------------------------------------------------------
# report.py
#
# Writes results.html into a run folder: a page of graphs, and nothing else.
# The written explanation of the results lives in the README.
#
#   Run from the project root, after a job has finished:
#       python eval/report.py runs/train_125782
#       python eval/report.py runs/sweep_125413        (one line per sub-run)
#       python eval/report.py runs/compare_125798      (Elo pool + head-to-head)
#
# The page draws whatever tables the folder holds:
#   log.csv            training progress        -> speed, losses, entropy, score vs random
#   profile.csv        --profile phase timings  -> time per step by phase (CPU and GPU), memory
#   elo.csv, elo_*.csv Elo per checkpoint       -> Elo against time and against compute
#   head_to_head.csv   matches between networks -> one bar per match
#   ladder.csv         Edax ladder              -> ladder score against training time
# A folder without log.csv but with sub-folders that have one (a sweep) gets
# all of them on the same axes, named after the sub-folders.
#
# The page needs nothing from the cluster: the data is written into the HTML,
# and Chart.js is loaded from a CDN when the page is opened.
# ---------------------------------------------------------------------------
import argparse   # command-line options
import csv        # reading the tables
import glob       # finding files by pattern
import json       # writing the data into the page
import os         # file paths

MAX_POINTS = 600      # at most this many points per line, so a long log does not make a heavy page
SMOOTH_WINDOW = 20    # moving-average window (in rows) for the noisy per-update speeds and losses


def read_csv(path):
    """Read a CSV file into a list of dicts, one per row."""
    with open(path, newline="") as fh:          # open the file
        return list(csv.DictReader(fh))         # every row as {column name: text}


def column(rows, name, scale=1.0):
    """One column of a table as floats (None where the cell is empty)."""
    values = []                                 # the column

    for row in rows:                            # every row
        text = row.get(name, "")                # the cell, or "" if the column is missing

        if text == "" or text is None:          # an empty cell
            values.append(None)                 # keep the row's place, with no value
        else:                                   # a number
            values.append(float(text) * scale)  # in the unit the chart wants

    return values                               # same length as the table


def smooth(values, window=SMOOTH_WINDOW):
    """Moving average over the last 'window' values, skipping empty cells."""
    out = []                                    # the smoothed values

    for i in range(len(values)):                # one output per input
        chunk = values[max(0, i - window + 1):i + 1]          # the last 'window' values up to this one
        chunk = [v for v in chunk if v is not None]           # without the empty cells

        if chunk:                               # something to average
            out.append(sum(chunk) / len(chunk))   # the average
        else:                                   # nothing but empty cells so far
            out.append(None)                    # stays empty

    return out                                  # same length as the input


def thin(xs, ys):
    """Keep at most MAX_POINTS evenly spaced points of a line, always including the last one."""
    if len(xs) <= MAX_POINTS:                   # short enough already
        return xs, ys                           # unchanged

    step = (len(xs) - 1) / (MAX_POINTS - 1)     # distance between the points we keep
    picked = [round(i * step) for i in range(MAX_POINTS)]   # their positions

    return [xs[i] for i in picked], [ys[i] for i in picked]   # the thinned line


def points(xs, ys):
    """Pair up two columns into {x, y} points, dropping rows where either is empty."""
    kept_x = []                                 # x values of the complete rows
    kept_y = []                                 # their y values

    for x, y in zip(xs, ys):                    # every row
        if x is not None and y is not None:     # both cells present
            kept_x.append(x)                    # keep x
            kept_y.append(y)                    # keep y

    kept_x, kept_y = thin(kept_x, kept_y)       # not too many points

    return [{"x": x, "y": y} for x, y in zip(kept_x, kept_y)]   # the form Chart.js reads


def find_runs(folder):
    """The training logs under a folder, as (label, path to log.csv):
    the folder's own log.csv, its sub-folders' log.csv, and log_<name>.csv files copied in by a comparison job."""
    own = os.path.join(folder, "log.csv")       # the folder's own log

    if os.path.exists(own):                     # the folder is one run
        return [(os.path.basename(folder.rstrip("/")), own)]   # named after itself

    runs = []                                   # (label, log path) of every run found

    for path in sorted(glob.glob(os.path.join(folder, "*", "log.csv"))):   # every sub-folder with a log
        runs.append((os.path.basename(os.path.dirname(path)), path))        # named after the sub-folder

    for path in sorted(glob.glob(os.path.join(folder, "log_*.csv"))):      # logs copied in by a comparison job
        label = os.path.basename(path)[len("log_"):-len(".csv")]           # the name between log_ and .csv
        runs.append((label, path))              # one run each

    return runs                                 # in name order


def find_elo_tables(folder, runs):
    """Elo tables: each run's own elo.csv, plus any elo_<name>.csv copied into the folder."""
    tables = []                                 # (label, path) of every table

    for label, log_path in runs:                # every training run
        if os.path.basename(log_path) != "log.csv":   # a copied log, not a run folder
            continue                            # its Elo table is found below, as elo_<name>.csv

        path = os.path.join(os.path.dirname(log_path), "elo.csv")   # the run's own ratings, if it was rated

        if os.path.exists(path):                # it was
            tables.append((label, path))        # one line, named after the run

    for path in sorted(glob.glob(os.path.join(folder, "elo_*.csv"))):   # tables copied in by a comparison job
        label = os.path.basename(path)[len("elo_"):-len(".csv")]        # the name between elo_ and .csv
        tables.append((label, path))            # one line each

    return tables                               # all of them


def training_charts(runs):
    """Charts built from the training logs: speed, losses, entropy and score against a random player."""
    specs = [                                   # (column, title, y label, smooth it?)
        ("steps_per_s", "Self-play moves per second", "moves / s", True),
        ("games_per_s", "Games finished per second", "games / s", True),
        ("policy_loss", "Policy loss", "loss", True),
        ("value_loss", "Value loss", "loss", True),
        ("entropy", "Policy entropy", "nats", True),
        ("score_vs_random", "Score against a random player", "score (1 = all wins)", False),
    ]
    charts = []                                 # one chart per column that has data

    for name, title, y_label, smoothed in specs:   # every chart
        lines = []                              # one line per run

        for label, log_path in runs:            # every run
            rows = read_csv(log_path)           # its training log
            minutes = column(rows, "seconds", 1 / 60)       # training time in minutes
            ys = column(rows, name)             # the column to draw

            if smoothed:                        # noisy per-update values
                ys = smooth(ys)                 # average them

            data = points(minutes, ys)          # the line's points

            if data:                            # the run has this column
                lines.append({"label": label, "data": data})   # add the line

        if lines:                               # at least one run has it
            # One line chart against training time, with every run's line
            charts.append({"kind": "line", "title": title, "x": "training time (minutes)",
                           "y": y_label, "lines": lines})

    return charts                               # the training charts


PROFILE_SKIP = 5      # first steps of a profile left out of the averages (one-time set-up), as in profiler.py


def profile_steps(rows):
    """One profile.csv as {step: {phase: (cpu_ms, gpu_ms or None)}} plus {step: (seconds, peak_mb or None, wall_ms)}."""
    phases = {}                                 # step -> phase -> times
    totals = {}                                 # step -> (job seconds, peak memory)

    for row in rows:                            # every row: one phase of one step
        step = int(row["step"])                 # which step
        gpu = float(row["gpu_ms"]) if row["gpu_ms"] else None   # GPU time, if it was measured

        if row["phase"] == "total":             # the step's own row
            peak = float(row["peak_mb"]) if row["peak_mb"] else None   # its memory peak, if measured
            totals[step] = (float(row["seconds"]), peak, float(row["cpu_ms"]))   # when it ended, peak, wall ms
        else:                                   # a phase of the step
            phases.setdefault(step, {})[row["phase"]] = (float(row["cpu_ms"]), gpu)   # its times

    return phases, totals                       # both, keyed by step


def stack_names(names):
    """The phases a stacked bar shows: a phase that has parts ("search.net", ...) is shown as its parts."""
    parents = {n.split(".", 1)[0] for n in names if "." in n}   # phases that have parts
    shown = []                                  # in order

    for name in names:                          # every phase, in the order first seen
        if name in parents:                     # it has parts
            continue                            # its parts stand in for it
        shown.append(name)                      # a phase without parts, or a part

    return shown                                # what to stack


def profile_charts(runs):
    """Charts from profile.csv (written with --profile): where each step's time goes, per run."""
    profiles = []                               # (label, phases by step, totals by step)

    for label, run in runs:                     # every run
        path = os.path.join(run, "profile.csv") # its profile, if it was profiled
        if os.path.exists(path):                # it was
            profiles.append((label,) + profile_steps(read_csv(path)))   # read it

    if not profiles:                            # nothing was profiled
        return []                               # no charts

    names = []                                  # every phase name, in the order first seen
    for _, phases, _ in profiles:               # every run
        for step_phases in phases.values():     # every step
            for name in step_phases:            # every phase in it
                if name not in names:           # new
                    names.append(name)          # remember it
    if "other" in names:                        # "other" always goes last
        names.remove("other")                   # out
        names.append("other")                   # and back in at the end
    shown = stack_names(names)                  # what the stacked bars show

    charts = []                                 # the profile charts
    for clock, index in (("CPU", 0), ("GPU", 1)):   # CPU clock first, then GPU timers
        series = {name: [] for name in shown}   # phase -> one average per run
        labels = []                             # one bar per run
        any_value = False                       # did this clock measure anything?

        for label, phases, _ in profiles:       # every run
            steady = [s for s in phases if s > PROFILE_SKIP] or list(phases)   # leave out the warm-up
            labels.append(label)                # the bar's name

            for name in shown:                  # every phase
                values = [phases[s][name][index] for s in steady if name in phases[s]]   # its times
                values = [v for v in values if v is not None]   # only the measured ones
                if values:                      # it ran and was measured
                    any_value = True            # this chart has something in it
                # Averaged over ALL steps, so a phase that runs every 100 steps counts as 1/100 of its time
                series[name].append(round(sum(values) / max(len(steady), 1), 3))

        if not any_value:                       # nothing measured on this clock (a CPU run has no GPU times)
            continue                            # no chart
        if clock == "CPU":                      # CPU clock: what Python waited for
            title = "Time per step by phase (ms, wall clock)"
        else:                                   # GPU timers: what the GPU worked on
            title = "GPU time per step by phase (ms, first GPU)"
        # "search.net" -> "search: net"; each phase keeps one colour in every chart; phases always at 0 left out
        stacks = [{"label": name.replace(".", ": "), "values": series[name], "color": shown.index(name)}
                  for name in shown if any(series[name])]
        # One stacked bar per run
        charts.append({"kind": "stack", "title": title, "x": "ms per step", "labels": labels, "stacks": stacks})

    if len(profiles) == 1:                      # one run: also show how the phases change during training
        label, phases, totals = profiles[0]     # its profile
        steps = sorted(s for s in phases if s in totals)   # steps with a time
        minutes = [totals[s][0] / 60 for s in steps]       # job time in minutes
        lines = []                              # one line per phase

        for name in shown:                      # every phase (a phase with parts as its parts)
            if name == "eval":                  # a rare spike that hides everything else
                continue                        # (it is in the stacked bar, averaged)
            ys = [phases[s][name][0] if name in phases[s] else None for s in steps]   # its CPU ms per step
            data = points(minutes, smooth(ys))  # smoothed against time
            if data:                            # it has points
                # One line, in the same colour as the phase's part of the stacked bar
                lines.append({"label": name.replace(".", ": "), "data": data, "color": shown.index(name)})
        charts.append({"kind": "line", "title": "Phase time during training (ms per step, smoothed)",
                       "x": "job time (minutes)", "y": "ms per step", "lines": lines})

    memory = []                                 # one line per run that measured GPU memory
    for label, _, totals in profiles:           # every run
        steps = sorted(totals)                  # in order
        data = points([totals[s][0] / 60 for s in steps], [totals[s][1] for s in steps])   # peak MB over time
        if data:                                # it ran on a GPU
            memory.append({"label": label, "data": data})   # one line
    if memory:                                  # at least one did
        charts.append({"kind": "line", "title": "Peak GPU memory per step", "x": "job time (minutes)",
                       "y": "MB", "lines": memory})

    return charts                               # the profile charts


PROFILE_PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "profile_page.html")   # its template


def profile_page_data(runs):
    """Everything the interactive profile page needs: every step of every profiled run, phase by phase."""
    out = []                                    # one entry per profiled run

    for label, run in runs:                     # every run
        path = os.path.join(run, "profile.csv") # its profile, if it was profiled
        if not os.path.exists(path):            # it was not
            continue                            # skip it
        phases, totals = profile_steps(read_csv(path))   # read it
        steps = sorted(totals)                  # every finished step, in order

        names = []                              # every phase name, in the order first seen
        for s in steps:                         # every step
            for name in phases.get(s, {}):      # every phase in it
                if name not in names:           # new
                    names.append(name)          # remember it
        if "other" in names:                    # "other" always goes last
            names.remove("other")               # out
            names.append("other")               # and back in at the end

        def times(name, index):                 # one phase's times on one clock, one per step (None = did not run)
            values = []                         # the series
            for s in steps:                     # every step
                cell = phases.get(s, {}).get(name)   # (cpu_ms, gpu_ms) or nothing
                if cell is None or cell[index] is None:   # did not run, or not measured on this clock
                    values.append(None)         # a gap
                else:                           # measured
                    values.append(round(cell[index], 3))   # in ms
            return values                       # one per step

        cpu = {name: times(name, 0) for name in names}   # CPU clock: every phase
        gpu = {}                                # GPU timers: only the phases that have them
        for name in names:                      # every phase
            series = times(name, 1)             # its GPU times
            if any(v is not None for v in series):   # measured at least once
                gpu[name] = series              # keep it

        peak = [totals[s][1] for s in steps]    # peak GPU memory per step (None on the CPU)
        out.append({"label": label, "phases": names, "step": steps,   # names, then the step numbers
                    "sec": [round(totals[s][0], 2) for s in steps],   # job time at the end of each step
                    "total": [round(totals[s][2], 3) for s in steps], # wall-clock ms of each step
                    "cpu": cpu, "gpu": gpu or None,                   # per-phase times on each clock
                    "peak": peak if any(p is not None for p in peak) else None})   # memory, if measured

    return out                                  # every profiled run


def write_profile_page(folder, runs, title):
    """Write profile.html: the interactive profile explorer. Returns True if there was a profile to show."""
    data = profile_page_data(runs)              # every profiled run
    if not data:                                # none
        return False                            # no page

    with open(PROFILE_PAGE) as fh:              # the page template
        page = fh.read()                        # as text
    payload = json.dumps({"title": title, "skip": PROFILE_SKIP, "runs": data}, separators=(",", ":"))
    payload = payload.replace("</", "<\\/")     # a run name can never close the <script> early
    page = page.replace("__TITLE__", title).replace("__DATA__", payload)   # fill it in

    out_path = os.path.join(folder, "profile.html")   # next to results.html
    with open(out_path, "w") as fh:             # write it
        fh.write(page)                          # in one go
    print(f"wrote {out_path} ({len(data)} profiled run{'s' if len(data) > 1 else ''})")   # say so
    return True                                 # there is a page to link to


def elo_charts(tables):
    """Elo above a random player, against training time and against training compute."""
    axes = [                                    # (column, scale, x label, title)
        ("seconds", 1 / 60, "training time (minutes)", "Elo against training time"),
        ("flops", 1e-15, "training compute (PFLOPs)", "Elo against training compute"),
    ]
    charts = []                                 # the two Elo charts

    for x_name, scale, x_label, title in axes:  # time, then compute
        lines = []                              # one line per table

        for label, path in tables:              # every Elo table
            rows = read_csv(path)               # one row per checkpoint
            data = points(column(rows, x_name, scale), column(rows, "elo"))   # Elo against the chosen axis
            lines.append({"label": label, "data": data})   # add the line

        if lines:                               # there is something to draw
            # One line chart with a dot per checkpoint
            charts.append({"kind": "line", "title": title, "x": x_label, "y": "Elo above random",
                           "lines": lines, "dots": True})

    return charts                               # the Elo charts


def head_to_head_chart(folder):
    """One horizontal bar per match in head_to_head.csv: A's score, with 50% marked as even."""
    path = os.path.join(folder, "head_to_head.csv")   # written by eval/head_to_head.py --csv

    if not os.path.exists(path):                # no matches recorded
        return []                               # no chart

    rows = read_csv(path)                       # one row per match
    labels = [row["label"] for row in rows]     # the match names
    scores = [float(row["score"]) * 100 for row in rows]   # A's score in percent

    # One bar chart, a bar per match
    return [{"kind": "bars", "title": "Head-to-head: A's score (%)", "x": "score (%)",
             "labels": labels, "values": scores}]


def ladder_chart(folder):
    """Edax ladder score against training time, one line per run in ladder.csv."""
    path = os.path.join(folder, "ladder.csv")   # written by eval/edax_ladder.py

    if not os.path.exists(path):                # no ladder was run
        return []                               # no chart

    by_run = {}                                 # run name -> its points

    for row in read_csv(path):                  # one row per checkpoint
        point = {"x": float(row["seconds"]) / 60, "y": float(row["ladder"])}   # minutes trained, ladder score
        by_run.setdefault(row["run"], []).append(point)   # under its run

    lines = []                                  # one line per run

    for run, data in by_run.items():            # every run
        lines.append({"label": run, "data": sorted(data, key=lambda p: p["x"])})   # points in time order

    # One line chart with a dot per checkpoint
    return [{"kind": "line", "title": "Edax ladder score", "x": "training time (minutes)",
             "y": "levels beaten", "lines": lines, "dots": True}]


# The page: colour tokens for light and dark, a grid of chart cards, and a script that draws them.
# __TITLE__ and __CHARTS__ are filled in by main().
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


# The index page: one row per run folder that has a graph page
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
    with open(page_path) as fh:                 # read the page
        text = fh.read()                        # as text

    start = text.find("const CHARTS = ")         # the data line
    end = text.find(";", start)                 # ends at the first semicolon
    charts = json.loads(text[start + len("const CHARTS = "):end])   # back into Python

    return [c["title"] for c in charts]         # the titles in page order


def write_index(runs_folder):
    """Write runs/index.html: a table of every job folder that has a results.html, grouped by kind."""
    groups = {}                                 # kind -> list of (folder name, titles)

    for name in sorted(os.listdir(runs_folder)):   # every entry of the runs folder
        page = os.path.join(runs_folder, name, "results.html")   # its graph page, if any

        if not os.path.exists(page):            # no page: nothing to list
            continue                            # skip it

        kind = name.rsplit("_", 1)[0]           # the part before the job id
        groups.setdefault(kind, []).append((name, graph_titles(page)))   # under its kind

    sections = []                               # one HTML section per kind

    for kind in sorted(groups):                 # kinds in name order
        rows = []                               # one row per folder

        for name, titles in groups[kind]:       # every folder of this kind
            link = f'<a href="{name}/results.html">{name}</a>'   # link to its page
            rows.append(f"<tr><td>{link}</td><td class=\"g\">{', '.join(titles)}</td></tr>")

        table = "<table><tr><th>Run</th><th>Graphs</th></tr>" + "".join(rows) + "</table>"   # the table
        sections.append(f"<h2>{kind} ({len(rows)})</h2>\n{table}")   # with a heading

    out_path = os.path.join(runs_folder, "index.html")   # the index lives in the runs folder

    with open(out_path, "w") as fh:             # write it
        fh.write(INDEX.replace("__GROUPS__", "\n".join(sections)))   # with the sections filled in

    print(f"wrote {out_path} ({sum(len(g) for g in groups.values())} runs)")   # say what was written


def main():
    p = argparse.ArgumentParser(description="Write a page of graphs into a run folder")   # the option reader
    p.add_argument("folder", help="a run folder (log.csv inside) or a job folder with sub-runs")   # what to draw
    p.add_argument("--title", default="", help="page title (default: the folder name)")   # optional title
    p.add_argument("--index", action="store_true", help="instead: write index.html listing every run page in the folder")
    args = p.parse_args()                       # read the options

    folder = args.folder.rstrip("/")            # without a trailing slash

    if args.index:                              # the index of all runs, not one run's graphs
        write_index(folder)                     # write it
        return                                  # done

    runs = find_runs(folder)                    # the training runs in it

    charts = []                                 # every chart the page will show
    charts += training_charts(runs)             # from the training logs
    charts += profile_charts(runs)              # from the profiles (runs trained with --profile)
    charts += elo_charts(find_elo_tables(folder, runs))   # from the Elo tables
    charts += head_to_head_chart(folder)        # from the matches
    charts += ladder_chart(folder)              # from the Edax ladder

    if not charts:                              # nothing found at all
        # Stop with a clear message
        raise SystemExit(f"nothing to draw in {folder}: no log.csv, elo.csv, head_to_head.csv or ladder.csv")

    title = args.title or os.path.basename(folder)   # the page title
    if write_profile_page(folder, runs, title): # profiled runs get the interactive explorer too...
        links = ' <a href="profile.html">Explore the profile interactively &rarr;</a>'   # ...linked from here
    else:                                       # no profile
        links = ""                              # no link
    page = PAGE.replace("__TITLE__", title).replace("__CHARTS__", json.dumps(charts))   # fill in the page
    page = page.replace("__LINKS__", links)     # and the link, if any

    out_path = os.path.join(folder, "results.html")   # next to the data it shows

    with open(out_path, "w") as fh:             # write the page
        fh.write(page)                          # in one go

    print(f"wrote {out_path} ({len(charts)} graphs)")   # say what was written


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # write the page
