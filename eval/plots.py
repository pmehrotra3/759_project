# ---------------------------------------------------------------------------
# plots.py
#
# Turns the logs of training runs into the plots the proposal promises:
#   1. throughput over time    : moves per second during training
#   2. learning per unit time  : Elo against wall-clock training time
#   3. learning per unit compute: Elo against FLOPs spent on training
#   4. speed-up switches        : moves per second for each switch (bar chart)
#
#   Run from the project root after pulling results from Euler, for example:
#       python eval/plots.py results/tdzero_125132 --label WarpZero \
#           --speedups results/speedups_125176.out --out results/plots
#
# Several runs can be given (for example WarpZero and, later, AlphaZero); each
# one becomes its own line, so the agents can be compared on the same axes.
# A run folder needs log.csv (from tdzero/train.py) and, for the Elo plots,
# elo.csv (from eval/rate_checkpoints.py).
# ---------------------------------------------------------------------------
import argparse   # command-line options
import csv        # reading the logs
import os         # file paths
import re         # picking numbers out of the speed-up job's output

import matplotlib                 # the plotting library
matplotlib.use("Agg")             # draw into files, no window needed (works on a cluster too)
import matplotlib.pyplot as plt   # the plotting functions


def read_csv(path):
    """Read a CSV file into a list of dicts, one per row."""
    with open(path, newline="") as fh:            # open the file
        return list(csv.DictReader(fh))           # every row as {column name: text}


def smooth(values, window=20):
    """Moving average, so that noisy per-update speeds become a readable line."""
    out = []                                      # the smoothed values
    for i in range(len(values)):                  # one output per input
        chunk = values[max(0, i - window + 1):i + 1]   # the last 'window' values up to this one
        out.append(sum(chunk) / len(chunk))       # their average
    return out                                    # same length as the input


def read_speedups(path):
    """Pick '<label>: average speed: N moves/s' lines out of a run_speedups.sh output file."""
    pattern = re.compile(r"^(\w+): average speed: (\d+) moves/s")   # the line the job prints for each run
    found = {}                                    # label -> moves per second
    with open(path) as fh:                        # open the job output
        for line in fh:                           # line by line
            m = pattern.match(line)               # is it a summary line?
            if m:                                 # yes
                found[m.group(1)] = int(m.group(2))   # remember the speed
    return found                                  # all the runs found


def main():
    p = argparse.ArgumentParser(description="Make the WarpZero plots")                 # the option reader
    p.add_argument("runs", nargs="+", help="training run folders (with log.csv, and elo.csv for Elo plots)")   # what to plot
    p.add_argument("--label", action="append", default=[], help="name for each run, in the same order")       # legend names
    p.add_argument("--speedups", default="", help="output file of tdzero/run_speedups.sh, for the bar chart")  # optional
    p.add_argument("--out", default="results/plots", help="folder for the PNG files")  # where the plots go
    args = p.parse_args()                                                            # read the options
    os.makedirs(args.out, exist_ok=True)                                             # make sure the folder exists
    labels = args.label + [os.path.basename(r.rstrip("/")) for r in args.runs[len(args.label):]]   # a name for every run

    # ---- 1. throughput over time ----
    plt.figure(figsize=(7, 4))                                                       # a new, empty figure
    for run, label in zip(args.runs, labels):                                        # one line per run
        log = read_csv(os.path.join(run, "log.csv"))                                 # the per-update log
        seconds = [float(r["seconds"]) for r in log]                                 # training time at each update
        speed = smooth([float(r["steps_per_s"]) for r in log])                       # moves per second, smoothed
        plt.plot(seconds, speed, label=label)                                        # draw it
    plt.xlabel("training time (s)")                                                  # x axis
    plt.ylabel("self-play moves per second")                                         # y axis
    plt.title("GPU throughput during training")                                      # title
    plt.ylim(bottom=0)                                                               # start the y axis at 0, so bars of speed are honest
    plt.grid(alpha=0.3)                                                              # light grid lines
    plt.legend()                                                                     # which line is which
    plt.tight_layout()                                                               # no clipped labels
    plt.savefig(os.path.join(args.out, "throughput.png"), dpi=150)                   # write the file
    plt.close()                                                                      # free the memory

    # ---- 2 and 3. Elo against time and against compute ----
    for x_col, x_label, scale, name in (("seconds", "training time (s)", 1.0, "elo_vs_time.png"),   # learning per unit time
                                        ("flops", "training compute (PFLOPs)", 1e-15, "elo_vs_flops.png")):   # learning per unit compute
        plt.figure(figsize=(7, 4))                                                   # a new, empty figure
        drawn = 0                                                                    # how many runs had an Elo table
        for run, label in zip(args.runs, labels):                                    # one line per run
            path = os.path.join(run, "elo.csv")                                      # the Elo table of this run
            if not os.path.exists(path):                                             # not rated yet
                print(f"skipping {label} in {name}: no elo.csv (run eval/rate_checkpoints.py)")   # say why it is missing
                continue                                                             # next run
            rows = read_csv(path)                                                    # one row per checkpoint, plus random at 0
            xs = [float(r[x_col]) * scale for r in rows]                             # time or compute
            ys = [float(r["elo"]) for r in rows]                                     # Elo above random
            plt.plot(xs, ys, marker="o", label=label)                                # draw it, with a dot per checkpoint
            drawn += 1                                                               # one more run on this plot
        plt.xlabel(x_label)                                                          # x axis
        plt.ylabel("Elo above a random player")                                      # y axis
        plt.title("Learning per unit of " + ("time" if x_col == "seconds" else "compute"))   # title
        plt.grid(alpha=0.3)                                                          # light grid lines
        if drawn:                                                                    # only when there is something to name
            plt.legend()                                                             # which line is which
        plt.tight_layout()                                                           # no clipped labels
        plt.savefig(os.path.join(args.out, name), dpi=150)                           # write the file
        plt.close()                                                                  # free the memory

    # ---- 4. the speed-up switches ----
    if args.speedups:                                                                # only if the job output was given
        speeds = read_speedups(args.speedups)                                        # label -> moves per second
        if speeds:                                                                   # found at least one run
            base = speeds.get("baseline", next(iter(speeds.values())))               # the reference speed
            names = list(speeds)                                                     # the runs, in the order the job ran them
            values = [speeds[n] for n in names]                                      # their speeds
            plt.figure(figsize=(8, 4))                                               # a new, empty figure
            bars = plt.bar(range(len(names)), values, color="#4a7bb7")               # one bar per run
            for bar, v in zip(bars, values):                                         # label every bar...
                plt.text(bar.get_x() + bar.get_width() / 2, v, f"{v / base:.2f}x",   # ...with its speed-up over the baseline
                         ha="center", va="bottom", fontsize=8)                       # centred just above the bar
            plt.xticks(range(len(names)), [n.replace("_", "\n") for n in names], fontsize=8)   # run names under the bars
            plt.ylabel("self-play moves per second")                                 # y axis
            plt.title("Training throughput with each speed-up switch")              # title
            plt.tight_layout()                                                       # no clipped labels
            plt.savefig(os.path.join(args.out, "speedups.png"), dpi=150)             # write the file
            plt.close()                                                              # free the memory
    print(f"plots written to {args.out}/")                                           # say where they are


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # make the plots
