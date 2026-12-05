# ---------------------------------------------------------------------------
# profiler.py
#
# Shows where the time of a training run goes, phase by phase, on the CPU and on the GPU.
# Both agents use it: tdzero/train.py and alphazero/train.py turn it on with --profile.
#
#   In a training loop:
#       prof = Profiler(out_folder, device, enabled=args.profile, trace_steps=args.profile_trace)
#       while training:
#           prof.start_step()                      # one step = one update (WarpZero) or one move (AlphaZero)
#           with prof.phase("play"):               # time everything inside, under the name "play"
#               ...
#           prof.add("search.net", seconds)        # time that was measured somewhere else
#           prof.end_step()                        # write this step's times to profile.csv
#       prof.close()                               # print the summary table
#
# What gets measured, for every phase of every step:
#   cpu_ms  how long Python spent inside the phase (wall-clock time). For a phase that only QUEUES
#           work on the GPU (WarpZero's play phase, for example) this is just the launch cost.
#   gpu_ms  how long the GPU took from the start of the phase's work to its end, measured with CUDA
#           events on the stream the phase ran on (first GPU only). Two phases on different streams
#           can both count the same moment, so the GPU times can add up to more than the step.
# Plus, once per step: the whole step's wall-clock time and the peak GPU memory.
#
# Names:
#   A name with a dot ("search.net") is a PART of the phase before the dot ("search"). Parts are listed
#   under their phase in the summary and are not added to the step total a second time.
#   "other" is filled in automatically: the step's time that no phase covered (logging, bookkeeping).
#
# Extra tools:
#   trace_steps > 0  also records a full PyTorch trace (every kernel and every Python call) of that
#                    many steps after trace_after warm-up steps, saved as trace.json in the run folder.
#                    Open it at https://ui.perfetto.dev or in Chrome at chrome://tracing.
#   NVTX ranges      every phase is also marked as an NVTX range, so under Nsight Systems
#                    (nsys profile -t cuda,nvtx python ...) the timeline is labelled by phase.
#
# When it is off (the default) phase() returns a context that does nothing, so the training loop
# pays nothing for it.
# ---------------------------------------------------------------------------
import contextlib   # context managers
import csv          # writing profile.csv
import os           # file paths
import time         # the CPU clock
import warnings     # to silence one harmless PyTorch warning

import torch        # CUDA events, memory counters, the PyTorch profiler

_NOTHING = contextlib.nullcontext()   # the context handed out when profiling is off (one shared object)


class Profiler:
    """Per-phase CPU and GPU times of every training step, written to <folder>/profile.csv."""

    def __init__(self, folder, device, enabled=True, trace_steps=0, trace_after=20, skip=5):
        # Recording a trace means profiling is on as well
        self.enabled = enabled or trace_steps > 0
        self.folder = folder                                # where profile.csv (and trace.json) go
        self.device = torch.device(device)                  # the device whose GPU times are measured
        self.cuda = self.device.type == "cuda"              # GPU timers exist only on a GPU
        if self.cuda and self.device.index is None:         # plain "cuda" means the current GPU
            self.device = torch.device("cuda", torch.cuda.current_device())   # so give it its number
        self.skip = skip                                    # first steps left out of the summary (one-time set-up)
        self.step = 0                                       # steps finished so far
        self.job_start = time.perf_counter()                # when profiling started, for the time column
        self.step_start = None                              # when the current step started
        self.cpu = {}                                       # this step: phase name -> CPU seconds
        self.events = []                                    # this step: (phase name, start event, end event)
        self.order = []                                     # every phase name in the order first seen
        self.totals = {}                                    # summary: phase name -> [CPU ms, GPU ms, steps seen]
        self.step_ms = []                                   # summary: wall-clock ms of every counted step
        self.peak_mb = 0.0                                  # summary: highest GPU memory of any step
        self.tracer = None                                  # the PyTorch trace recorder, if asked for

        if not self.enabled:                                # nothing else to set up
            return                                          # phase() will hand out the empty context

        os.makedirs(folder, exist_ok=True)                  # make sure the folder exists
        self.file = open(os.path.join(folder, "profile.csv"), "w", newline="")   # one row per phase per step
        self.csv = csv.writer(self.file)                    # writes comma-separated rows
        # step number, job time in seconds, phase name, CPU ms, GPU ms (empty on the CPU), peak MB (total rows)
        self.csv.writerow(["step", "seconds", "phase", "cpu_ms", "gpu_ms", "peak_mb"])

        if trace_steps > 0:                                 # a full trace was asked for
            activities = [torch.profiler.ProfilerActivity.CPU]   # Python and CPU operations
            if self.cuda:                                   # on a GPU
                activities.append(torch.profiler.ProfilerActivity.CUDA)   # every kernel too
            trace_path = os.path.join(folder, "trace.json") # where the trace is saved
            # Skip trace_after steps, warm the recorder up for 1, then record trace_steps steps, once
            schedule = torch.profiler.schedule(wait=trace_after, warmup=1, active=trace_steps, repeat=1)
            with warnings.catch_warnings():                 # PyTorch warns that one recording cycle
                warnings.simplefilter("ignore")             # keeps only its own events: that is what we want
                self.tracer = torch.profiler.profile(
                    activities=activities,                  # what to record
                    schedule=schedule,                      # when to record it
                    on_trace_ready=lambda p: p.export_chrome_trace(trace_path),   # save it when done
                    record_shapes=False,                    # tensor shapes make the file much bigger
                    with_stack=False)                       # so do Python stacks
            self.tracer.start()                             # it starts counting steps now
            print(f"profiler: recording a trace of steps {trace_after + 2}-{trace_after + 1 + trace_steps} "
                  f"into {trace_path}")                     # say which steps will be recorded

    def phase(self, name, gpu=True, when=True):
        """Time the code inside 'with prof.phase(name):'. gpu=False skips the GPU timers
        (for phases that only wait for the GPU, which would measure nothing).
        when=False runs the block untimed (for a block that does nothing in this configuration,
        such as the multi-GPU exchanges on one GPU), so it does not show up as an empty phase."""
        if not self.enabled or not when:                    # profiling is off, or this block is not timed
            return _NOTHING                                 # an empty context: no cost at all
        return self._timed(name, gpu)                       # the real timer

    @contextlib.contextmanager
    def _timed(self, name, gpu):
        """The context behind phase(): CPU clock, CUDA events, NVTX range and trace label."""
        if name not in self.order:                          # a new phase name: remember it on the way IN,
            self.order.append(name)                         # so parts added inside it are listed after it
        # GPU timers only on the measured GPU (other GPUs of a multi-GPU run are not timed)
        timed_gpu = gpu and self.cuda and torch.cuda.current_device() == self.device.index
        if self.cuda:                                       # on a GPU
            torch.cuda.nvtx.range_push(name)                # start a labelled range for Nsight Systems
        if timed_gpu:                                       # GPU timing for this phase
            start = torch.cuda.Event(enable_timing=True)    # a timer the GPU stamps when it gets here
            start.record()                                  # queued on the current stream
        if self.tracer is not None:                         # recording a trace
            label = torch.profiler.record_function(name)    # the phase shows up as a block in the trace
        else:                                               # no trace
            label = _NOTHING                                # nothing to label
        t0 = time.perf_counter()                            # the CPU clock at the start
        try:                                                # run the code inside the 'with'
            with label:                                     # labelled in the trace, if one is recorded
                yield                                       # the phase's own code runs here
        finally:                                            # whatever happened inside
            seconds = time.perf_counter() - t0              # the CPU time it took
            self.cpu[name] = self.cpu.get(name, 0.0) + seconds   # added up if the phase runs several times
            if timed_gpu:                                   # GPU timing for this phase
                end = torch.cuda.Event(enable_timing=True)  # the end timer
                end.record()                                # queued on the same stream, after the phase's work
                self.events.append((name, start, end))      # read once the step is over
            if self.cuda:                                   # on a GPU
                torch.cuda.nvtx.range_pop()                 # close the labelled range

    def add(self, name, seconds):
        """Add time measured somewhere else (for example the network's share of a search) to a phase."""
        if not self.enabled:                                # profiling is off
            return                                          # nothing to do
        self.cpu[name] = self.cpu.get(name, 0.0) + seconds  # added to this step
        if name not in self.order:                          # a new phase name
            self.order.append(name)                         # remember it

    def start_step(self):
        """Mark the start of a step (an update, or a move step)."""
        if not self.enabled:                                # profiling is off
            return                                          # nothing to do
        self.step_start = time.perf_counter()               # the step's clock starts now
        if self.cuda:                                       # on a GPU
            torch.cuda.reset_peak_memory_stats(self.device) # measure this step's memory peak on its own

    def end_step(self):
        """Mark the end of a step: read the GPU timers and write this step's rows to profile.csv."""
        if not self.enabled or self.step_start is None:     # profiling is off, or the step never started
            return                                          # nothing to do
        wall = time.perf_counter() - self.step_start        # the whole step, in seconds
        gpu = {}                                            # phase name -> GPU seconds
        if self.events:                                     # GPU timers to read
            for name, start, end in self.events:            # every timed phase
                end.synchronize()                           # wait until the GPU reaches it (streams differ)
                # elapsed_time is in milliseconds; added up if the phase ran several times
                gpu[name] = gpu.get(name, 0.0) + start.elapsed_time(end) / 1e3
        if self.cuda:                                       # on a GPU
            peak = torch.cuda.max_memory_allocated(self.device) / 2**20   # this step's memory peak, in MB
        else:                                               # on the CPU
            peak = None                                     # not measured
        # The time no phase covered: the step minus every top-level phase (parts have a dot)
        covered = sum(s for name, s in self.cpu.items() if "." not in name)
        self.cpu["other"] = max(0.0, wall - covered)        # bookkeeping, logging, small things

        self.step += 1                                      # one more step done
        when = time.perf_counter() - self.job_start         # job time at the end of this step
        for name in self.names():                           # every phase seen so far, "other" last
            if name not in self.cpu:                        # did not run in this step
                continue                                    # no row
            cpu_ms = self.cpu[name] * 1e3                   # CPU time in ms
            if name in gpu:                                 # GPU-timed
                gpu_ms = f"{gpu[name] * 1e3:.3f}"           # GPU time in ms
            else:                                           # not GPU-timed
                gpu_ms = ""                                 # empty cell
            self.csv.writerow([self.step, f"{when:.2f}", name, f"{cpu_ms:.3f}", gpu_ms, ""])   # one row
            if self.step > self.skip:                       # past the warm-up: count it in the summary
                total = self.totals.setdefault(name, [0.0, 0.0, 0])   # this phase's running sums
                total[0] += cpu_ms                          # CPU ms
                total[1] += gpu.get(name, 0.0) * 1e3        # GPU ms
                total[2] += 1                               # steps it ran in
        if peak is not None:                                # memory was measured
            peak_text = f"{peak:.1f}"                       # as text
        else:                                               # it was not
            peak_text = ""                                  # empty cell
        self.csv.writerow([self.step, f"{when:.2f}", "total", f"{wall * 1e3:.3f}", "", peak_text])   # the step
        self.file.flush()                                   # on disk now, in case the job is killed
        if self.step > self.skip:                           # past the warm-up
            self.step_ms.append(wall * 1e3)                 # count the step's time
            self.peak_mb = max(self.peak_mb, peak or 0.0)   # and its memory

        self.cpu = {}                                       # the next step starts empty
        self.events = []                                    # with no timers
        self.step_start = None                              # and not started
        if self.tracer is not None:                         # recording a trace
            self.tracer.step()                              # tell the recorder a step has ended

    def names(self):
        """Every phase name seen so far, in the order first seen, with "other" always last."""
        return self.order + ["other"]                       # "other" is never in self.order itself

    def summary(self):
        """The summary table as text: average CPU and GPU ms per step for every phase, and its share."""
        n = len(self.step_ms)                               # steps counted
        if n == 0:                                          # too short a run
            return f"profiler: only {self.step} steps, all of them warm-up; no summary"   # say so
        step = sum(self.step_ms) / n                        # average step, in ms
        has_gpu = any(t[1] > 0 for t in self.totals.values())   # was anything GPU-timed?
        lines = [f"profile: {n} steps (first {self.skip} left out), {step:.1f} ms per step on average"]
        header = f"  {'phase':<16}{'CPU ms':>10}{'share':>8}"   # column titles
        if has_gpu:                                         # GPU columns too
            header += f"{'GPU ms':>10}{'share':>8}"         # GPU time and its share of the step
        lines.append(header)                                # the title line
        for name in self.names():                           # every phase, in order
            if name not in self.totals:                     # only seen during the warm-up
                continue                                    # skip it
            cpu, gpu, _ = self.totals[name]                 # its sums
            cpu, gpu = cpu / n, gpu / n                     # averaged over ALL steps (a rare phase counts less)
            if "." in name:                                 # a part of a phase
                label = "  " + name.split(".", 1)[1]        # indented under it
            else:                                           # a phase
                label = name                                # as it is
            line = f"  {label:<16}{cpu:>10.2f}{100 * cpu / step:>7.1f}%"   # CPU time and share
            if has_gpu and gpu > 0:                         # GPU-timed
                line += f"{gpu:>10.2f}{100 * gpu / step:>7.1f}%"   # GPU time and share
            lines.append(line)                              # one line per phase
        if has_gpu:                                         # explain the GPU column once
            busy = sum(t[1] for name, t in self.totals.items() if "." not in name) / n   # GPU phases added up
            lines.append(f"  GPU phases add up to {100 * busy / step:.0f}% of the step "
                         f"(over 100% means phases on different streams overlapped); "
                         f"peak GPU memory {self.peak_mb:.0f} MB")   # and the memory high-water mark
        return "\n".join(lines)                             # one string

    def close(self):
        """Stop the trace recorder, close profile.csv and print the summary."""
        if not self.enabled:                                # profiling is off
            return                                          # nothing to do
        if self.tracer is not None:                         # recording a trace
            self.tracer.stop()                              # finish it (saves trace.json if it got that far)
        self.file.close()                                   # finish profile.csv
        print(self.summary(), flush=True)                   # the table, into the job's output
