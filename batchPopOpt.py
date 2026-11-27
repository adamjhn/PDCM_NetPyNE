import pickle
from netpyne import specs
from netpyne.batch import Batch
from vanRossum import d as dist
from stats import networkStatsFromOpt
import json
import numpy as np
from cfgPopOpt import cfg
import pandas as pd

# Paths
HOMEDIR = "/u/adam"  #'/ddn/adamjhn'
DATADIR = "/tera/adam/data"  #'/ddn/adamjhn/data

# Original PD model stats
target = pd.read_csv("PDNetStats.csv").set_index("population")
n_pops = len(target)

# Per-population target rates for normalization
target_rates = target["rates"].values
max_target_rate = max(target_rates.max(), 1.0)

# Na+ is broken out of the lumped rxdscore and scored as a robust window slope so the
# optimizer can flatten the high-firing-cell drift. 
NA_DRIFT_T0 = 500.0      # ms; measure slope over [T0, end] (skip ramp/settle transient)
NA_SLOPE_TOL = 0.2       # mM/s; "acceptable" drift -- slope/TOL is the penalty
NA_DRIFT_CAP = 5.0       # per-cell cap so one runaway cell can't swamp the score
NA_DRIFT_WEIGHT = 0.0    # DISABLED: 1.5s slope scored a transient of a slow-stable


# --- high-rate homeostasis penalty (fit gnabar for flat Na+ at synthetic hot-tail rate) ---
HR_MIN_HZ = 25.0         # high-rate cells must fire >= this (else rate-floor penalty)
HR_DRIFT_WEIGHT = 2.0    # weight on high-rate Na+ drift (primary homeostasis objective)
HR_RATE_WEIGHT = 1.0     # weight on rate-floor (keep them firing high, no cheat-by-silence)

# --- population firing-deficit penalty ---
# per-cell spike_count (|d|/target, capped) and rate_score (/n_pops=8) badly under-weight severe
# under-firing (cells fired 1 spike vs target 53 and still scored ~2). This penalizes the total
# population spike deficit directly so under-firing can't hide.
RATE_DEFICIT_WEIGHT = 5.0


def fitnessFunc(sd, **kwargs):
    """Network fitness with normalized and balanced scoring components."""
    print("calc fitness")
    data, net = kwargs["data"]
    pops = kwargs["pops"]
    # --- Population statistics ---
    stats = networkStatsFromOpt(sd, net, duration=cfg.duration)

    # Rate score: normalized so each population contributes ~0-1
    rate_score = 0
    for pop, rs in stats["rates"].items():
        rt = target.loc[pop]["rates"]
        rate_score += abs(rt - rs) / max(rt, 0.1)
    rate_score /= n_pops  # ~0-1 if rates are within a factor of 2

    # Irregularity score: CV of ISI, target ~0.8-0.9
    irregularity_score = 0
    for pop, cvs in stats["irregularity"].items():
        cvt = target.loc[pop]["irregularity"]
        if np.isnan(cvs):
            irregularity_score += 1.0
        else:
            irregularity_score += min(abs(cvs - cvt), 2.0)
    irregularity_score /= n_pops

    # Synchrony score: Fano factor of population spike counts
    synchrony_score = 0
    for pop, ss in stats["synchrony"].items():
        st = target.loc[pop]["synchrony"]
        diff = abs(st - ss)
        synchrony_score += min(diff / max(st, 0.1), 2.0) if not np.isnan(diff) else 1.0
    synchrony_score /= n_pops

    # --- Per-cell scores ---
    spkid = np.array(sd["spkid"])
    spkt = np.array(sd["spkt"]) - 2  # subtract 2ms added delay

    cell_list = [f"{pop}_{idx}" for pop in pops for idx in range(10)]
    n_cells = len(cell_list)

    vr_score, spike_count_score = 0, 0
    rxdscore, atp_score, o2score = 0, 0, 0
    tot_out, tot_exp = 0, 0   # total spikes: biophysical vs target (population firing deficit)
    na_drift_score = 0
    vscore = 0
    zeroAP = {}
    for gid, cell in enumerate(cell_list):
        pop, idx = cell.split("_")
        if pop not in zeroAP:
            zeroAP[pop] = True
        idx = int(idx)

        out = spkt[spkid == gid]
        exp = data[pop]["output"][idx]

        # Spike count difference (normalized per cell)
        n_exp = max(len(exp), 1)
        spike_count_score += abs(len(exp) - len(out)) / n_exp
        tot_out += len(out); tot_exp += len(exp)   # for the population firing-deficit penalty
        if len(out) > 0:
            zeroAP[pop] = False

        # Van Rossum distance
        vr_score += dist(out, exp, 2.0)

        # Ion and energy homeostasis: k/cl/ATP kept lumped (end-slope, fractional)
        for ion in ["k", "cl", "ATP"]:
            trace = sd[f"{ion}i_soma"][f"cell_{gid}"]
            if trace[0] != 0:
                drift = (
                    cfg.duration
                    * abs(trace[-1] - trace[-2])
                    / cfg.recordStep
                    / abs(trace[0])
                )
                # drift 0 -- no change at end of sim to 1 -- 100% change per duration
                rxdscore += min(drift, 1.0)

        # Na+ drift broken out: dominant homeostasis failure in high-firing cells.
        # Robust WINDOW slope (mM/s) over the settled window, not the noisy last step.
        na = np.asarray(sd["nai_soma"][f"cell_{gid}"])
        tt = np.arange(len(na)) * cfg.recordStep                     # ms
        w = tt >= NA_DRIFT_T0
        if w.sum() >= 2:
            na_slope = np.polyfit(tt[w] / 1000.0, na[w], 1)[0]       # mM/s over [T0,end]
            na_drift_score += min(abs(na_slope) / NA_SLOPE_TOL, NA_DRIFT_CAP)

        # O2 consumption
        o2score += sd["o2_consumedo_soma"][f"cell_{gid}"][-1]

        # Voltage floor
        v_trace = sd["v_soma"][f"cell_{gid}"]
        if len(v_trace) > 0:
            v_min = min(v_trace)
            if v_min < -90:
                vscore += -(v_min + 90) / 10

    # --- high-rate homeostasis cells: Na+ drift at ~40 Hz (the RxD hot-tail regime) ---
    nHR = getattr(cfg, "nHighRate", 0)
    n_reg = 10 * len(pops)
    hr_drift_score = 0.0; hr_rate_pen = 0.0
    for j, pop in enumerate(pops):
        for k in range(nHR):
            gid = n_reg + j * nHR + k
            na = sd.get("nai_soma", {}).get(f"cell_{gid}")
            if na is None:
                continue
            na = np.asarray(na); tt = np.arange(len(na)) * cfg.recordStep
            wmask = tt >= NA_DRIFT_T0
            if wmask.sum() >= 2:
                slope = np.polyfit(tt[wmask] / 1000.0, na[wmask], 1)[0]
                hr_drift_score += min(abs(slope) / NA_SLOPE_TOL, NA_DRIFT_CAP)
            r = 1e3 * np.count_nonzero(spkid == gid) / cfg.duration      # achieved rate (Hz)
            if r < HR_MIN_HZ:
                hr_rate_pen += (HR_MIN_HZ - r) / HR_MIN_HZ
    _hd = max(nHR * len(pops), 1)
    hr_drift_score /= _hd; hr_rate_pen /= _hd

    # Normalize per-cell scores
    spike_count_score /= n_cells
    vr_score /= n_cells
    rxdscore /= n_cells
    na_drift_score /= n_cells
    o2score /= n_cells

    # Penalty for no spikes: ensures any spiking trial scores better
    no_spike_penalty = 10.0 if len(spkid) == 0 else 0.0
    # Additional penalty of 1/8 for each quite population
    no_spike_pop_penalty = sum([x / len(zeroAP) for x in zeroAP.values()])
    # Population firing deficit: ~1.0 when cells fire far fewer (or more) spikes than target.
    rate_deficit = abs(tot_out - tot_exp) / max(tot_exp, 1)

    total = (
        rate_score  # ~0-1: population rates
        + irregularity_score  # ~0-1: ISI irregularity
        + synchrony_score  # ~0-1: synchrony
        + spike_count_score  # ~0-1: per-cell spike count
        + vr_score  # van Rossum distance (unbounded but typically small)
        + rxdscore  # ~0-3: k/cl/ATP homeostasis
        + NA_DRIFT_WEIGHT * na_drift_score  # Na+ drift at reference rates
        + HR_DRIFT_WEIGHT * hr_drift_score  # Na+ drift at synthetic ~40 Hz (hot-tail regime)
        + HR_RATE_WEIGHT * hr_rate_pen  # keep high-rate cells firing high
        + o2score  # O2 consumption
        + vscore  # voltage floor penalty
        + 10 * no_spike_penalty  # penalty for zero spikes
        + 10 * no_spike_pop_penalty
        + RATE_DEFICIT_WEIGHT * rate_deficit  # population firing deficit (catches under-firing)
    )

    print(
        f"rate={rate_score:.3f} irr={irregularity_score:.3f} "
        f"sync={synchrony_score:.3f} spkcnt={spike_count_score:.3f} "
        f"vr={vr_score:.3f} rxd={rxdscore:.3f} na={na_drift_score:.3f} "
        f"hrna={hr_drift_score:.3f} hrrate={hr_rate_pen:.3f} "
        f"o2={o2score:.3f} v={vscore:.3f} nospk={no_spike_penalty:.0f} "
        f"deficit={rate_deficit:.3f} total={total:.3f}"
    )
    return min(kwargs["maxFitness"], total)


def batch(
    phase=1,
    pops=None,
    maxiters=None,
    maxtime=None,
    saveFolder=None,
    runFolder=None,
):
    """Two-phase network optimization.

    Phase 1: Per-layer synaptic weights (biophysical params fixed from single cell).
    Phase 2: Joint refinement of weights + biophysical params.

    Usage:
        python batchOpt.py          # phase 1 (default)
        python batchOpt.py 1        # phase 1
        python batchOpt.py 2        # phase 2
    """
    if pops is not None:
        cfg.popOpt = pops
        _nhr = getattr(cfg, "nHighRate", 0)   # include high-rate homeostasis cells
        cfg.recordCellsSpikes = (
            [f"{pop}_{idx}" for pop in cfg.popOpt for idx in range(10)]
            + [f"{pop}_hr_{idx}" for pop in cfg.popOpt for idx in range(_nhr)]
        )
        cfg.recordCells = (
            [f"{pop}_{idx}" for pop in cfg.popOpt for idx in range(10)]
            + [f"{pop}_hr_{idx}" for pop in cfg.popOpt for idx in range(_nhr)]
        )
    else:
        pops = cfg.popOpt
    params = specs.ODict()
    if phase == 1:
        # Phase 1: per-population synaptic weights
        # Biophysical params fixed at single cell optimum (set in cfgSS.py)
        for pop in pops:
            params[f"excWeight_{pop}"] = [0.0, 2.0]       # raised: cells pinned at 0.20, want more drive
            params[f"inhWeightScale_{pop}"] = [0.2, 12]   # expanded (was 10)
            params['gnabar'] = [0.012, 0.30]    # expanded to original-model 0.30 (pinned at 0.12 ceiling)
            params['gkbar'] = [0.008, 0.10]     # expanded (pinned at 0.08 for L2i/L4i/L6i)
            params['ukcc2'] = [0.05, 1.0]       # expanded; KCC2 = Cl- restoration, shapes inhibition via ECl
            params['unkcc1'] = [0.02, 0.25]     # expanded but capped for Cl- feasibility (high unkcc1 = crash)
            # pmax dropped: balance-pinned -- auto-overridden to the K-balance floor
            # (~13k) at Nai=10, so fitting it is futile. Headroom belongs in the network fit.
            params['gpas'] = [0.75 * 8.4818e-10, 1.25 * 9.8940e-05]
        label = "phase1_lif_" + "_".join(pops)
    else:
        res = json.load(open(f"phase{phase}_pump.json"))
        for pop in pops:
            params = res[pop]
        label = f"phase{phase}_hot_" + "_".join(pops)
    fitnessFuncArgs = {"maxFitness": 1_000_000_000_000}
    net = {}
    for i, pop in enumerate(cfg.popOpt):
        net[pop] = {"cellGids": [i for i in range(10 * i, 10 * (i + 1))]}

    fitnessFuncArgs["data"] = (
        pickle.load(open("sample_pd_scale-0.16_DC-0_TH-1_Balanced-1_dur-5.pkl", "rb")),
        net,
    )
    fitnessFuncArgs["pops"] = cfg.popOpt

    # create Batch object with parameters to modify, and specifying files to use
    b = Batch(
        params=params,
        cfg=cfg,
        netParamsFile="netParamsPopOpt.py",
    )

    # Set output folder, grid method (all param combinations), and run configuration
    b.method = "optuna"
    b.runCfg = {
        "type": "mpi_direct",
        "script": "initPopOpt.py",
        # options required only for hpc
        "mpiCommand": "",
        "executor": "/bin/bash",
        "nodes": 1,
        "coresPerNode": 1,
        "allocation": "default",
        "email": "adam.newton@neurosim.downstate.edu",
        "reservation": None,
        "folder": runFolder if runFolder is not None else f"{HOMEDIR}/models/PDCM_NetPyNE",
        #'custom': '. "/usr/site/nrniv/local/python/anaconda3/etc/profile.d/conda.sh"\nconda activate py311'
    }
    b.batchLabel = label
    b.saveFolder = saveFolder if saveFolder is not None else f"{DATADIR}/{b.batchLabel}"

    b.optimCfg = {
        "fitnessFunc": fitnessFunc,
        "fitnessFuncArgs": fitnessFuncArgs,
        "maxFitness": fitnessFuncArgs["maxFitness"],
        "maxiters": maxiters if maxiters is not None else 1_000_000,
        "maxtime": maxtime if maxtime is not None else 12 * 60 * 60,
        "maxiter_wait": 60,
        "time_sleep": 10,
    }

    # Run batch simulations
    b.run()


# Main code
if __name__ == "__main__":
    import sys

    phase = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    if len(sys.argv) > 2:
        pops = [sys.argv[i] for i in range(2, len(sys.argv))]
    else:
        pops = None
    batch(phase=phase, pops=pops)
