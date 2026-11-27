import pickle
from netpyne import specs
from netpyne.batch import Batch
from vanRossum import d as dist
from stats import networkStatsFromOpt
import json
import numpy as np
import pandas as pd
from cfgPopWei import cfg

# Paths
HOMEDIR = "/u/adam"  #'/ddn/adamjhn'
DATADIR = "/tera/adam/data"  #'/ddn/adamjhn/data

# Original PD model stats
target = pd.read_csv("PDNetStats.csv").set_index("population")
n_pops = len(target)

# Per-population target rates for normalization
target_rates = target["rates"].values
max_target_rate = max(target_rates.max(), 1.0)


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
        if len(out) > 0:
            zeroAP[pop] = False

        # Van Rossum distance
        vr_score += dist(out, exp, 2.0)

        # Ion homeostasis
        for ion in ["k", "na", "cl"]:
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

        # O2 consumption
        o2score += sd["o2_consumedo_soma"][f"cell_{gid}"][-1]

        # Voltage floor
        v_trace = sd["v_soma"][f"cell_{gid}"]
        if len(v_trace) > 0:
            v_min = min(v_trace)
            if v_min < -90:
                vscore += -(v_min + 90) / 10

    # Normalize per-cell scores
    spike_count_score /= n_cells
    vr_score /= n_cells
    rxdscore /= n_cells
    o2score /= n_cells

    # Penalty for no spikes: ensures any spiking trial scores better
    no_spike_penalty = 10.0 if len(spkid) == 0 else 0.0
    # Additional penalty of 1/8 for each quite population
    no_spike_pop_penalty = sum([x / len(zeroAP) for x in zeroAP.values()])

    total = (
        rate_score  # ~0-1: population rates
        + irregularity_score  # ~0-1: ISI irregularity
        + synchrony_score  # ~0-1: synchrony
        + spike_count_score  # ~0-1: per-cell spike count
        + vr_score  # van Rossum distance (unbounded but typically small)
        + rxdscore  # ~0-6: ion homeostasis
        + o2score  # O2 consumption
        + vscore  # voltage floor penalty
        + 10 * no_spike_penalty  # penalty for zero spikes
        + 10 * no_spike_pop_penalty
    )

    print(
        f"rate={rate_score:.3f} irr={irregularity_score:.3f} "
        f"sync={synchrony_score:.3f} spkcnt={spike_count_score:.3f} "
        f"vr={vr_score:.3f} rxd={rxdscore:.3f} atp={atp_score:.3f} "
        f"o2={o2score:.3f} v={vscore:.3f} nospk={no_spike_penalty:.0f} "
        f"total={total:.3f}"
    )
    return min(kwargs["maxFitness"], total)


def batch(phase=1, pops=None):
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
        cfg.recordCellsSpikes = [
            f"{pop}_{idx}" for pop in cfg.popOpt for idx in range(10)
        ]
        cfg.recordCells = [f"{pop}_{idx}" for pop in cfg.popOpt for idx in range(10)]
    else:
        pops = cfg.popOpt
    params = specs.ODict()
    if phase == 1:
        # Phase 1: per-population synaptic weights
        # Biophysical params fixed at single cell optimum (set in cfgSS.py)
        for pop in pops:
            params[f"excWeight_{pop}"] = [0.001, 0.5]
            params[f"inhWeightScale_{pop}"] = [1, 20]
            # param range for top 100 fits to fI curve
            params["gnabar"] = [1.3423e-02, 2.7863e-02]
            params["gkbar"] = [1.4131e-03, 1.0222e-02]
            params["ukcc2"] = [6.0787e-01, 1.2847e00]
            params["unkcc1"] = [1.8316e00, 4.7665e00]
            params["pmax"] = [1.9383e01, 7.0006e01]
            params["gpas"] = [6.4633e-08, 1.3207e-05]

        label = "phase1_v_" + "_".join(pops)
    elif phase == 2:
        # use the results from phase 1 for weights and modify other
        # params
        batchParams = json.load(open("phase2_v.json"))
        for pop in pops:
            for k, v in batchParams[pop].items():
                params[k] = v
        label = "phase2_v_" + "_".join(pops)
    else:
        batchParams = json.load(open("phase3_v.json"))
        for pop in pops:
            for k, v in batchParams[pop].items():
                params[k] = v
        label = "phase3_v_" + "_".join(pops)
    fitnessFuncArgs = {"maxFitness": 1_000_000_000_000}
    net = {}
    for i, pop in enumerate(cfg.popOpt):
        net[pop] = {"cellGids": [i for i in range(10 * i, 10 * (i + 1))]}

    fitnessFuncArgs["data"] = (
        pickle.load(open("sample_pd_scale-0.16_DC-0_TH-1_Balanced-1_dur-1.pkl", "rb")),
        net,
    )
    fitnessFuncArgs["pops"] = cfg.popOpt

    # create Batch object with parameters to modify, and specifying files to use
    b = Batch(
        params=params,
        cfg=cfg,
        netParamsFile="netParamsPopWei.py",
    )

    # Set output folder, grid method (all param combinations), and run configuration
    b.method = "optuna"
    b.runCfg = {
        "type": "mpi_direct",
        "script": "initPopWei.py",
        # options required only for hpc
        "mpiCommand": "",
        "executor": "/bin/bash",
        "nodes": 1,
        "coresPerNode": 1,
        "allocation": "default",
        "email": "adam.newton@neurosim.downstate.edu",
        "reservation": None,
        "folder": f"{HOMEDIR}/models/PDCM_NetPyNE",
        #'custom': '. "/usr/site/nrniv/local/python/anaconda3/etc/profile.d/conda.sh"\nconda activate py311'
    }
    b.batchLabel = label
    b.saveFolder = f"{DATADIR}/{b.batchLabel}"

    b.optimCfg = {
        "fitnessFunc": fitnessFunc,
        "fitnessFuncArgs": fitnessFuncArgs,
        "maxFitness": fitnessFuncArgs["maxFitness"],
        "maxiters": 500_000_000,
        "maxtime": 5 * 24 * 60 * 60,
        "maxiter_wait": 280,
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
