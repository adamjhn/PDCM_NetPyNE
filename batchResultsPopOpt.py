import pandas as pd
from sqlite3 import connect
import json
import numpy as np
import sys
import pickle
from stats import networkStatsFromOpt
from vanRossum import d as dist
from cfgPopOpt import cfg

pop = sys.argv[2] if len(sys.argv) > 2 else "L2i"
phase = int(sys.argv[1]) if len(sys.argv) > 1 else 1

HOMEDIR = "/u/adam"  #'/ddn/adamjhn'
DATADIR = "/tera/adam/data"  #'/ddn/adamjhn/data

simLabel = f"phase{phase}_pump_{pop}"  # "phase1_channels" #"newPumpFit3" #"weightsRate"
savepath = f"{DATADIR}/{simLabel}"
conn = connect(f"{savepath}/{simLabel}_storage.db")
maxFitness = 1_000_000


target = pd.read_csv("PDNetStats.csv").set_index("population")
n_pops = 1
# Per-population target rates for normalization
target_rates = target["rates"].values
max_target_rate = max(target_rates.max(), 1.0)


def batch_params(pop, phase=1):
    params = dict()
    if phase == 1:
        params[f"excWeight_{pop}"] = [0.0, 0.5]
        params[f"inhWeightScale_{pop}"] = [1, 20]
        params["gnabar"] = [0.5 * 0.01385, 1.5 * 0.02500]
        params["gkbar"] = [0.5 * 0.00400, 1.5 * 0.00510]
        params["ukcc2"] = [0.5 * 0.00100, 1.5 * 0.00975]
        params["unkcc1"] = [0.5 * 2.05523, 1.5 * 5.99990]
        params["pmax"] = [0.5 * 5000.01684, 1.5 * 7866.09050]
        params["gpas"] = [0.5 * 0.00003, 1.5 * 0.00005]

    else:
        batchParams = json.load(open(f"phase{phase}_pump.json"))
        params = batchParams[pop]
    label = f"phase{phase}_pump_{pop}"
    return params, label


params, label = batch_params(pop, phase=phase)

query = """SELECT
    trials.number,
    trial_values.trial_id,
    trial_values.objective,
    trial_values.value AS trial_value"""

for k in params:
    query += f",\nMAX(CASE WHEN trial_params.param_name = '{k}' THEN trial_params.param_value END) AS {k}"

query += """\nFROM 
    trial_values
JOIN 
    trial_params ON trial_values.trial_id = trial_params.trial_id,
    trials ON trials.trial_id = trial_values.trial_id
GROUP BY 
    trial_values.trial_id, trial_values.objective, trial_values.value;
"""


df = pd.read_sql(query, conn)


def fitnessFunc(sd, **kwargs):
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
        for ion in ["k", "na", "cl", "ATP"]:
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

    return (
        rate_score,  # ~0-1: population rates
        irregularity_score,  # ~0-1: ISI irregularity
        synchrony_score,  # ~0-1: synchrony
        spike_count_score,  # ~0-1: per-cell spike count
        vr_score,  # van Rossum distance (unbounded but typically small)
        rxdscore,  # ~0-6: ion homeostasis
        o2score,  # O2 consumption
        vscore,  # voltage floor penalty
        10 * no_spike_penalty,  # penalty for zero spikes
        10 * no_spike_pop_penalty,
    )


def getVinit():
    vinit = []
    pumpScale = []
    for num in df["number"]:
        try:
            print(f"{savepath}/gen_{num}/constants.json")
            data = json.load(open(f"{savepath}/gen_{num}/constants.json", "r"))
            vinit.append(data["v_initial"])
            pumpScale.append(data["pumpScale"])
        except (FileNotFoundError, json.JSONDecodeError) as e:
            vinit.append(np.nan)
            pumpScale.append(np.nan)
            print(e)
    df["v_initial"] = vinit
    df["pumpScale"] = pumpScale


def getScores(df, pop):
    fitnessFuncArgs = {"maxFitness": 1_000_000_000_000}
    net = {}
    for i, p in enumerate([pop]):
        net[p] = {"cellGids": [i for i in range(10 * i, 10 * (i + 1))]}

    fitnessFuncArgs["data"] = (
        pickle.load(open("sample_pd_scale-0.16_DC-0_TH-1_Balanced-1_dur-1.pkl", "rb")),
        net,
    )
    fitnessFuncArgs["pops"] = [pop]

    (
        rate_score,
        irregularity_score,
        synchrony_score,
        spike_count_score,
        vr_score,
        rxdscore,
        o2score,
        vscore,
        no_spike_penalty,
        no_spike_pop_penalty,
    ) = ([], [], [], [], [], [], [], [], [], [])

    for num in df["number"]:
        try:
            print(f"{savepath}/gen_{num}/trial_{num}_data.json")
            data = json.load(open(f"{savepath}/gen_{num}/trial_{num}_data.json", "r"))
        except (FileNotFoundError, json.JSONDecodeError):
            for score in [
                rate_score,
                irregularity_score,
                synchrony_score,
                spike_count_score,
                vr_score,
                rxdscore,
                o2score,
                vscore,
                no_spike_penalty,
                no_spike_pop_penalty,
            ]:
                score.append(maxFitness)
            continue
        sd = data["simData"]
        try:
            r, ir, syn, sc, vr, rx, ox, vs, ns, nsp = fitnessFunc(sd, **fitnessFuncArgs)
            rate_score.append(r)
            irregularity_score.append(ir)
            synchrony_score.append(syn)
            spike_count_score.append(sc)
            vr_score.append(vr)
            rxdscore.append(rx)
            o2score.append(ox)
            vscore.append(vs)
            no_spike_penalty.append(ns)
            no_spike_pop_penalty.append(nsp)
        except:
            for score in [
                rate_score,
                irregularity_score,
                synchrony_score,
                spike_count_score,
                vr_score,
                rxdscore,
                o2score,
                vscore,
                no_spike_penalty,
                no_spike_pop_penalty,
            ]:
                score.append(maxFitness)
    df["rate_score"] = rate_score
    df["irregularity_score"] = irregularity_score
    df["synchrony_score"] = synchrony_score
    df["spike_count_score"] = spike_count_score
    df["vr_score"] = vr_score
    df["rxdscore"] = rxdscore
    df["o2score"] = o2score
    df["vscore"] = vscore
    df["no_spike_penalty"] = no_spike_penalty
    df["no_spike_pop_penalty"] = no_spike_pop_penalty
    return df


# filter for reasonable (spiking) results
# df = df[df['trial_value']<1].sort_values('trial_value')
# idx = df['rxdscore'].argmin()

# print cfg (and results)
# for k,v in df.iloc[idx].items():
#    print(f"cfg.{k} = {v}")

df = df.sort_values("trial_value")
getVinit()

try:
    cfgRes = json.load(open(f"phase{phase}_pump_results.json", "r"))
except:
    cfgRes = {}

for k, v in df.iloc[0].items():
    if "eight" in k:
        print(f"cfg.{k} = {v}")
        if k in params:
            cfgRes[k] = v
    else:
        print(f"cfg.{k}['{pop}'] = {v}")
        if k in params or k == "v_initial":
            value = v * df.iloc[0]["pumpScale"] if k == "pmax" else v
            if k in cfgRes:
                cfgRes[k][pop] = value
            else:
                cfgRes[k] = {pop: value}
json.dump(cfgRes, open(f"phase{phase}_pump_results.json", "w"), indent=2)
rng = {}
for p, (a, b) in params.items():
    pc = 100 * (df.iloc[0][p] - a) / (b - a)
    if pc < 10:
        rng[p] = [a / 2, None]
    elif pc > 90:
        rng[p] = [None, b * 2]
    else:
        rng[p] = [None, None]
    print(f"{p}\t{100*(df.iloc[0][p]-a)/(b-a):.1f}%")

try:
    batchRange = json.load(open(f"phase{phase+1}_pump.json"))
except:
    batchRange = {}
batchRange[pop] = {}
for k in df.columns:
    good = [x for x in df[k][0:100] if x is not None]
    if good != []:
        print(
            f"                params['{k}'] = [0.9 * {min(good):.4g}, 1.1 * {max(good):.4g}]"
        )
        if k in params:
            a, b = rng[k]
            if a is None:
                a = 0.75 * min(good)
            if b is None:
                b = 1.25 * max(good)
            batchRange[pop][k] = [a, b]
json.dump(batchRange, open(f"phase{phase+1}_pump.json", "w"), indent=2)

A = getScores(df.iloc[0:1], pop)
A.iloc[0].to_json(f"best_fit_phase{phase}_{pop}.json")


"""
A = df.iloc[0:50]
for k in A.columns:
    good = [x for x in A[k] if x is not None]
    if good != []:
        print(f"\t\tparams['{k}'] = [0.75*{min(good):.4e}, 1.25*{max(good):.4e}]")
"""
