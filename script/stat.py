#!/usr/bin/env python3
"""
Collect required gem5 metrics for EACH stats file found recursively.

Metrics:
- IPC
- L1D/L1I/L2 hit rates & MPKI
- AMAT for L1D/L1I/L2
- Branch misprediction rate
- Memory-dependence speculation (success/failure or proxy)
- Pipeline flushes
- Effective stall cycles (proxy)
- Energy proxies (L1/L2/DRAM counts + weighted proxy)
- DRAM true energy (sum of ranks' totalEnergy), no *_pJ columns in output
"""

import argparse, os, math, pandas as pd
from typing import Dict, Iterable, List

# ---- Tunables ----
CPU_CYCLES_PER_TICK = 1.0
HIT_COST_CYCLES     = 1.0
ENERGY_WEIGHTS      = {"L1": 1.0, "L2": 10.0, "DRAM": 200.0}

# ---- Helpers ----
def find_stat_files(roots: Iterable[str]) -> List[str]:
    out = []
    for root in roots:
        for dp, _, fns in os.walk(root):
            for fn in fns:
                if fn.endswith(".txt") and "stats" in fn:
                    out.append(os.path.join(dp, fn))
    return out

def read_stats(path: str) -> Dict[str, float]:
    d: Dict[str, float] = {}
    with open(path, "r", errors="ignore") as f:
        for line in f:
            s = line.split("#", 1)[0].strip()
            if not s: continue
            parts = s.split()
            if len(parts) < 2: continue
            key, val = parts[0], parts[1]
            try:
                d[key] = float(val)
            except:
                pass
    return d

def first(stats: Dict[str, float], keys: Iterable[str]) -> float:
    for k in keys:
        v = stats.get(k, float("nan"))
        if not math.isnan(v): return v
    return float("nan")

def rate(n, d): return (n / d) if d and not math.isnan(n) else float("nan")
def mpki(m, insts): return (m * 1000.0 / insts) if insts and not math.isnan(m) else float("nan")

def cache_bundle(stats, prefixes):
    for base in prefixes:
        hits = first(stats, [f"{base}.overallHits::total", f"{base}.demandHits::total"])
        miss = first(stats, [f"{base}.overallMisses::total", f"{base}.demandMisses::total"])
        acc  = first(stats, [f"{base}.overallAccesses::total", f"{base}.demandAccesses::total"])
        amlt = first(stats, [f"{base}.overallAvgMissLatency::total", f"{base}.demandAvgMissLatency::total"])
        if not (math.isnan(acc) and math.isnan(hits) and math.isnan(miss)):
            return hits, miss, acc, amlt
    return float("nan"), float("nan"), float("nan"), float("nan")

def amat_proxy(hits, misses, accesses, avg_miss_lat_ticks):
    if not accesses or math.isnan(avg_miss_lat_ticks): return float("nan")
    avg_miss_lat_cycles = avg_miss_lat_ticks / CPU_CYCLES_PER_TICK
    return (hits * HIT_COST_CYCLES + misses * avg_miss_lat_cycles) / accesses

def compute_memdep_proxies(stats: Dict[str, float]) -> Dict[str, float]:
    ins_ld = sum(v for k, v in stats.items() if "MemDepUnit__" in k and k.endswith(".insertedLoads"))
    ins_st = sum(v for k, v in stats.items() if "MemDepUnit__" in k and k.endswith(".insertedStores"))
    con_ld = sum(v for k, v in stats.items() if "MemDepUnit__" in k and k.endswith(".conflictingLoads"))
    con_st = sum(v for k, v in stats.items() if "MemDepUnit__" in k and k.endswith(".conflictingStores"))
    inserted, conflicts = ins_ld + ins_st, con_ld + con_st
    return {
        "memdep_success": inserted - conflicts if inserted else float("nan"),
        "memdep_fail": conflicts if inserted else float("nan"),
    }

def compute_metrics(stats: Dict[str, float]) -> Dict[str, float]:
    out = {}
    simInsts  = stats.get("simInsts", float("nan"))
    simTicks  = stats.get("simTicks", float("nan"))
    numCycles = first(stats, ["system.cpu.numCycles", "board.processor.cores.core.numCycles"])
    IPC = simInsts / numCycles if numCycles else (simInsts / (simTicks / CPU_CYCLES_PER_TICK) if simTicks else float("nan"))
    out["IPC"] = IPC

    # Cache groups (Classic + Board prefixes)
    L1D = ["system.l1d", "board.cache_hierarchy.l1dcaches"]
    L1I = ["system.l1i", "board.cache_hierarchy.l1icaches"]
    L2  = ["system.l2",  "board.cache_hierarchy.l2cache"]

    l1d_h, l1d_m, l1d_a, l1d_ml = cache_bundle(stats, L1D)
    l1i_h, l1i_m, l1i_a, l1i_ml = cache_bundle(stats, L1I)
    l2_h,  l2_m,  l2_a,  l2_ml  = cache_bundle(stats, L2)

    out.update({
        "L1D_hit_rate": rate(l1d_h, l1d_a),
        "L1I_hit_rate": rate(l1i_h, l1i_a),
        "L2_hit_rate":  rate(l2_h,  l2_a),
        "L1D_MPKI": mpki(l1d_m, simInsts),
        "L1I_MPKI": mpki(l1i_m, simInsts),
        "L2_MPKI":  mpki(l2_m,  simInsts),
        "L1D_AMAT": amat_proxy(l1d_h, l1d_m, l1d_a, l1d_ml),
        "L1I_AMAT": amat_proxy(l1i_h, l1i_m, l1i_a, l1i_ml),
        "L2_AMAT":  amat_proxy(l2_h,  l2_m,  l2_a,  l2_ml),
    })

    # Branch misprediction rate
    lookups = first(stats, ["system.cpu.branchPred.lookups", "board.processor.cores.core.branchPred.lookups"])
    mispred = first(stats, ["system.cpu.branchPred.condIncorrect", "board.processor.cores.core.branchPred.condIncorrect"])
    out["branch_mispred_rate"] = rate(mispred, lookups)

    # MemDep proxies
    out.update(compute_memdep_proxies(stats))

    # Pipeline flushes
    out["pipeline_flushes"] = first(stats, [
        "board.processor.cores.core.commit.commitSquashedInsts",
        "system.cpu.commitSquashedInsts",
        "board.processor.cores.core.commitSquashedInsts",
    ])

    # Stall cycles (proxy)
    l1d_lat = first(stats, [p + ".demandMshrMissLatency::total" for p in L1D])
    l1i_lat = first(stats, [p + ".demandMshrMissLatency::total" for p in L1I])
    l2_lat  = first(stats, [p + ".demandMshrMissLatency::total" for p in L2])
    total_lat = sum(x for x in (l1d_lat, l1i_lat, l2_lat) if not math.isnan(x))
    out["stall_cycles_proxy"] = total_lat / CPU_CYCLES_PER_TICK if total_lat else float("nan")
    out["stall_frac_of_simTicks"] = (total_lat / simTicks) if simTicks and total_lat else float("nan")

    # ----------------- Energy (proxies + true DRAM) -----------------
    # Proxies from access counts (always available)
    l1d_acc = first(stats, [p + ".overallAccesses::total" for p in L1D])
    l1i_acc = first(stats, [p + ".overallAccesses::total" for p in L1I])
    l2_acc  = first(stats, [p + ".overallAccesses::total" for p in L2])

    l1d_cnt = 0 if math.isnan(l1d_acc) else l1d_acc
    l1i_cnt = 0 if math.isnan(l1i_acc) else l1i_acc
    l2_cnt  = 0 if math.isnan(l2_acc)  else l2_acc

    # DRAM proxy from older req counters if present; else 0
    dram_r = first(stats, ["system.mem_ctrl.readReqs",  "board.memories.dram0.readReqs"])
    dram_w = first(stats, ["system.mem_ctrl.writeReqs", "board.memories.dram0.writeReqs"])
    dram_cnt = (0 if math.isnan(dram_r) else dram_r) + (0 if math.isnan(dram_w) else dram_w)

    out["energy_L1D_proxy"] = l1d_cnt
    out["energy_L1I_proxy"] = l1i_cnt
    out["energy_L1_proxy"]  = l1d_cnt + l1i_cnt
    out["energy_L2_proxy"]  = l2_cnt
    out["energy_DRAM_proxy"]= dram_cnt

    out["energy_weighted_proxy"] = (
        ENERGY_WEIGHTS["L1"]  * out["energy_L1_proxy"] +
        ENERGY_WEIGHTS["L2"]  * out["energy_L2_proxy"] +
        ENERGY_WEIGHTS["DRAM"]* out["energy_DRAM_proxy"]
    )

    # True DRAM energy (no *_pJ column): sum per-rank totalEnergy
    # Example keys in your file:
    #   board.memory.mem_ctrl.dram.rank0.totalEnergy
    #   board.memory.mem_ctrl.dram.rank1.totalEnergy
    dram_energy_sum = sum(
        v for k, v in stats.items()
        if k.startswith("board.memory.mem_ctrl.dram.rank") and k.endswith(".totalEnergy")
    )
    if not dram_energy_sum or math.isnan(dram_energy_sum):
        # Fallback in case a single aggregated key is present in other configs
        dram_energy_sum = first(stats, [
            "board.memory.dram.energy",                 # rare aggregate
            "system.mem_ctrl.dram.energy"               # legacy variants (if any)
        ])
    out["energy_DRAM"] = dram_energy_sum  # true DRAM energy (same units as stats; typically pJ)

    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = find_stat_files(args.roots)
    rows = []
    for f in files:
        s = read_stats(f)
        m = compute_metrics(s)
        m["file"] = os.path.basename(f)
        rows.append(m)

    df = pd.DataFrame(rows)
    # Optional: set a consistent column order (keeps anything missing gracefully)
    preferred_cols = [
        "file",
        "IPC",
        "L1D_hit_rate","L1I_hit_rate","L2_hit_rate",
        "L1D_MPKI","L1I_MPKI","L2_MPKI",
        "L1D_AMAT","L1I_AMAT","L2_AMAT",
        "branch_mispred_rate",
        "memdep_success","memdep_fail",
        "pipeline_flushes",
        "stall_cycles_proxy","stall_frac_of_simTicks",
        "energy_L1D_proxy","energy_L1I_proxy","energy_L1_proxy",
        "energy_L2_proxy","energy_DRAM_proxy","energy_weighted_proxy",
        "energy_DRAM"  # TRUE DRAM energy (sum of ranks), no *_pJ columns
    ]
    cols = [c for c in preferred_cols if c in df.columns] + [c for c in df.columns if c not in preferred_cols]
    df = df[cols]

    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")

if __name__ == "__main__":
    main()
