#!/usr/bin/env python3
import uproot
import awkward as ak
import numpy as np
import argparse
from sklearn.model_selection import train_test_split
import os

N_JETS = 2
N_LEPT = 1
FEATURES_PER_PART = ["pt", "eta", "phi", "mass"]

def load_events(file_path):
    f = uproot.open(file_path)
    return f["Events"].arrays([
        "FatJet_pt", "FatJet_eta", "FatJet_phi", "FatJet_mass",
        "Muon_pt", "Muon_eta", "Muon_phi",
        "Electron_pt", "Electron_eta", "Electron_phi",
        "MET_pt", "MET_phi"
    ], library="ak")

def process_events(events, label):
    res_2d = []
    res_1d = []

    n_events = len(events.FatJet_pt)
    print(f"[INFO] Processing {n_events} events")

    for iev in range(n_events):
        parts = {"pt":[], "eta":[], "phi":[], "mass":[]}

        # Jets
        for j in range(min(len(events.FatJet_pt[iev]), N_JETS)):
            parts["pt"].append(events.FatJet_pt[iev][j])
            parts["eta"].append(events.FatJet_eta[iev][j])
            parts["phi"].append(events.FatJet_phi[iev][j])
            parts["mass"].append(events.FatJet_mass[iev][j])

        # Lepton
        if len(events.Muon_pt[iev])>0:
            parts["pt"].append(events.Muon_pt[iev][0])
            parts["eta"].append(events.Muon_eta[iev][0])
            parts["phi"].append(events.Muon_phi[iev][0])
            parts["mass"].append(0.105)  # muon mass
        elif len(events.Electron_pt[iev])>0:
            parts["pt"].append(events.Electron_pt[iev][0])
            parts["eta"].append(events.Electron_eta[iev][0])
            parts["phi"].append(events.Electron_phi[iev][0])
            parts["mass"].append(0.000511) # electron mass

        # MET as “massless particle”
        parts["pt"].append(events.MET_pt[iev])
        parts["eta"].append(0.0)
        parts["phi"].append(events.MET_phi[iev])
        parts["mass"].append(0.0)

        res_2d.append(parts)
        res_1d.append({
            "nPart": len(parts["pt"]),
            "idx"
            "Wpolarization": label
        })

    return res_2d, res_1d

def save_root(filename, res_2d, res_1d):
    with uproot.recreate(filename) as f:
        ak_array2d = ak.from_iter(res_2d)
        ak_array1d = ak.from_iter(res_1d)
        f["Events"] = {
            **{f"Part_{k}": ak_array2d[k] for k in ak.fields(ak_array2d)},
            **{k: ak_array1d[k] for k in ak.fields(ak_array1d)}
        }
    print(f"[INFO] Saved {filename} ({len(res_1d)} events)")

# --------------------------
# Main
# --------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_prefix", default="nanoVBS")
    args = parser.parse_args()

    input_trans = "./datasets/VBSWTWTToJets_5f_LO_FXFX_Boost_1_Run3Summer23wmLHEGS_0_nanoAOD/VBSWTWTToJets_5f_LO_FXFX_Boost_1_Run3Summer23wmLHEGS.root"
    input_long  = "./datasets/VBSWLWLToJets_5f_LO_FXFX_Boost_Run3Summer23wmLHEGS_0_nanoAOD/VBSWLWLToJets_5f_LO_FXFX_Boost_Run3Summer23wmLHEGS.root"

    events_trans = load_events(input_trans)
    events_long  = load_events(input_long)

    # label = 1 pour W transverse (Wt)
    res2d_t, res1d_t = process_events(events_trans, label=1)

    # label = 0 pour W longitudinal (WL)
    res2d_l, res1d_l = process_events(events_long, label=0)

    # Merge
    res_2d = res2d_t + res2d_l
    res_1d = res1d_t + res1d_l

    # Shuffle
    indices = np.random.RandomState(42).permutation(len(res_1d))
    res_2d = [res_2d[i] for i in indices]
    res_1d = [res_1d[i] for i in indices]

    # Split 70/15/15
    n = len(res_1d)
    train_idx = indices[:int(0.7*n)]
    val_idx   = indices[int(0.7*n):int(0.85*n)]
    test_idx  = indices[int(0.85*n):]

    save_root(f"{args.output_prefix}_train.root", [res_2d[i] for i in train_idx], [res_1d[i] for i in train_idx])
    save_root(f"{args.output_prefix}_val.root",   [res_2d[i] for i in val_idx],   [res_1d[i] for i in val_idx])
    save_root(f"{args.output_prefix}_test.root",  [res_2d[i] for i in test_idx],  [res_1d[i] for i in test_idx])

if __name__ == "__main__":
    main()