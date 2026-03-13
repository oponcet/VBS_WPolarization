#!/usr/bin/env python3
import uproot
import awkward as ak
import numpy as np
import argparse

N_JETS = 8
N_CONSTITUENTS = 30
FEATURES_PER_PART = ["pt", "eta", "phi", "E"]

# ============================
# Load events from Run3 MiniAOD
# ============================
def load_events(file_path):
    f = uproot.open(file_path)
    tree = f["Events"]

    return tree.arrays([
        # Jets AK8 kinematics
        "patJets_slimmedJetsAK8__PAT./patJets_slimmedJetsAK8__PAT.obj/patJets_slimmedJetsAK8__PAT.obj.m_state.p4Polar_.fCoordinates.fPt",
        "patJets_slimmedJetsAK8__PAT./patJets_slimmedJetsAK8__PAT.obj/patJets_slimmedJetsAK8__PAT.obj.m_state.p4Polar_.fCoordinates.fEta",
        "patJets_slimmedJetsAK8__PAT./patJets_slimmedJetsAK8__PAT.obj/patJets_slimmedJetsAK8__PAT.obj.m_state.p4Polar_.fCoordinates.fPhi",
        "patJets_slimmedJetsAK8__PAT./patJets_slimmedJetsAK8__PAT.obj/patJets_slimmedJetsAK8__PAT.obj.m_state.p4Polar_.fCoordinates.fM",

        # Indices of PF candidates per AK8 jet
        "patJets_slimmedJetsAK8__PAT./patJets_slimmedJetsAK8__PAT.obj/patJets_slimmedJetsAK8__PAT.obj.pfCandidates_",

        # PF candidate arrays
        "patPackedCandidates_packedPFCandidates__PAT./patPackedCandidates_packedPFCandidates__PAT.obj/patPackedCandidates_packedPFCandidates__PAT.obj.packedPt_",
        "patPackedCandidates_packedPFCandidates__PAT./patPackedCandidates_packedPFCandidates__PAT.obj/patPackedCandidates_packedPFCandidates__PAT.obj.packedEta_",
        "patPackedCandidates_packedPFCandidates__PAT./patPackedCandidates_packedPFCandidates__PAT.obj/patPackedCandidates_packedPFCandidates__PAT.obj.packedPhi_",
        "patPackedCandidates_packedPFCandidates__PAT./patPackedCandidates_packedPFCandidates__PAT.obj/patPackedCandidates_packedPFCandidates__PAT.obj.packedM_"
    ], library="ak")

# ============================
# Process events for ML
# ============================
def process_events(events, label):
    res_2d = []
    res_1d = []

    pt_key  = "patJets_slimmedJetsAK8__PAT./patJets_slimmedJetsAK8__PAT.obj/patJets_slimmedJetsAK8__PAT.obj.m_state.p4Polar_.fCoordinates.fPt"
    eta_key = "patJets_slimmedJetsAK8__PAT./patJets_slimmedJetsAK8__PAT.obj/patJets_slimmedJetsAK8__PAT.obj.m_state.p4Polar_.fCoordinates.fEta"
    phi_key = "patJets_slimmedJetsAK8__PAT./patJets_slimmedJetsAK8__PAT.obj/patJets_slimmedJetsAK8__PAT.obj.m_state.p4Polar_.fCoordinates.fPhi"
    m_key   = "patJets_slimmedJetsAK8__PAT./patJets_slimmedJetsAK8__PAT.obj/patJets_slimmedJetsAK8__PAT.obj.m_state.p4Polar_.fCoordinates.fM"
    pf_idx  = "patJets_slimmedJetsAK8__PAT./patJets_slimmedJetsAK8__PAT.obj/patJets_slimmedJetsAK8__PAT.obj.pfCandidates_"

    pf_pt  = "patPackedCandidates_packedPFCandidates__PAT./patPackedCandidates_packedPFCandidates__PAT.obj/patPackedCandidates_packedPFCandidates__PAT.obj.packedPt_"
    pf_eta = "patPackedCandidates_packedPFCandidates__PAT./patPackedCandidates_packedPFCandidates__PAT.obj/patPackedCandidates_packedPFCandidates__PAT.obj.packedEta_"
    pf_phi = "patPackedCandidates_packedPFCandidates__PAT./patPackedCandidates_packedPFCandidates__PAT.obj/patPackedCandidates_packedPFCandidates__PAT.obj.packedPhi_"
    pf_E   = "patPackedCandidates_packedPFCandidates__PAT./patPackedCandidates_packedPFCandidates__PAT.obj/patPackedCandidates_packedPFCandidates__PAT.obj.packedM_"

    n_events = len(events[pt_key])
    print(f"[INFO] Processing {n_events} events")

    for iev in range(n_events):
        parts = {f: [] for f in FEATURES_PER_PART}

        # Loop over first N_JETS AK8 jets
        n_jets = min(len(events[pt_key][iev]), N_JETS)
        for j in range(n_jets):
            # get PF candidate indices (jagged)
            idxs = events[pf_idx][iev][j][:N_CONSTITUENTS]

            # retrieve PF kinematics
            pts  = events[pf_pt][iev][idxs]
            etas = events[pf_eta][iev][idxs]
            phis = events[pf_phi][iev][idxs]
            Es   = events[pf_E][iev][idxs]

            parts["pt"].extend(pts)
            parts["eta"].extend(etas)
            parts["phi"].extend(phis)
            parts["E"].extend(Es)

        res_2d.append(parts)
        res_1d.append({
            "nPart": len(parts["pt"]),
            "label": label
        })

    return res_2d, res_1d

# ============================
# Save to ROOT
# ============================
def save_root(filename, res_2d, res_1d):
    with uproot.recreate(filename) as f:
        ak2d = ak.from_iter(res_2d)
        ak1d = ak.from_iter(res_1d)
        f["Events"] = {
            **{f"Part_{k}": ak2d[k] for k in ak.fields(ak2d)},
            **{k: ak1d[k] for k in ak.fields(ak1d)}
        }
    print(f"[INFO] Saved {filename} ({len(res_1d)} events)")

# ============================
# Main
# ============================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_prefix", default="miniAOD_jets")
    args = parser.parse_args()

    input_files = [
        ("./datasets/MiniAOD/VBSWTWTToJets_5f_LO_FXFX_Boost_1_Run3Summer23wmLHEGS_0_miniAOD.root", 0),
        ("./datasets/MiniAOD/VBSWLWLToJets_5f_LO_FXFX_Boost_Run3Summer23wmLHEGS_0_miniAOD.root", 1)
    ]

    all2d, all1d = [], []

    for fname, label in input_files:
        events = load_events(fname)
        res2d, res1d = process_events(events, label)
        all2d.extend(res2d)
        all1d.extend(res1d)

    # shuffle
    idx = np.random.RandomState(42).permutation(len(all1d))
    all2d = [all2d[i] for i in idx]
    all1d = [all1d[i] for i in idx]

    # split 70/15/15
    n = len(all1d)
    train_i = idx[:int(0.7*n)]
    val_i   = idx[int(0.7*n):int(0.85*n)]
    test_i  = idx[int(0.85*n):]

    save_root(f"{args.output_prefix}_train.root", [all2d[i] for i in train_i], [all1d[i] for i in train_i])
    save_root(f"{args.output_prefix}_val.root",   [all2d[i] for i in val_i],   [all1d[i] for i in val_i])
    save_root(f"{args.output_prefix}_test.root",  [all2d[i] for i in test_i],  [all1d[i] for i in test_i])

if __name__ == "__main__":
    main()