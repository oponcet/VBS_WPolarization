#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Libraries I will use in test code

import uproot
import awkward as ak
import vector
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay, auc
import pickle
# import torch
# from torch.utils.data import Dataset, DataLoader, random_split
# import torch.nn as nn
# import torch.nn.functional as F
# import h5py 

vector.register_awkward()

plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12


# In[2]:

def plot_histograms(fj_list, label, quantity, bins=50, range=None):
    values = [fj[quantity] for fj in fj_list if fj[quantity] is not None]
    plt.hist(values, bins=bins, range=range, histtype='step', label=label)


def get_gen_vs_reco_wkinematics(events, w_quark_map, matched_fatjets):
    """
    Returns a dict of arrays: 'gen_mass', 'reco_mass', 'gen_pt', 'reco_pt', 'gen_eta', 'reco_eta'
    """
    genparts = ak.zip({
        "pt": events["GenPart_pt"], "eta": events["GenPart_eta"],
        "phi": events["GenPart_phi"], "mass": events["GenPart_mass"]
    }, with_name="Momentum4D")

    gen_masses, reco_masses = [], []
    gen_pts, reco_pts = [], []
    gen_etas, reco_etas = [], []

    for fj_dict in matched_fatjets:
        evt_idx = fj_dict.get("event_idx")  # we need to store event_idx when building matched_fatjets
        w_idx = fj_dict.get("w_idx")        # same for w index in match_w_to_fatjets_bdt
        
        if evt_idx is None or w_idx is None:
            continue

        quark_indices = w_quark_map.get((evt_idx, w_idx), None)
        if quark_indices is None:
            continue
        
        q1 = genparts[evt_idx][quark_indices[0]]
        q2 = genparts[evt_idx][quark_indices[1]]
        w_gen = q1 + q2

        gen_masses.append(w_gen.mass)
        gen_pts.append(w_gen.pt)
        gen_etas.append(w_gen.eta)


        reco_masses.append(fj_dict["mass"])
        reco_pts.append(fj_dict["pt"])
        reco_etas.append(fj_dict["eta"])

    return {
        "gen_mass": np.array(gen_masses), "reco_mass": np.array(reco_masses),
        "gen_pt": np.array(gen_pts), "reco_pt": np.array(reco_pts),
        "gen_eta": np.array(gen_etas), "reco_eta": np.array(reco_etas),
    }


# Load the needed branches with the relevant variables in this version.

def load_events_bdt(file_path):
    file = uproot.open(file_path)
    events = file["Events"].arrays([
        "GenPart_pdgId", "GenPart_genPartIdxMother", "GenPart_status", "GenPart_pt", "GenPart_eta", "GenPart_phi", "GenPart_mass",
        "GenJetAK8_pt", "GenJetAK8_eta", "GenJetAK8_phi", "GenJetAK8_mass",
        "FatJet_pt", "FatJet_mass", "FatJet_msoftdrop", "FatJet_eta", "FatJet_phi", "FatJet_tau1", "FatJet_tau2",
        "FatJet_n2b1", "FatJet_btagDeepB", "FatJet_genJetAK8Idx"
    ], entry_stop=None) 
    return events

# Matching Hadronic W's with the quarks doughter

def get_w_quark_pairs_bdt(events):
    pdgId = events["GenPart_pdgId"]
    mothers = events["GenPart_genPartIdxMother"]

    is_w = abs(pdgId) == 24
    is_quark = (abs(pdgId) <= 6) # Quarks u,d,s,c,b,t

    w_indices = ak.local_index(pdgId)[is_w]
    quark_indices = ak.local_index(pdgId)[is_quark]
    quark_parents = mothers[is_quark]

    w_quark_map = {} # (event_index, w_boson_index_in_event) -> [quark1_index_in_event, quark2_index_in_event]

    for evt_idx in range(len(pdgId)):
        # W's in the specific event
        event_w_indices = w_indices[evt_idx]
        # Quarks in the event
        event_quark_indices = quark_indices[evt_idx]
        event_quark_parents = quark_parents[evt_idx]
        
        for w_idx_in_event in event_w_indices:
            # Find quarks coming from W's Parent 
            daughter_quarks_indices_in_event = event_quark_indices[event_quark_parents == w_idx_in_event]
            if len(daughter_quarks_indices_in_event) == 2:
                w_quark_map[(evt_idx, w_idx_in_event)] = daughter_quarks_indices_in_event
    return w_quark_map

# Matching GenJetAK8 and FatJet with the quark pairs coming from the W decay
def match_w_to_fatjets_bdt(events, w_quark_map, signal_type):
    result = []

    genjets = ak.zip({
        "pt": events["GenJetAK8_pt"], "eta": events["GenJetAK8_eta"],
        "phi": events["GenJetAK8_phi"], "mass": events["GenJetAK8_mass"]
    }, with_name="Momentum4D")

    fatjets = ak.zip({
        "pt": events["FatJet_pt"], "eta": events["FatJet_eta"],
        "phi": events["FatJet_phi"], "mass": events["FatJet_mass"],
        "msoftdrop": events["FatJet_msoftdrop"],
        "tau1": events["FatJet_tau1"], "tau2": events["FatJet_tau2"],
        "n2b1": events["FatJet_n2b1"], "btagDeepB": events["FatJet_btagDeepB"],
        "genJetIdx": events["FatJet_genJetAK8Idx"]
    })

    genparts = ak.zip({
        "pt": events["GenPart_pt"], "eta": events["GenPart_eta"],
        "phi": events["GenPart_phi"], "mass": events["GenPart_mass"]
    }, with_name="Momentum4D")

    for (evt_idx, w_gen_idx), quark_gen_indices in w_quark_map.items():
        q1_gen_idx = quark_gen_indices[0]
        q2_gen_idx = quark_gen_indices[1]

        # Building quarks 4-vector 
        q1 = genparts[evt_idx][q1_gen_idx]
        q2 = genparts[evt_idx][q2_gen_idx]
        
        # Iteration in GenJetAK8 in the event - evt_idx
        for gj_local_idx, gj in enumerate(genjets[evt_idx]):
            if gj.deltaR(q1) < 0.8 and gj.deltaR(q2) < 0.8:
                
                # Mask for the FatJets in the actual event that is matching with gj_local_idx
                matching_fj_mask = (fatjets[evt_idx]["genJetIdx"] == gj_local_idx)
                matched_fjs_in_event = fatjets[evt_idx][matching_fj_mask]

                if len(matched_fjs_in_event) > 0:
                    fj = matched_fjs_in_event[0] 
                    tau21 = fj.tau2 / fj.tau1 if fj.tau1 > 0 else -1.0 
                    result.append({
                        "pt": fj.pt, "eta": fj.eta, "phi": fj.phi, "mass": fj.mass, "msoftdrop": fj.msoftdrop,
                        "tau1": fj.tau1, "tau2": fj.tau2, "tau21": tau21,
                        "n2b1": fj.n2b1, "btagDeepB": fj.btagDeepB,
                        "signal_type": signal_type,
                        "event_idx": evt_idx,  # new
                        "w_idx": w_gen_idx     # new
                    })
                    break 
    return result


# def save_root(df, filename):
#     with uproot.recreate(filename) as f:
#         branch_dict = {}
#         for col in df.columns:
#             if pd.api.types.is_numeric_dtype(df[col]):
#                 branch_dict[col] = df[col].fillna(-999.0).astype("float32").values
#             else:
#                 branch_dict[col] = df[col].astype(str).values
#         f["tree"] = branch_dict

def save_root(df, filename):
    """Sauvegarde df dans ROOT en conservant les listes/arrays intacts."""
    with uproot.recreate(filename) as f:
        branch_dict = {}
        for col in df.columns:
            values = df[col].values
            if isinstance(values[0], (list, np.ndarray, ak.Array)):
                # Convertir chaque élément en np.ndarray de float64
                branch_dict[col] = np.array([np.array(v) for v in values])
            elif pd.api.types.is_numeric_dtype(df[col]):
                # Laisser tel quel si scalaire
                branch_dict[col] = df[col].values
            else:
                branch_dict[col] = df[col].astype(str).values
        f["Events"] = branch_dict

# Bkg FatJets (no matched with a GenJetAK8)
def get_background_fatjets_bdt(events):
    result = []
    fatjets = ak.zip({
        "pt": events["FatJet_pt"], "eta": events["FatJet_eta"],
        "phi": events["FatJet_phi"], "mass": events["FatJet_mass"],
        "msoftdrop": events["FatJet_msoftdrop"],
        "tau1": events["FatJet_tau1"], "tau2": events["FatJet_tau2"],
        "n2b1": events["FatJet_n2b1"], "btagDeepB": events["FatJet_btagDeepB"],
        "genJetIdx": events["FatJet_genJetAK8Idx"]
    })

    for fj_evt in fatjets: 
        for fj in fj_evt:    
            if fj.genJetIdx < 0: 
                tau21 = fj.tau2 / fj.tau1 if fj.tau1 > 0 else -1.0
                result.append({
                    "pt": fj.pt, "mass": fj.mass, "msoftdrop": fj.msoftdrop,
                    "tau1": fj.tau1, "tau2": fj.tau2, "tau21": tau21,
                    "n2b1": fj.n2b1, "btagDeepB": fj.btagDeepB,
                    "signal_type": 0 
                })
    return result

# Path to root files 

# file_path_trans = "/eos/user/w/wbuitrag/Gridpacks/Local_Production/Boosted/WTWTJJ_200PT_Run3Summer23wmLHEGS/root/nanoAOD/WTWTJJ_200_Run3Summer23wmLHEGS.root"
# file_path_long = "/eos/user/w/wbuitrag/Gridpacks/Local_Production/Boosted/VBSWLWLToJets_5f_LO_FXFX_200pT_Run3Summer23wmLHEGS/root/nanoAOD/VBSWLWLToJets_5f_LO_FXFX.root"

file_path_trans = "./datasets/VBSWTWTToJets_5f_LO_FXFX_Boost_1_Run3Summer23wmLHEGS_0_nanoAOD/VBSWTWTToJets_5f_LO_FXFX_Boost_1_Run3Summer23wmLHEGS.root"
file_path_long = "./datasets/VBSWLWLToJets_5f_LO_FXFX_Boost_Run3Summer23wmLHEGS_0_nanoAOD/VBSWLWLToJets_5f_LO_FXFX_Boost_Run3Summer23wmLHEGS.root"



print("[INFO] Charging Transversal Events...")
events_trans = load_events_bdt(file_path_trans)
print(f"[INFO] Transversal events loaded: {len(events_trans)}")

print("[INFO] Charging Longitudinal Events...")
events_long = load_events_bdt(file_path_long)
print(f"[INFO] Longitudinal Events Loaded: {len(events_long)}")

print("[INFO] Searching Pair of Quarks Coming from W Decay (transversal)...")
wq_trans = get_w_quark_pairs_bdt(events_trans)
print(f"[INFO] W-quark Mapping (transversal) created with {len(wq_trans)} inputs.")

print("[INFO] Searching Pair of Quarks Coming from W Decay (longitudinal)...")
wq_long = get_w_quark_pairs_bdt(events_long)
print(f"[INFO] W-quark Mapping (longitudinales) created with {len(wq_long)} inputs.")

print("[INFO] Doing Matching of FatJets for Transversal W's (signal_type=2)...")
matched_trans = match_w_to_fatjets_bdt(events_trans, wq_trans, signal_type=2)
print(f"[INFO] W FatJets transversal found: {len(matched_trans)}")

print("[INFO] Doing Matching of FatJets for longitudinal W's (signal_type=1)...")
matched_long = match_w_to_fatjets_bdt(events_long, wq_long, signal_type=1)
print(f"[INFO] W FatJets transversal found: {len(matched_long)}")

print("[INFO] Searching 'Background' FatJets (from transversal sample)...")

background = get_background_fatjets_bdt(events_trans) 
print(f"[INFO] 'Background' FatJets found: {len(background)}")

# First, get GEN vs RECO kinematics
kin_WL = get_gen_vs_reco_wkinematics(events_long, wq_long, matched_long)
kin_WT = get_gen_vs_reco_wkinematics(events_trans, wq_trans, matched_trans)

# Create figure with 3 subplots for mass, pt, eta
# Mass
# plt.figure(figsize=(10,6))
# plot_histograms(matched_trans, "WT (Transversal)", "mass", bins=50, range=(0,200))
# plot_histograms(matched_long, "WL (Longitudinal)", "mass", bins=50, range=(0,200))
# plt.xlabel("Mass [GeV]")
# plt.ylabel("Normalized")
# plt.title("FatJet Mass Distribution")
# plt.legend()
# plt.grid(True)
# plt.savefig("fatjet_mass_hist.png")

plt.figure(figsize=(10,6))
plt.hist(kin_WL["gen_mass"], bins=100, range=(0,500),
         histtype="step", label="GEN W (WL)")
plt.hist(kin_WL["reco_mass"], bins=50, range=(0,500),
         histtype="step", label="FatJet (WL)")
plt.xlabel("Mass [GeV]")
plt.ylabel("Events")
plt.title("WL : GEN W vs FatJet mass")
plt.legend()
plt.grid(True)
plt.savefig("WL_mass_gen_vs_reco.png")

plt.figure(figsize=(10,6))
plt.hist(kin_WT["gen_mass"], bins=100, range=(0,500),
         histtype="step", label="GEN W (WT)")
plt.hist(kin_WT["reco_mass"], bins=50, range=(0,250),
         histtype="step", label="FatJet (WT)")
plt.xlabel("Mass [GeV]")
plt.ylabel("Events")
plt.title("WT : GEN W vs FatJet mass")
plt.legend()
plt.grid(True)
plt.savefig("WT_mass_gen_vs_reco.png")

# pT
# plt.figure(figsize=(10,6))
# plot_histograms(matched_trans, "WT (Transversal)", "pt", bins=50, range=(0,500))
# plot_histograms(matched_long, "WL (Longitudinal)", "pt", bins=50, range=(0,500))
# plt.xlabel("pT [GeV]")
# plt.ylabel("Normalized")
# plt.title("FatJet pT Distribution")
# plt.legend()
# plt.grid(True)
# plt.savefig("fatjet_pt_hist.png")

# # eta
# plt.figure(figsize=(10,6))
# plot_histograms(matched_trans, "WT (Transversal)", "eta", bins=50, range=(-5,5))
# plot_histograms(matched_long, "WL (Longitudinal)", "eta", bins=50, range=(-5,5))
# plt.xlabel("Eta")
# plt.ylabel("Normalized")
# plt.title("FatJet Eta Distribution")
# plt.legend()
# plt.grid(True)
# plt.savefig("fatjet_eta_hist.png")


# Combine in Pandas Dataframe

df_all_list = matched_trans + matched_long + background
if not df_all_list:
    print("[ERROR] It was not possible to generate Data for the DataFrame.")
    df_all = pd.DataFrame() 
else:
    df_all = pd.DataFrame(df_all_list)

# if df_all.empty:
#     print("[ERROR] It was not possible to find data to save in a file .root.")
# else:
#     output_root_file = "fatjet_training_dataset.root"
#     with uproot.recreate(output_root_file) as f:
#         branch_dict = {}
#         for col in df_all.columns:
            
#             if pd.api.types.is_numeric_dtype(df_all[col]):
#                 branch_dict[col] = df_all[col].fillna(-999.0).astype("float32").values 
#             else: 
#                  print(f"[WARN] The column {col} is not numerical and will be ommited.")
#                  branch_dict[col] = df_all[col].astype(str).values 
#         f["tree"] = branch_dict
#     print(f"[Success] File {output_root_file} was created with {len(df_all)} jets.")

from sklearn.model_selection import train_test_split


# Mélange complet
df_all = df_all.sample(frac=1, random_state=42).reset_index(drop=True)

# Split train / temp (train=70%, temp=30%)
df_train, df_temp = train_test_split(df_all, test_size=0.3, random_state=42)

# Split temp -> validation=50%, test=50% (chacun ~15% du total)
df_val, df_test = train_test_split(df_temp, test_size=0.5, random_state=42)


save_root(df_train, "fatjet_train.root")
save_root(df_val, "fatjet_val.root")
save_root(df_test, "fatjet_test.root")


# In[4]:


import uproot
import awkward as ak
import vector
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


def load_events_gen(file_path):
    file = uproot.open(file_path)
    events = file["Events"].arrays([
        "GenPart_pdgId", "GenPart_genPartIdxMother",
        "GenPart_pt", "GenPart_eta", "GenPart_phi", "GenPart_mass",
    ], entry_stop=None)
    return events

def get_w_decay_quark_pairs_gen(events):
    pdgId = events["GenPart_pdgId"]
    mothers = events["GenPart_genPartIdxMother"]
    
    all_quark_pairs_vectors = []

# Iteration over events

    for i in range(len(events)): 
        event_pdgId = pdgId[i]
        event_mothers = mothers[i]
        
        w_indices_in_event = ak.local_index(event_pdgId)[abs(event_pdgId) == 24]

        for w_idx in w_indices_in_event:
            daughter_indices = ak.local_index(event_pdgId)[
                (event_mothers == w_idx) & (abs(event_pdgId) <= 6) # Quarks u,d,s,c,b,t
            ]
            
            if len(daughter_indices) == 2:
                q1_data = {
                    "pt": events["GenPart_pt"][i][daughter_indices[0]],
                    "eta": events["GenPart_eta"][i][daughter_indices[0]],
                    "phi": events["GenPart_phi"][i][daughter_indices[0]],
                    "mass": events["GenPart_mass"][i][daughter_indices[0]],
                }
                q2_data = {
                    "pt": events["GenPart_pt"][i][daughter_indices[1]],
                    "eta": events["GenPart_eta"][i][daughter_indices[1]],
                    "phi": events["GenPart_phi"][i][daughter_indices[1]],
                    "mass": events["GenPart_mass"][i][daughter_indices[1]],
                }
                # Build Vectors with quarks features
                
                q1_vec = vector.obj(pt=q1_data["pt"], eta=q1_data["eta"], phi=q1_data["phi"], mass=q1_data["mass"])
                q2_vec = vector.obj(pt=q2_data["pt"], eta=q2_data["eta"], phi=q2_data["phi"], mass=q2_data["mass"])
                all_quark_pairs_vectors.append([q1_vec, q2_vec])
                
    return all_quark_pairs_vectors


def get_cos_theta_star_distribution_gen(file_path):
    print(f"[INFO] Computing cos(theta*) for: {file_path}")
    events = load_events_gen(file_path)
    quark_pairs_vectors = get_w_decay_quark_pairs_gen(events)

    cos_theta_stars = []

    if not quark_pairs_vectors:
        print(f"[WARN] No founded pairs of quarks for {file_path}")
        return np.array([])

    for q_pair in quark_pairs_vectors:
        q1 = q_pair[0]
        q2 = q_pair[1]
        w_lab = q1 + q2 # W in the lab frame

        if w_lab.mass < 1e-3 or w_lab.E <= 1e-6 : continue 

        
        beta_x = w_lab.px / w_lab.E
        beta_y = w_lab.py / w_lab.E
        beta_z = w_lab.pz / w_lab.E
        
        boost_vector_for_q1 = vector.obj(px=-beta_x, py=-beta_y, pz=-beta_z)
        
        q1_in_w_rest = q1.boost(boost_vector_for_q1)
        
        w_direction_lab_3vec = vector.obj(px=w_lab.px, py=w_lab.py, pz=w_lab.pz)

        if w_direction_lab_3vec.rho < 1e-6 : continue 
        
        
        q1_direction_w_rest_3vec = vector.obj(px=q1_in_w_rest.px, py=q1_in_w_rest.py, pz=q1_in_w_rest.pz)
        
        if q1_direction_w_rest_3vec.rho < 1e-6 : continue

        cos_theta = q1_direction_w_rest_3vec.unit().dot(w_direction_lab_3vec.unit()) 
        cos_theta_stars.append(cos_theta)
        
    print(f"[INFO] Computed {len(cos_theta_stars)} values of cos(theta*) for {file_path}")
    return np.array(cos_theta_stars)

def angular_model_gen(cos_theta, f0, f_minus, norm_factor): 
    f_plus = 1.0 - f0 - f_minus
    f0 = np.clip(f0, 0, 1)
    f_minus = np.clip(f_minus, 0, 1)
    f_plus = np.clip(f_plus, 0, 1)
    if not np.isclose(f0 + f_minus + f_plus, 1.0): 
        sum_f = f0 + f_minus + f_plus
        if sum_f > 1e-6: 
          f0 /= sum_f
          f_minus /= sum_f
          f_plus /= sum_f
        else: 
          f0,f_minus,f_plus = 1/3, 1/3, 1/3

    term_f0 = (3.0/8.0) * (1.0 - cos_theta**2) * f0
    term_f_minus = (3.0/16.0) * (1.0 - cos_theta)**2 * f_minus
    term_f_plus = (3.0/16.0) * (1.0 + cos_theta)**2 * f_plus
    
    dist = term_f0 + term_f_minus + term_f_plus
    return dist * norm_factor 


def fit_and_plot_gen(cos_theta_stars, label, ax):
    if len(cos_theta_stars) == 0:
        print(f"[WARN] No Data for cos(theta*) for plot {label}.")
        ax.text(0.5, 0.5, "No Data", horizontalalignment='center', verticalalignment='center', transform=ax.transAxes)
        ax.set_title(f"Distribution $\cos\theta^*$ ({label})")
        return

    hist_values, bin_edges = np.histogram(cos_theta_stars, bins=50, range=(-1, 1), density=True)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    
    # Fitting
    try:
    
        initial_guess = [0.3, 0.3, 1.0] 
        bounds_fit = ([0, 0, 0.1], [1, 1, 5.0]) 
        
        popt, pcov = curve_fit(angular_model_gen, bin_centers, hist_values, p0=initial_guess, bounds=bounds_fit, maxfev=10000)
        f0_fit, f_minus_fit, norm_factor_fit = popt
        f_plus_fit = 1.0 - f0_fit - f_minus_fit

        f0_fit = np.clip(f0_fit,0,1)
        f_minus_fit = np.clip(f_minus_fit,0,1)
        f_plus_fit = np.clip(f_plus_fit,0,1)


        ax.hist(cos_theta_stars, bins=50, range=(-1, 1), density=True, histtype='step', label=f"{label} Data (Gen)")
        x_fit_vals = np.linspace(-1, 1, 200)
        y_fit_vals = angular_model_gen(x_fit_vals, f0_fit, f_minus_fit, norm_factor_fit)
        ax.plot(x_fit_vals, y_fit_vals, label=f"{label} Adjust", linestyle='--')

        formula_text = (
            r"$\frac{1}{N}\frac{dN}{d\cos\theta^*} = N' \cdot \left[ \frac{3}{8}(1-\cos^2\theta^*)f_0 \right.$" + "\n" +
            r"$\left. + \frac{3}{16}(1-\cos\theta^*)^2 f_{-} + \frac{3}{16}(1+\cos\theta^*)^2 f_{+} \right]$"
        )
        fit_info_text = (
            fr"$f_0$={f0_fit:.3f}, $f_-$={f_minus_fit:.3f}, $f_+$={f_plus_fit:.3f}"
        )
        ax.text(0.05, 0.95, formula_text + "\n\n" + fit_info_text, transform=ax.transAxes,
                fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', fc='white', alpha=0.8))

    except RuntimeError as e:
        print(f"[ERROR] It was not possible to do the fitting for {label}: {e}")
        ax.hist(cos_theta_stars, bins=50, range=(-1, 1), density=True, histtype='step', label=f"{label} Data (Gen) - Without Fitting")
    except ValueError as e:
        print(f"[ERROR] Value problem for the fitting for {label} (maybe for bounds o p0): {e}")
        ax.hist(cos_theta_stars, bins=50, range=(-1, 1), density=True, histtype='step', label=f"{label} Data (Gen) - Without Fitting")


    ax.set_title(f"Distribution $\cos\theta^*$ ({label}) at Generator Lvl")
    ax.set_xlabel(r"$\cos\theta^*$")
    ax.set_ylabel("Normalized Density")
    ax.legend(fontsize=10)
    ax.grid(True)


if 'file_path_trans' not in globals() or 'file_path_long' not in globals():
    print("[ERROR] The variables 'file_path_trans' y/o 'file_path_long' are nor defined.")
    print("Please, define it with the path for the nanoAOD files for W Transversal and Longitudinal.")

else:
    cos_theta_trans_gen = get_cos_theta_star_distribution_gen(file_path_trans)
    cos_theta_long_gen = get_cos_theta_star_distribution_gen(file_path_long)

    # Crear la figura con dos subplots
    fig_gen_cosine, axes_gen_cosine = plt.subplots(1, 2, figsize=(18, 7)) 

    fit_and_plot_gen(cos_theta_trans_gen, "WT (Transversal)", axes_gen_cosine[0])
    fit_and_plot_gen(cos_theta_long_gen, "WL (Longitudinal)", axes_gen_cosine[1])

    fig_gen_cosine.suptitle("W Polarization at Generator LVL", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96]) 
    # plt.show()
    plt.savefig("cos_theta_star_distribution_gen.png")


# In[ ]:



