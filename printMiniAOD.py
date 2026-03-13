#!/usr/bin/env python3
import uproot
import awkward as ak

# Remplace par ton MiniAOD
filename = "./datasets/MiniAOD/VBSWLWLToJets_5f_LO_FXFX_Boost_Run3Summer23wmLHEGS_0_miniAOD.root"

# Ouvrir le fichier
f = uproot.open(filename)

# Lister les TTrees
print("TTrees in file:")
for key in f.keys():
    print(" ", key)

# Accéder au TTree Events
tree = f["Events"]

print(f"\nBranches in TTree 'Events':")
for name in tree.keys():
    branch = tree[name]
    print(f"  {name} : {branch.interpretation}")

# # Exemple : afficher le premier événement
# print("\nExample first event:")
# evt = tree.arrays(library="ak", entry_start=0, entry_stop=1)

# for name in evt.fields:
#     val = evt[name][0]  # accéder au premier événement
#     # Si jagged array → afficher longueur et premiers éléments
#     if isinstance(val, ak.Array) and ak.ndim(val) > 0:
#         print(f"  {name} (len={len(val[0])}) = {val[0]}")
#     else:
#         print(f"  {name} = {val}")