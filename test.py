#!/usr/bin/env python3
import uproot

filename = "../weaver-benchmark/samples/prep/top_test_0.root"
# filename = "nanoVBS_test.root"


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

# Exemple : afficher le premier événement
print("\nExample first event:")
evt = tree.arrays(library="ak", entry_start=0, entry_stop=1)
for name in evt.fields:
    print(f"  {name} = {evt[name]}")