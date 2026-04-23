from rdkit import Chem
from rdkit.Chem import rdFMCS
from rdkit.Chem import Draw
from rdkit.Chem import rdMolDescriptors

# ---------- Core preparation and mapping ----------

def prep_mol(mol):
    """
    Ensure explicit Hs, sanitization, and assign sequential AtomMapNum labels in A.
    """
    mol = Chem.AddHs(mol)
    Chem.SanitizeMol(mol)
    for i, atom in enumerate(mol.GetAtoms(), start=1):
        atom.SetAtomMapNum(i)
    return mol

def get_mcs_map(molA, molB, timeout=300):
    """
    Compute MCS between A and B and return A_idx -> B_idx dictionary for mapped atoms.
    Timeout is set to 300 seconds, after which the results are rejected and empty dictionary returned. 
    """
    # Ring opening: not so elegant way to assume that lower number of rings in the metabolite indicates ring opening (to update with more sophisticated solution)
    if rdMolDescriptors.CalcNumRings(molA) > rdMolDescriptors.CalcNumRings(molB):
        res = rdFMCS.FindMCS([molA, molB], matchValences=False, atomCompare=rdFMCS.AtomCompare.CompareElements, bondCompare=rdFMCS.BondCompare.CompareAny, maximizeBonds=True,
                             completeRingsOnly=False, ringMatchesRingOnly=False, timeout=timeout)
        mode = 'ring_opening'
    
    # Addition, elimination, glucuronidation, etc.
    else:
        res = rdFMCS.FindMCS([molA, molB], matchValences=False, atomCompare=rdFMCS.AtomCompare.CompareElements, bondCompare=rdFMCS.BondCompare.CompareAny, maximizeBonds=True,
                             completeRingsOnly=True, ringMatchesRingOnly=True, timeout=timeout)
        mode = 'other_reaction'

    if not res or res.canceled:
        return {}, "none"
    patt = Chem.MolFromSmarts(res.smartsString)
    matchesA = molA.GetSubstructMatch(patt)
    matchesB = molB.GetSubstructMatch(patt)
    if not matchesA or not matchesB:
        return {}, "none"
    
    return dict(zip(matchesA, matchesB)), mode

def atom_env_signature(atom):
    """
    Create a local environment signature for change detection.
    """
    return {
        "atomic_num": atom.GetAtomicNum(),
        "degree": atom.GetDegree(),
        "total_h": atom.GetTotalNumHs(),
        "explicit_h": sum(1 for n in atom.GetNeighbors() if n.GetAtomicNum() == 1),
        "hyb": int(atom.GetHybridization()),
        "valence": atom.GetTotalValence(),
        "neighbors": sorted([(n.GetAtomicNum(),
                              n.IsInRing())
                             for n in atom.GetNeighbors()])
    }

def compare_env(envA, envB, mode):
    """
    Return True if environments differ meaningfully.
    A significantly smaller number of parameters considered for assessming atom environments compared to the previous version of the code.
    """
    if envA["atomic_num"] != envB["atomic_num"]:
        return True
    keys = ["degree", "total_h", "explicit_h", "hyb", "valence"]
    for k in keys:
        if envA[k] != envB[k]:
            return True
    if len(envA["neighbors"]) != len(envB["neighbors"]):
        return True
    for (eA, rA), (eB, rB) in zip(envA["neighbors"], envB["neighbors"]):
        if mode=='ring_opening':
            if eA != eB:
                return True
        elif mode=='other_reaction':
            if eA != eB or rA != rB:
                return True
    return False

def find_sites_of_metabolism(smilesA, smilesB):
    """
    Main analysis:
    - Prepares A and B (explicit Hs, labels A).
    - Computes MCS; transfers labels to mapped atoms in B.
    - Detects disappeared, changed, and adjacent atoms in A.
    Returns (result_dict, molA, molB). 
    """
    molA = prep_mol(Chem.MolFromSmiles(smilesA))
    molB = prep_mol(Chem.MolFromSmiles(smilesB))  # will temporarily label B too

    # Build A->B mapping by MCS
    amap, mode = get_mcs_map(molA, molB)

    # Transfer A's map numbers to mapped atoms in B
    # First clear B's labels; we only want A's numbers to appear on mapped atoms initially.
    for atom in molB.GetAtoms():
        atom.SetAtomMapNum(0)
    for a_idx, b_idx in amap.items():
        a_map = molA.GetAtomWithIdx(a_idx).GetAtomMapNum()
        molB.GetAtomWithIdx(b_idx).SetAtomMapNum(a_map)

    # Identify disappeared atoms: present in A but not in MCS
    disappeared = sorted([molA.GetAtomWithIdx(i).GetAtomMapNum()
                          for i in range(molA.GetNumAtoms()) if i not in amap])

    # Identify changed atoms among mapped ones
    changed = []
    unchanged = []
    for a_idx, b_idx in amap.items():
        envA = atom_env_signature(molA.GetAtomWithIdx(a_idx))
        envB = atom_env_signature(molB.GetAtomWithIdx(b_idx))
        if compare_env(envA, envB, mode=mode):
            changed.append(molA.GetAtomWithIdx(a_idx).GetAtomMapNum())
        else:
            unchanged.append(molA.GetAtomWithIdx(a_idx).GetAtomMapNum())

    # Neighbors of changed (in A) are potential adjacent sites
    changed_set = set(changed)
    adjacent = set()
    for a_idx, b_idx in amap.items():
        a_atom = molA.GetAtomWithIdx(a_idx)
        if a_atom.GetAtomMapNum() in changed_set:
            for nb in a_atom.GetNeighbors():
                adjacent.add(nb.GetAtomMapNum())
    adjacent = sorted(adjacent - changed_set)

    result = {
        "mapped_atom_count": len(amap),
        "disappeared_atoms_in_A": disappeared,
        "changed_atoms_in_A": sorted(changed),
        "adjacent_atoms_in_A": adjacent
    }
    return result, molA, molB

# ---------- Ensure unique labels for new atoms in B ----------
# In principle, the bottom functions are not required to derive the SoM/non-SoM information

def assign_unique_mapnums_for_B(molA, molB):
    """
    Ensure every atom in B has a unique AtomMapNum.
    - Mapped atoms in B keep A's map numbers (already set).
    - Unmapped atoms in B (currently 0) get new unique numbers beyond the max used in A/B.
    """
    used = set()
    for atom in molA.GetAtoms():
        m = atom.GetAtomMapNum()
        if m:
            used.add(m)
    for atom in molB.GetAtoms():
        m = atom.GetAtomMapNum()
        if m:
            used.add(m)
    next_num = (max(used) + 1) if used else 1
    for atom in molB.GetAtoms():
        if atom.GetAtomMapNum() == 0:
            atom.SetAtomMapNum(next_num)
            used.add(next_num)
            next_num += 1
    return next_num

# ---------- Visualization: highlight sites ----------

def highlight_changed_atoms_in_A(molA, result, size=(500, 500), save_path=None):
    """
    Render ONLY molecule A and highlight ONLY the changed atom(s) in red.
    No neighbors, no disappeared, no B.
    """
    changed_maps = set(result.get("changed_atoms_in_A", []))

    # Build map-number to indices mapping for A
    def mapnum_to_indices(mol):
        d = {}
        for atom in mol.GetAtoms():
            m = atom.GetAtomMapNum()
            if m:
                d.setdefault(m, []).append(atom.GetIdx())
        return d

    A_map_to_idx = mapnum_to_indices(molA)

    # Colors
    col_changed = (255, 50, 50)

    # Prepare atom highlight dict for A (changed only)
    atom_colors_A = {}
    for m in changed_maps:
        for idx in A_map_to_idx.get(m, []):
            atom_colors_A[idx] = col_changed

    # Label atoms with their AtomMapNum for clarity
    def add_map_labels(mol):
        mol = Chem.Mol(mol)  # clone
        for atom in mol.GetAtoms():
            mnum = atom.GetAtomMapNum()
            if mnum:
                atom.SetProp("atomLabel", str(mnum))
            else:
                atom.SetProp("atomLabel", atom.GetSymbol())
        return mol

    molA_draw = add_map_labels(molA)

    # Draw A with highlights (only changed atoms)
    imgA = Draw.MolToImage(
        molA_draw,
        size=size,
        highlightAtoms=list(atom_colors_A.keys()),
        highlightAtomColors=atom_colors_A,
        kekulize=True
    )

    # Optionally save
    if save_path:
        imgA.save(save_path)

    return imgA