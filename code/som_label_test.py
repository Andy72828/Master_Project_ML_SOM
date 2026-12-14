from rdkit import Chem
from rdkit.Chem import rdFMCS
from rdkit.Chem import rdMolDescriptors
import pandas as pd
import multiprocessing as mp


def run_find_som(smilesA, smilesB):
    return find_sites_of_metabolism(smilesA, smilesB)

def prep_mol(mol):
    """
    Ensure explicit Hs, sanitization, and assign sequential AtomMapNum labels in A.
    """
    mol = Chem.AddHs(mol)
    Chem.SanitizeMol(mol)
    for i, atom in enumerate(mol.GetAtoms()):
        atom.SetAtomMapNum(i)
    return mol

def get_mcs_map(molA, molB, timeout=200):
    """
    Compute MCS between A and B and return A_idx -> B_idx dictionary for mapped atoms.
    Timeout is set to 200 seconds, after which the results are rejected and empty dictionary returned. 
    """
    # Ring opening: not so elegant way to assume that lower number of rings in the metabolite indicates ring opening (to update with more sophisticated solution)
    if rdMolDescriptors.CalcNumRings(molA) > rdMolDescriptors.CalcNumRings(molB):
        res = rdFMCS.FindMCS([molA, molB], 
                             matchValences=False, 
                             atomCompare=rdFMCS.AtomCompare.CompareElements, 
                             bondCompare=rdFMCS.BondCompare.CompareAny, 
                             maximizeBonds=True,
                             completeRingsOnly=False, 
                             ringMatchesRingOnly=False, 
                             timeout=timeout)
        mode =  "ring_opening"
    
    # Addition, elimination, glucuronidation, etc.
    else:
        res = rdFMCS.FindMCS([molA, molB], 
                             matchValences=False, 
                             atomCompare=rdFMCS.AtomCompare.CompareElements, 
                             bondCompare=rdFMCS.BondCompare.CompareAny, 
                             maximizeBonds=True,
                             completeRingsOnly=True, 
                             ringMatchesRingOnly=True, 
                             timeout=timeout)
        mode = "other_reaction"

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
        "neighbors": sorted(
            [(n.GetAtomicNum(), n.IsInRing()) for n in atom.GetNeighbors()]
            )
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
    molB = prep_mol(Chem.MolFromSmiles(smilesB)) 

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
    disappeared = sorted(
        [molA.GetAtomWithIdx(i).GetAtomMapNum() for i in range(molA.GetNumAtoms()) if i not in amap]
        )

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

if __name__ == "__main__":

    input_csv = "../data/02_MetaTrans_clean.csv"
    output_csv = "../data/03_MetaTrans_som_1.csv"

    df = pd.read_csv(input_csv)
    smilesA_list = df["parent"].tolist()
    smilesA_list = smilesA_list[:20]
    smilesB_list = df["child"].tolist()
    smilesB_list = smilesB_list[:20]
    som_table = []
    
    TIMEOUT = 200  # seconds
    
    for i, (smilesA, smilesB) in enumerate(zip(smilesA_list, smilesB_list), start=1):
        print(f"Processing pair {i} ...")
        pool = mp.Pool(processes=1)
        async_result = pool.apply_async(run_find_som, (smilesA, smilesB))
        try:
            result, molA, molB = async_result.get(timeout=TIMEOUT)
            som_table.append({
                "parent": smilesA,
                "child": smilesB,
                "mapped_atom_count": result["mapped_atom_count"],
                # "disappeared_atoms_in_parent": ",".join(map(str, result["disappeared_atoms_in_A"])),
                "changed_atoms_in_parent": ",".join(map(str, result["changed_atoms_in_A"])),
                # "adjacent_atoms_in_parent": ",".join(map(str, result["adjacent_atoms_in_A"]))
            })

        except mp.TimeoutError:
            print(f":alarm_clock: Timeout at pair {i}, skipped.")
            som_table.append({
                "parent": smilesA,
                "child": smilesB,
                "mapped_atom_count": None,
                # "disappeared_atoms_in_parent": None,
                "changed_atoms_in_parent": None,
                # "adjacent_atoms_in_parent": None,
                "error": "timeout"
            })
            pool.terminate()  

        except Exception as e:
            som_table.append({
                "parent": smilesA,
                "child": smilesB,
                "mapped_atom_count": None,
                # "disappeared_atoms_in_parent": None,
                "changed_atoms_in_parent": None,
                # "adjacent_atoms_in_parent": None,
                "error": str(e)
            })
            print(f"Failed at pair {i}: {e}")

        finally:
            pool.close()
            pool.join()

    som_df = pd.DataFrame(som_table)
    som_df.to_csv(output_csv, index=False)
    print("SOM results table saved")
