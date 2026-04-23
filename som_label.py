import pandas as pd
import multiprocessing as mp
from rdkit import Chem
from rdkit.Chem import rdFMCS
from rdkit.Chem import rdMolDescriptors


def run_find_som(smilesA, smilesB):
    return find_sites_of_metabolism(smilesA, smilesB)


def prep_mol(mol):
    """
    Ensure explicit Hs, sanitization, and assign sequential AtomMapNum labels.
    """
    mol = Chem.AddHs(mol)
    Chem.SanitizeMol(mol)
    for i, atom in enumerate(mol.GetAtoms()):
        atom.SetAtomMapNum(i)
    return mol


def get_mcs_map(molA, molB, timeout=200):
    """
    Compute MCS between A and B and return A_idx -> B_idx dictionary.
    """
    if rdMolDescriptors.CalcNumRings(molA) > rdMolDescriptors.CalcNumRings(molB):
        mode = "ring_opening"
        res = rdFMCS.FindMCS(
            [molA, molB],
            matchValences=False,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareAny,
            maximizeBonds=True,
            completeRingsOnly=False,
            ringMatchesRingOnly=False,
            timeout=timeout,
        )
    else:
        mode = "other_reaction"
        res = rdFMCS.FindMCS(
            [molA, molB],
            matchValences=False,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareAny,
            maximizeBonds=True,
            completeRingsOnly=True,
            ringMatchesRingOnly=True,
            timeout=timeout,
        )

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
    Create a local environment signature.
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
        ),
    }


def compare_env(envA, envB, mode):
    """
    Compare two atom environments.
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
        if mode == "ring_opening":
            if eA != eB:
                return True
        elif mode == "other_reaction":
            if eA != eB or rA != rB:
                return True

    return False


def find_sites_of_metabolism(smilesA, smilesB):
    """
    Main SOM analysis.
    """
    molA = prep_mol(Chem.MolFromSmiles(smilesA))
    molB = prep_mol(Chem.MolFromSmiles(smilesB))

    amap, mode = get_mcs_map(molA, molB)

    # Clear B labels and transfer A labels
    for atom in molB.GetAtoms():
        atom.SetAtomMapNum(0)

    for a_idx, b_idx in amap.items():
        a_map = molA.GetAtomWithIdx(a_idx).GetAtomMapNum()
        molB.GetAtomWithIdx(b_idx).SetAtomMapNum(a_map)

    # Disappeared atoms
    disappeared = sorted(
        [
            molA.GetAtomWithIdx(i).GetAtomMapNum()
            for i in range(molA.GetNumAtoms())
            if i not in amap
        ]
    )

    # Changed atoms
    changed = []
    unchanged = []

    for a_idx, b_idx in amap.items():
        envA = atom_env_signature(molA.GetAtomWithIdx(a_idx))
        envB = atom_env_signature(molB.GetAtomWithIdx(b_idx))

        if compare_env(envA, envB, mode):
            changed.append(molA.GetAtomWithIdx(a_idx).GetAtomMapNum())
        else:
            unchanged.append(molA.GetAtomWithIdx(a_idx).GetAtomMapNum())

    # Adjacent atoms
    changed_set = set(changed)
    adjacent = set()

    for a_idx in amap.keys():
        atom = molA.GetAtomWithIdx(a_idx)
        if atom.GetAtomMapNum() in changed_set:
            for nb in atom.GetNeighbors():
                adjacent.add(nb.GetAtomMapNum())

    adjacent = sorted(adjacent - changed_set)

    result = {
        "mapped_atom_count": len(amap),
        "disappeared_atoms_in_A": disappeared,
        "changed_atoms_in_A": sorted(changed),
        "adjacent_atoms_in_A": adjacent,
    }

    return result, molA, molB


def main_process(input_csv, output_csv, timeout=200):
    df = pd.read_csv(input_csv)

    smilesA_list = df["parent_standardized"].tolist()
    smilesB_list = df["child_standardized"].tolist()

    som_table = []

    for i, (smilesA, smilesB) in enumerate(zip(smilesA_list, smilesB_list), start=1):
        pool = mp.Pool(processes=1)
        async_result = pool.apply_async(run_find_som, (smilesA, smilesB))

        try:
            result, _, _ = async_result.get(timeout=timeout)

            som_table.append({
                "parent_smiles": smilesA,
                "child_smiles": smilesB,
                "mapped_atom_count": result["mapped_atom_count"],
                "changed_atoms_in_A": ",".join(map(str, result["changed_atoms_in_A"]))
            })

        except mp.TimeoutError:
            print(f"Timeout at pair {i}, skipped.")
            som_table.append({
                "parent_smiles": smilesA,
                "child_smiles": smilesB,
                "mapped_atom_count": None,
                "changed_atoms_in_A": None,
                "error": "timeout"
            })
            pool.terminate()

        except Exception as e:
            print(f"Failed at pair {i}: {e}")
            som_table.append({
                "parent_smiles": smilesA,
                "child_smiles": smilesB,
                "mapped_atom_count": None,
                "changed_atoms_in_A": None,
                "error": str(e)
            })

        finally:
            pool.close()
            pool.join()

    som_df = pd.DataFrame(som_table)
    som_df.to_csv(output_csv, index=False)
    print("SOM results table saved.")


if __name__ == "__main__":
    input_csv = "02_MetaTrans_clean.csv"
    output_csv = "03_MetaTrans_som.csv"
    main_process(input_csv, output_csv)