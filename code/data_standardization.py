import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem.SaltRemover import SaltRemover
from chembl_structure_pipeline.standardizer import standardize_mol
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')  # suppress RDKit logs

# standardize molecule pairs
def standardize_molecule(smiles):

    rm = SaltRemover()
    
    # 1. parse
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.nan

    # 2. remove salts
    mol = rm.StripMol(mol, dontRemoveEverything=True)
    if mol is None:
        return np.nan

    # 3. keep largest fragment (by atoms, not string length)
    current_smiles = Chem.MolToSmiles(mol)
    if "." in current_smiles:
        fragments = current_smiles.split(".")
        fragments_mol = [Chem.MolFromSmiles(f) for f in fragments]
        fragments_mol = [m for m in fragments_mol if m is not None]

        if len(fragments_mol) == 0:
            return np.nan

        mol = max(fragments_mol, key=lambda m: m.GetNumAtoms())

    # 4. standardize
    mol = standardize_mol(mol)
    if mol is None:
        return np.nan

    # 5. final smiles
    clean_smiles = Chem.MolToSmiles(mol, isomericSmiles=False)

    # 6. safety check
    if Chem.MolFromSmiles(clean_smiles) is None:
        return np.nan

    return clean_smiles

if __name__ == "__main__":

    df_std = pd.read_csv("../data/00_MetaTrans_all.csv")

    print("Standardizing molecular pairs ...")

    df_std["parent_standardized"] = df_std["parent"].apply(standardize_molecule)
    df_std["child_standardized"] = df_std["child"].apply(standardize_molecule)
    

    # Save result
    df_std.to_csv("../data/01_MetaTrans_std.csv", index=False)

    print("Standardization completed.")

