import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.SaltRemover import SaltRemover
from chembl_structure_pipeline.standardizer import standardize_mol

keep_elements = {"C","O","N","Cl","F","S","P","Br","I"}

def contains_allowed_elements(mol, elements = keep_elements):
    """
    Check if a molecule contains only allowed elements
    """

    if mol is None:
        return False
    symbols = {atom.GetSymbol() for atom in mol.GetAtoms()}
    return symbols.issubset(elements)

def standardize_molecule(smiles, isomericSmiles=True):
    """
    Standardization of SMILES by standardiser;
    """

    try:
        rm = SaltRemover()
        mol = Chem.MolFromSmiles(smiles)
        mol = rm.StripMol(mol, dontRemoveEverything=True)
        if len(Chem.MolToSmiles(mol).split(".")) > 1:
            salt = Chem.MolToSmiles(mol)
            frag_dict = {len(k): k for k in salt.split(".")}
            max_frag = frag_dict[max(list(frag_dict.keys()))]
            mol = Chem.MolFromSmiles(max_frag)
        mol = standardize_mol(mol)
        clean_smiles = Chem.MolToSmiles(mol, isomericSmiles=isomericSmiles)  # removing (False) or keeping (True) stereochemistry
        if Chem.MolFromSmiles(clean_smiles) is None:
            clean_smiles = None
    except Exception:
        clean_smiles = np.nan
    return clean_smiles


def standardize_smiles_collection(smiles_list, isomericSmiles=True):
    """
    Standardization of SMILES collection by standardiser;
    """

    lookup = {}
    return_smiles = []
    for smiles in smiles_list:
        if smiles in lookup:
            standardized_smiles = lookup[smiles]
        else:
            standardized_smiles = standardize_molecule(
                smiles, isomericSmiles=isomericSmiles
            )
            lookup[smiles] = standardized_smiles
        return_smiles.append(standardized_smiles)

    return return_smiles

if __name__ == "__main__":
    dataset = "MetaTrans_all.csv"         # input CSV file
    final = "MetaTrans_std.csv"       # output CSV file
    isomeric = False                      # keep stereochemistry or not

    df = pd.read_csv(dataset)

    # Make sure both columns exist
    required_cols = ["parent", "child"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in CSV")

    print("Standardizing parent and child SMILES ...")

    # Standardize parent
    df["parent_standardized"] = standardize_smiles_collection(
        df["parent"].astype(str).tolist(),
        isomericSmiles=isomeric
    )


    # Standardize child
    df["child_standardized"] = standardize_smiles_collection(
        df["child"].astype(str).tolist(),
        isomericSmiles=isomeric
    )
    
    
    # Convert standardized SMILES to Mol objects
    parent_mol = df["parent_standardized"].apply(lambda x: Chem.MolFromSmiles(x) if pd.notna(x) else None)
    child_mol  = df["child_standardized"].apply(lambda x: Chem.MolFromSmiles(x) if pd.notna(x) else None)

    # Keep only rows where BOTH parent and child contain only allowed elements
    elements_filter = parent_mol.apply(contains_allowed_elements) & child_mol.apply(contains_allowed_elements)
    df = df[elements_filter].copy()

    # Save result
    df.to_csv(final, index=False)

    print("Standardization complete.")
    print("Saved to:", final)
