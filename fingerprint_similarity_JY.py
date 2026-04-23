from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


def define_fingerprint_similarity(df):
    parent_smiles = df["parent_standardized"].tolist()
    child_smiles = df["child_standardized"].tolist()

    parent_mol = [Chem.MolFromSmiles(x) for x in parent_smiles]
    child_mol = [Chem.MolFromSmiles(x) for x in child_smiles]

    parent_fps = [
        AllChem.GetMorganFingerprintAsBitVect(x, radius=2, nBits=1024)
        for x in parent_mol
    ]
    child_fps = [
        AllChem.GetMorganFingerprintAsBitVect(x, radius=2, nBits=1024)
        for x in child_mol
    ]

    fingerprint_similarities = []
    for i in range(len(parent_smiles)):
        s = DataStructs.TanimotoSimilarity(parent_fps[i], child_fps[i])
        fingerprint_similarities.append(s)

    df["tanimoto"] = fingerprint_similarities

    return df


def filter_fingerprint_similarity(df, min_similarity=0.20):

    df_similarity = define_fingerprint_similarity(df)

    mask = df_similarity["tanimoto"] >= min_similarity
    df_to_keep = df_similarity[mask]
    df_to_remove = df_similarity[~mask]

    print(f"Removed based on fingerprint similarity: {len(df_to_remove)}")

    return df_to_keep, df_to_remove


if __name__ == "__main__":
    import pandas as pd

    # read input data
    df = pd.read_csv("02_MetaTrans_filter_3.csv")
    #df = df.head(100)

    # run fingerprint similarity filtering
    df_keep, df_remove = filter_fingerprint_similarity(
        df, min_similarity=0.20
    )

    # save results
    df_keep.to_csv(
        "02_MetaTrans_filter_4.csv", index=False
    )
    df_remove.to_csv(
        "02_MetaTrans_filter_4_remove.csv", index=False
    )

    print("Done.")
