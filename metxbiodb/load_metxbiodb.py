from rdkit import Chem
import pandas as pd


def load_metxbiodb(file):
    try:
        metxbiodb_df = pd.read_csv(file)
        metxbiodb_df = metxbiodb_df[
            ["substrate_name", "substrate_inchi", "prod_name", "prod_inchi", "enzyme"]
        ]
        return metxbiodb_df

    except FileNotFoundError:
        print("Error: The file ", file, " was  not found. Please check the file path.")
    except Exception as e:
        print(f"An error occurred: {e}")


def metxbiodb_inchi_to_smiles(data, output_file):
    parent_child = []
    counter = 0
    for ind in data.index:
        try:
            parent_mol = Chem.inchi.MolFromInchi(data.loc[ind]["substrate_inchi"])
            child_mol = Chem.inchi.MolFromInchi(data.loc[ind]["prod_inchi"])
            parent_smiles = Chem.rdmolfiles.MolToSmiles(parent_mol)
            child_smiles = Chem.rdmolfiles.MolToSmiles(child_mol)

            parent_name = data.loc[ind]["substrate_name"]
            child_name = data.loc[ind]["prod_name"]
            enzyme = data.loc[ind]["enzyme"]

            parent_child.append(
                [parent_name, parent_smiles, child_name, child_smiles, enzyme]
            )
        except Exception as e:
            counter += 1
            print("ERROR MISSING DATA, number: ", counter)
            print("Exception:", e)
            print(data.loc[ind])

    smiles_metxbiodb_df = pd.DataFrame(parent_child)
    smiles_metxbiodb_df.columns = [
        "parent_name",
        "parent_smiles",
        "child_name",
        "child_smiles",
        "enzymes",
    ]

    smiles_metxbiodb_df.to_csv(output_file, index=False)


if __name__ == "__main__":
    dataset = "metxbiodb.csv"
    final = "metxbiodb_smiles.csv"

    metxbiodb = load_metxbiodb(dataset)
    metxbiodb_inchi_to_smiles(metxbiodb, final)