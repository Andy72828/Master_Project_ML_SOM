import pandas as pd
from tqdm import tqdm

from rxnmapper import RXNMapper
from rxnutils.chem.reaction import ChemicalReaction


def atom_mapping(df):
    df['reaction'] = df['parent_standardized'] + '>>' + df['child_standardized']
    rxn_mapper = RXNMapper()
    rxns = df['reaction'].tolist()
    results = rxn_mapper.get_attention_guided_atom_maps(rxns)
    mapped_rxns = [result['mapped_rxn'] for result in results]
    confidences = [result['confidence'] for result in results]

    df['mapped_reaction'] = mapped_rxns
    df['confidence'] = confidences

    return df


def extract_template(df):
    mapped_rxns = df['mapped_reaction'].tolist()
    confidences = df['confidence'].tolist()

    templates_1 = []
    templates_0 = []

    for i, (mapped_rxn, conf) in tqdm(
        enumerate(zip(mapped_rxns, confidences)), 
        total=len(mapped_rxns)
    ):
        try:
            rxn = ChemicalReaction(mapped_rxn)

            # Radius = 1
            rxn.generate_reaction_template(radius=1)
            template_1 = rxn.retro_template.smarts

            # Radius = 0
            rxn.generate_reaction_template(radius=0)
            template_0 = rxn.retro_template.smarts

            templates_1.append(template_1)
            templates_0.append(template_0)

        except Exception as e:
            # This catches: "no change in reaction" and any RDKit issues
            print(f"Template generation failed at index {i}: {e}")
            templates_1.append(None)
            templates_0.append(None)

    reactions = pd.DataFrame({
        'parent_smiles': df['parent_standardized'],
        'child_smiles': df['child_standardized'],
        'reaction': df['reaction'],
        'mapped_reaction': df['mapped_reaction'],
        'confidence': df['confidence'],
        'template r=1': templates_1,
        'template r=0': templates_0,
    })

    return reactions


if __name__ == '__main__':

    df = pd.read_csv("02_MetaTrans_clean.csv")
    #df = df.head(100)
    #df = df.iloc[7900:]
    df = atom_mapping(df)
    df = extract_template(df)
    df.to_csv('03_MetaTrans_reaction.csv', index=False)