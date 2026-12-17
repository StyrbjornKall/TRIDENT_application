import streamlit as st

def print_publications_page():
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        st.title('Publications')

        st.markdown('''
        This application is associated with the publication "Transformers enable accurate prediction of acute and chronic chemical toxicity in aquatic organisms". For citation of the presented models, or this application, please cite the referenced publications.

        ### Published articles

        | **Publications** |
        |----------------------------------|
        | Gustavsson, M., Käll, S., Svedberg, P., Inda-Diaz, J. S., Molander, S., Coria, J., Backhaus, T., & Kristiansson, E. (2024). Transformers enable accurate prediction of acute and chronic chemical toxicity in aquatic organisms. *Science Advances*, *10*(10). https://doi.org/10.1126/sciadv.adk6669 |

        ### Preprints

        | **Preprints** |
        |----------------------------------|
        | Käll, S., Gustavsson, M., Svedberg, P., Dalman, M., Henriksson, J., Backhaus, T., & Kristiansson, E. (2026). Assessing chemical toxicity across Eukaryota using multimodal transformers. *bioRxiv*. https://doi.org/10.64898/2026.09.23.753795 |
        | Gustavsson, M., Käll, S., Svedberg, P., Inda-Diaz, J. S., Molander, S., Coria, J., Backhaus, T., & Kristiansson, E. (2023). Transformers enable accurate prediction of acute and chronic chemical toxicity in aquatic organisms. *bioRxiv*. https://doi.org/10.1101/2023.04.17.537138 |
        ''')
