import math

import pandas as pd
import streamlit as st

from src.trident2.reliability import (
    BADGE_COLORS,
    EXPERIMENTAL_COLOR,
    _CARD_INK,
    _CARD_MUTED,
    _decile_table_html,
    _level_definition,
    _pill,
    build_card_html,
    build_prediction_cards_html,
)

# ---------------------------------------------------------------------------------------------------------------------
# Prediction reliability section: toy (illustrative) figures. All numbers are made up, NOT real model output.
# Badges, cards and the decile table reuse the helpers of the prediction page, so they look like the app.
# ---------------------------------------------------------------------------------------------------------------------
TIERS = {"low_fold_change_error_threshold": 5.0, "high_fold_change_error_threshold": 50.0}
LIMITS = {"high_min_share": 0.80, "low_max_share": 0.50}
_DEF_PAYLOAD = {"tiers": TIERS, "limits": LIMITS}

# Toy decile table: (median, p25, p75, mean) of the absolute log10 error, then the shares within 5x / 5-50x / >50x.
_TOY = [
    (0.14, 0.06, 0.28, 0.20, .93, .06, .01),
    (0.17, 0.08, 0.33, 0.24, .90, .09, .01),
    (0.21, 0.10, 0.40, 0.29, .86, .13, .01),
    (0.26, 0.12, 0.48, 0.34, .82, .17, .01),
    (0.33, 0.15, 0.57, 0.41, .74, .24, .02),
    (0.40, 0.18, 0.66, 0.49, .66, .31, .03),
    (0.55, 0.22, 0.85, 0.57, .58, .38, .04),
    (0.75, 0.28, 0.98, 0.68, .46, .48, .06),
    (0.90, 0.35, 1.15, 0.82, .35, .56, .09),
    (1.15, 0.45, 1.45, 1.10, .22, .62, .16),
]
_LEVELS = ["Higher"] * 4 + ["Moderate"] * 3 + ["Lower"] * 3


def _deciles(query: int | None = None) -> list[dict]:
    return [dict(decile=i + 1, is_query=(query == i + 1), median=t[0], p25=t[1], p75=t[2], mean=t[3],
                 within=t[4], mid=t[5], beyond=t[6], reliability=_LEVELS[i]) for i, t in enumerate(_TOY)]


def badge(level: str) -> str:
    """The reliability badge as users see it in the app (hover text gives the level definition)."""
    color = BADGE_COLORS.get(level, BADGE_COLORS["No estimate"])
    return _pill(level, color).replace("<span ", f"<span title='{_level_definition(level, _DEF_PAYLOAD)}' ", 1)


def experimental_badge() -> str:
    return _pill("Experimental data available", EXPERIMENTAL_COLOR)


# ---------------------------------------------------------------------------------------------------------------------
# Figures (each returns one HTML string: no blank lines, no indentation, so Markdown keeps it as one block)
# ---------------------------------------------------------------------------------------------------------------------
def figure_score_axis() -> str:
    """Deciles of the score, coloured by level, with a query marker."""
    q = 3
    cells = "".join(
        f"<div style='background:{BADGE_COLORS[_LEVELS[i]]};color:#fff;text-align:center;padding:8px 0;border-radius:4px;"
        f"font-size:13px;font-weight:600'>{i + 1}</div>" for i in range(10))
    marker = (f"<div style='grid-column:{q};text-align:center;line-height:1.1;font-size:12px;color:{_CARD_INK};font-weight:600'>"
              "your prediction<br><span style='font-size:16px'>&#9660;</span></div>")
    groups = "".join(f"<div style='grid-column:{a} / {b};text-align:center'>{badge(lv)}</div>"
                     for lv, a, b in (("Higher", 1, 5), ("Moderate", 5, 8), ("Lower", 8, 11)))
    axis = (f"<div style='grid-column:1 / 11;display:flex;justify-content:space-between;font-size:12px;color:{_CARD_MUTED};"
            f"border-top:2px solid {_CARD_MUTED};padding-top:3px;margin-top:2px'>"
            "<span>&larr; predictions typically associated with smaller errors</span>"
            "<span>predictions typically associated with larger errors &rarr;</span></div>")
    return (f"<div style='font-family:Inter,sans-serif;max-width:760px;margin:8px auto'>"
            f"<div style='display:grid;grid-template-columns:repeat(10,1fr);gap:4px;align-items:end'>"
            f"<div style='grid-column:1 / 11;font-size:12px;color:{_CARD_MUTED};margin-bottom:2px'>Score decile</div>"
            f"{marker}<div style='grid-column:1 / 11;height:0'></div>{cells}{groups}{axis}</div></div>")


def figure_cards() -> str:
    """The per-endpoint prediction cards, with toy values."""
    row = pd.Series({
        "Concentration unit": "mg/L",
        "EC50 (mg/L)": 12.4, "EC10 (mg/L)": 1.83, "NOEC (mg/L)": 0.91, "LOEC (mg/L)": 3.57,
        "EC50 reliability": "Higher", "EC10 reliability": "Moderate", "NOEC reliability": "Moderate", "LOEC reliability": "Lower",
        "EC50 experimental data available": True, "EC10 experimental data available": False,
        "NOEC experimental data available": False, "LOEC experimental data available": False,
    })
    return f"<div style='max-width:620px;margin:0 auto'>{build_prediction_cards_html(row)}</div>"


def figure_error_shares() -> str:
    """Stacked bars: how validation errors are distributed within each level (toy numbers)."""
    cols = {"within": "#4C6A92", "mid": "#9DB4D0", "beyond": "#D08770"}
    data = {
        "EC50": {"Higher": (.89, .10, .01), "Moderate": (.66, .31, .03), "Lower": (.35, .50, .15)},
        "EC10": {"Higher": (.84, .15, .01), "Moderate": (.62, .34, .04), "Lower": (.30, .52, .18)},
    }

    def seg(share, color, dark_text=False):
        pct = 100 * share
        label = f"{pct:.0f}%" if pct >= 6 else ""
        txt = _CARD_INK if dark_text else "#fff"
        return (f"<div style='width:{pct}%;background:{color};color:{txt};font-size:12px;text-align:center;padding:5px 0;"
                f"overflow:hidden'>{label}</div>")

    legend = "".join(
        f"<span style='display:inline-flex;align-items:center;margin-right:14px'><span style='display:inline-block;width:12px;height:12px;"
        f"background:{c};border-radius:2px;margin-right:5px'></span>{t}</span>"
        for c, t in ((cols["within"], "error &lt; 5&times;"), (cols["mid"], "5&ndash;50&times;"), (cols["beyond"], "&gt; 50&times;")))
    blocks = []
    for ep, levels in data.items():
        rows = "".join(
            f"<div style='display:flex;align-items:center;margin:4px 0'><div style='width:100px'>{badge(lv)}</div>"
            f"<div style='display:flex;flex:1;border-radius:4px;overflow:hidden'>"
            f"{seg(s[0], cols['within'])}{seg(s[1], cols['mid'], True)}{seg(s[2], cols['beyond'])}</div></div>"
            for lv, s in levels.items())
        blocks.append(f"<div style='margin:10px 0 2px 0;font-weight:700;color:{_CARD_INK}'>{ep}</div>{rows}")
    return (f"<div style='font-family:Inter,sans-serif;max-width:760px;margin:8px auto;font-size:13px;color:{_CARD_MUTED}'>"
            f"<div>{legend}</div>{''.join(blocks)}</div>")


def table_deciles() -> str:
    """Toy decile table with the query in decile 3 (as in the prediction card's details)."""
    return (f"<div style='font-family:Inter,sans-serif;overflow-x:auto;margin:8px 0'>"
            f"{_decile_table_html(dict(deciles=_deciles(query=3)), TIERS)}</div>")


def figure_full_card() -> str:
    """The full reliability card, with an experimental-data example and a 'check the source' example."""
    def entry(ep, level, query):
        return dict(endpoint=ep, reliability=level, score=0.5, decile=query, deciles=_deciles(query), experimental_data=False,
                    check_source=False, exact_match=None, reported=None, reason=None, statement=None)
    ec50 = entry("EC50", "Moderate", 6)
    ec50.update(experimental_data=True, reported=dict(value_log10=math.log10(2.3), unit="mg/L", n_measurements=4),
                exact_match=dict(n_measurements=4, train_error_log10=0.12, error_log10=0.45))
    ec10 = entry("EC10", "Lower", 9)
    ec10.update(experimental_data=True, check_source=True, reported=dict(value_log10=math.log10(0.31), unit="mg/L", n_measurements=2),
                exact_match=dict(n_measurements=2, train_error_log10=0.09, error_log10=0.95))
    payload = dict(_DEF_PAYLOAD, smiles="Example chemical", species="Example species", effect="MOR", endpoints=[ec50, ec10],
                   regime="interpolation")
    return build_card_html(payload)


# ---------------------------------------------------------------------------------------------------------------------
def render_reliability_docs() -> None:
    """Render the whole 'Prediction reliability' documentation section."""
    H, M, L, N, E = badge("Higher"), badge("Moderate"), badge("Lower"), badge("No estimate"), experimental_badge()
    st.markdown(f'''
        ## Prediction reliability
        To assess the reliability of predictions with TRIDENT-2 we implement a method that measures how well the model has performed on experimental data that resemble the query. Generally speaking, the intuition is that predictions for chemicals, effects and species that are very similar to the data in TRIDENT-2's training dataset will be more reliable than predictions that have little experimental information to back them up. Technically, a query is embedded by the model (its internal CLS-embedding representation) and compared by cosine similarity to the embeddings of all chemical-effect-species combinations in the training data. The cross-validation errors of the nearest neighbours are combined into a single score, where a low score means that the model has been accurate for similar data. By correlating this score to the errors observed in validation data (cross-validation predictions for data that was not used when training the model), it is possible to estimate how reliable a prediction may be. Reliability is estimated separately for each endpoint (EC50, EC10, NOEC, LOEC).

        ### Interpretation
        The reliability metric is divided into two levels of complexity:

        1. **General reliability assessment:** the badges {E} {H} {M} {L} (or {N}). The first tells you whether experimental data exist for your combination, the others how reliable the prediction is. These can be used to quickly determine whether a prediction is likely to be in high, moderate, or low agreement with TRIDENT-2's training data. Hover over a badge in the app to see its definition.
        2. **Detailed reliability assessment:** this displays reliability deciles (divide the predictions into ten equally sized bins) and relates each decile to prediction errors. Each prediction made with TRIDENT-2 can be assigned to a decile, see Figure 1 for an example. Each decile has a distribiution of prediction errors that can be examined to understand the expected accuracy. This is useful to users who want more granularity in the potential error a prediction is associated with. It is also possible to interpret the deciles as a 10-level reliability scale ranging from most to least reliable.

        Level 1 is directly derived from level 2, so they can never disagree (Figure 1). The reliability statements are descriptive ("of earlier predictions that scored like this, X% were within 5X of the measured value"), not calibrated probabilities for an individual prediction. Users comfortable working with large amounts of data can refer to the full validation data available with the associated publication.
    ''', unsafe_allow_html=True)
    st.markdown(figure_score_axis(), unsafe_allow_html=True)
    st.caption("**Figure 1 | From score to reliability (illustrative).** The validation predictions are sorted by their score and divided into ten "
               "equally sized bins (deciles). Decile 1 holds the 10% of predictions whose nearest training neighbours were predicted most "
               "accurately, decile 10 the 10% where they were predicted least accurately. Each decile is given a general reliability "
               "level (colour) from its validation errors (see level 1). A new prediction receives the level of the decile its score falls in "
               "(here decile 3, which is rated Higher).")

    st.markdown(f'''
        #### Level 1: General reliability assessment
        **Experimental data available.** The first badge you may see is {E}. It means that the training data contain experimental measurements for exactly this combination of chemical, effect and species (for the endpoint in question). It does **not** mean that the predicted value shown is the experimental value: the prediction is always the model's own output, also when experimental data exist. The badge is an indication that experimental data are available for this combination, which you can use as a reference when judging the prediction. When data is available, we report the median experimental value and the number of measurements (see "Experimental data for the exact combination" below). **This badge does not change the reliability level**.

        **Reliability levels.** Each prediction is assigned one of three levels, based on the share of predictions with similar score with an error below 5X fold change (~0.7 log10 absolute error):

        - {H} at least 80% of validation predictions have an error below 5X.
        - {M} between 50% and 80% have an error below 5X.
        - {L} less than 50% have an error below 5X.

        {N} is given when no reliability can be calculated, e.g. when there is no comparable training data nearby for that endpoint or no validation statistics exist for it.

        In the app, the reliability badge is shown for every endpoint next to the predicted value, and the {E} badge is shown above it for the endpoints where experimental data exist (Figure 2).
    ''', unsafe_allow_html=True)
    st.markdown(figure_cards(), unsafe_allow_html=True)
    st.caption("**Figure 2 | Reliability badges in the app (illustrative values).** Each endpoint has its own predicted value and reliability. "
               "The reliability can differ between endpoints for the same chemical, effect and species, since each endpoint has its own "
               "data and error distribution. Here, EC50 is rated Higher and has experimental data available, while LOEC is rated Lower. The "
               "experimental-data badge only states that experimental measurements exist for this chemical, effect and species; the value "
               "shown is still the model's prediction.")

    st.markdown(f'''
        The criteria are the same across endpoints, effects, species and chemicals. As a direct consequence, the ratios of errors within {H}, {M}, and {L} will differ between combinations of e.g. endpoint, effect, and species, see Figure 3. In general, combinations of toxicological effects, species and endpoints associated with high data abundance, such as EC50-Mortality-*Daphnia magna* tests, will most likely have a higher ratio of {H} than, e.g., predictions for certain species of worms. This information is lost when looking only at the broader categories, and users who want more nuanced information about their predictions are referred to level 2.
    ''', unsafe_allow_html=True)
    st.markdown(figure_error_shares(), unsafe_allow_html=True)
    st.caption("**Figure 3 | Error distribution within each level (illustrative values).** Within the level Higher, most validation errors are "
               "below 5X for EC50 (89% here), but 10% are between 5X and 50X and 1% above 50X: the error tends to be low, but a prediction can "
               "still be associated with a higher error. The ratios differ for EC10. The same holds for Moderate and Lower, where Lower "
               "tends to have higher errors (15% above 50X for EC50) but importantly also contains many predictions with low errors "
               "(35% below 5X).")

    st.markdown(f'''
        #### Level 2: Detailed reliability assessment
        Level 2 makes a more nuanced assessment of reliability that more closely reflects the actual error distributions of predictions. Level 1 is derived directly from this level but summarizes it. The coarse categories hide the fact that many predictions within {H} have a much lower error than 5X fold change, and that even in {L} many predictions still have an error below 5X and most are still below 50X. To inform users in a meaningful yet easy to understand way, we use decile tables (Table 1).

        A decile table divides the validation predictions, sorted by score, into 10 equally sized bins, each containing 10% of the predictions. Decile 1 contains the 10% of predictions with the lowest score (the most similar to well-predicted training data) and has the lowest error, while decile 10 contains the 10% with the highest score and the highest errors. Each bin, however, contains a distribution of errors. We summarize this distribution within each bin by its median, mean, and IQR, and display the share of predictions with an error <5X, 5-50X and >50X fold change. One decile table is provided per endpoint (EC50, EC10, NOEC, LOEC), since their error distributions differ substantially. Each decile is shown together with its level from level 1.

        When a prediction has been generated, its decile is highlighted and marked with an arrow, giving the user a fast way to check the associated reliability metrics.
    ''', unsafe_allow_html=True)
    st.markdown(table_deciles(), unsafe_allow_html=True)
    st.caption("**Table 1 | Example decile table for one endpoint (illustrative values).** Each row is one decile of the score. *Median error*, "
               "*Error IQR* and *Mean error* summarise the absolute prediction errors of the validation predictions in that decile, shown as "
               "log10 units with the corresponding fold change in parentheses (0.30 = 2X, 0.70 = 5X, 1.70 = 50X). The following three columns "
               "give the share of the decile's predictions with an error within 5X, between 5X and 50X, and above 50X. *Reliability* is the "
               "level from level 1 and follows from the share within 5X (at least 80%: Higher, 50-80%: Moderate, below 50%: Lower). The "
               "highlighted row with the arrow marks the decile of the prediction at hand (decile 3 here): of the earlier predictions that scored like "
               "this, 86% were within 5X and the median error was 0.21 log10 (1.6X). The error grows steadily from decile 1 to 10, which is "
               "why a higher decile always means a lower reliability.")

    st.markdown(f'''
        #### Experimental data for the exact combination
        If the exact combination of chemical, effect and species is present in the training data for an endpoint, the prediction is flagged with {E}. This does not mean that the predicted value is the experimental value; it means that experimental data for this combination exist and can be compared with the prediction. For this purpose the median reported experimental value, with the number of measurements, is shown (values from proprietary sources are never shown), together with the model's error against this experimental median. Note that the reliability level is calculated from validation errors on data held out from training, and is therefore often conservative for such combinations. When the level is {L} although the model reproduces the experimental data within 5X, a notice suggests checking the original source of the data, as the experimental values themselves may be uncertain. These flags do not change the reliability level (Figure 4).
    ''', unsafe_allow_html=True)
    st.markdown(figure_full_card(), unsafe_allow_html=True)
    st.caption("**Figure 4 | Full reliability card for a single SMILES (illustrative values).** For EC50 the combination is in the training data: "
               "the reported experimental median, its number of measurements, the model's error against it and the held-out validation error are "
               "shown. For EC10 the reliability is Lower, yet the model reproduces the experimental data well (0.09 log10), so the card suggests "
               "checking the original source. Expand *Details* to see the decile table of the endpoint, with the decile of the prediction highlighted.")


def print_doc_page():
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        st.title('TRIDENT-2')
        st.markdown('''
        TRIDENT-2 is the second model generation in the TRIDENT family. Rather than being
        restricted to three aquatic species groups, TRIDENT-2 can predict toxicity for almost 7000 species
        identified by their NCBI taxonomy ID (`taxid`). This is possible by combining species information with the
        chemical structure, toxicological effect, administration route, organism lifestage, exposure
        duration, and concentration unit. This allows a single model to predict toxicity for
        organisms spanning Eukaryota — including mammals, birds, reptiles, amphibians, fish, insects, mollusks, worms, plants, 
        fungi and more — extending effect-concentration prediction beyond the standard test species used
        in regulatory testing to a broader range of biodiversity. Moreover, TRIDENT-2 predicts the four levels of effect-concentration endpoints: EC50, EC10, NOEC, and LOEC simultaneously.

        ## Model architecture
        TRIDENT-2 is a multimodal deep learning model. A transformer encoder reads the chemical
        structure from its SMILES representation, while the species (via taxid), effect,
        administration route, and organism lifestage are encoded as
        additional model inputs. The transformer feeds this combined representation of toxicity into a deep neural network which, by adding information on concentration
        unit and exposure duration, predicts the four toxicity endpoints
        — EC50, EC10, NOEC, and LOEC — simultaneously as log10(concentration).

        ''')
        st.image('assets/trident2_model.svg', caption='**TRIDENT-2 model description |** Chemical structures, toxicological effects, routes of administration, organism life stages, and species are embedded as 768-dimensional embedding vectors and fed to the multimodal transformer encoder (50,475,892 parameters). Chemicals, represented as SMILES strings, effects, route of administration, and organism life stages are embedded with learnable token embeddings. To respect taxonomic distances, species taxonomy is embedded with non-learnable embeddings from a metric MDS of the taxonomic distance matrix. A prepended CLS-embedding is extracted from the transformer after sequential updates through self-attention. The embedding is concatenated with the exposure duration (log10 hours), a one-hot encoding of the concentration unit, and a flag when the duration is missing. The multitask neural network (236,404 parameters) uses the concatenated representation to predict four toxicological endpoints: EC50, EC10, LOEC, and NOEC, using a shared hidden layer and four task-specific layers. During training, two regularization terms are added where endpoint predictions are penalized if ordered incorrectly, and predictions for evolutionarily similar species are pulled together through averages, propagating down the taxonomic tree to mitigate data sparsity and cause species with little data to learn from related species.')
        render_reliability_docs()


        st.title('TRIDENT-1')

        st.markdown('''
        For a detailed explanation of the model framework and model performance compared to traditional QSARs, please refer to the published paper (see Publications).

        ## Model architecture
        TRIDENT is a deep learning model for ecotoxicity predictions. It is based on a transformer language model (ChemBERTa ~83M paramters) and a deep neural network (~1M parameters). The transformer encodes a chemical structure from its SMILES into a continuous vector of length 768, called the CLS-embedding. The CLS-embedding together with information on toxicity endpoint, effect and exposure duration is used as input in the deep neural network that finally predicts the effect concentration as a log10 concentration (log10 mg/L).

        ''')
        st.image('assets/final_model.svg', caption='**TRIDENT-1 model architecture |** The model uses a pre-trained 6-encoder layer RoBERTa transformer (ChemBERTa) to interpret the SMILES into an embedding vector of dimension 768 (E[CLS]), representing the molecular structure with regard to its toxicity. The embedding vector is then amended with information on exposure duration, toxicological effect, and endpoint and used as input to a deep neural network. The network then predicts the associated toxicity in the form of an effect concentration (EC50 and EC10).')
        st.markdown('''
        

        ### Training
        The model's two modules are trained simultaneously so that the transformer encodes the SMILES with chemical toxicity in mind. Thus, the CLS-embedding is a more effective representation of the chemical structure with respect to its toxicity compared to e.g. traditional chemical fingerprinting techniques that are primarily built on the presence and absence of pre-specified groups.
        
        The model is trained using supervised learning and thus depends on labeled data to adjust the ~84M trainable parameters in the model. The data consists of toxicity endpoints collected from REACH dossiers, the US EPA database ECOTOX and the EFSA openFoodTox collection of pesticide registration data.

        ## Model versions
        For model development, 9 different TRIDENT models were examined for clear evaluation of model performance (as compared to the QSAR tools ECOSAR, VEGA, T.E.S.T.) and behaviour. The model versions depend on organism group, endpoint, and effect combinations.
        
        ### Organism groups
        The training data belong of three different trophic groups: fish, aquatic invertebrates and algae. Thus, there are three major model groups, one for each of these groups.

        ### Endpoints
        The training data contained several different measurements of EC50, EC10 and NOEC endpoints. EC50 is the concentration at which 50 % of the tested population exhibit an effect. EC10 refers to the concentration where 10% of the population exhibit the measured effect and NOEC is the No Observed Effect Concentration, the last tested concentration which showed no statistically significant effects when compared to the control. To ensure that sufficient data was available for training the EC10 models, EC10 and NOEC were grouped together during model development.

        Within each organism group, three models were trained. One model for only EC50, one for the combined EC10/NOEC datasets and one for the combination of EC50, EC10 and NOEC (called `Combined model`). Results show that combining the endpoints, i.e. using the `Combined model`, increased the performance in all organism groups. Therefore, this model is recommended for the most accurate predictions. However, for comparative reasons we currently also allow users to receive predictions from the specific EC50 and EC10 models. Thus, in total, there are currently nine different models available under the TRIDENT umbrella.

        ### Effects
        The training data contain the following effects: 

        1. MOR (mortality)
        2. DVP (development)
        3. ITX (intoxication) 
        4. MPH (morphology)
        5. REP (reproduction)
        6. POP (population)
        7. GRO (growth)

        ### Summary of all models
        Results show that three of the models, namely the ones trained on a combination of endpoints (both EC50 and EC10) simultaneously, have the highest predictive power. Thus, these are the models that can be used with on this web application, the remaining individual models are available through the associated Github (see below).

        | Model version          | Endpoint         | Effect                            |
        |------------------------|------------------|-----------------------------------|
        | Fish-EC50              | EC50             | MOR                               |
        | Fish-EC10              | EC10, NOEC       | MOR, DVP, ITX, MPH, REP, POP, GRO |
        | **Fish-EC50EC10***          | EC50, EC10, NOEC | MOR, DVP, ITX, MPH, REP, POP, GRO |
        | Invertebrates-EC50     | EC50             | MOR, ITX                          |
        | Invertebrates-EC10     | EC10             | MOR, DVP, ITX, MPH, REP, POP      |
        | **Invertebrates-EC50EC10*** | EC50, EC10, NOEC | MOR, DVP, ITX, MPH, REP, POP      |
        | Algae-EC50             | EC50             | POP                               |
        | Algae-EC10             | EC10             | POP                               |
        | **Algae-EC50EC10***        | EC50, EC10, NOEC | POP                               |
        
        **\*Available on this platform**

        ## Code availability
        The code used to generate this webpage is available through: https://github.com/StyrbjornKall/TRIDENT_application

        The code associated with the TRIDENT-1 model development and publication "Transformers enable accurate prediction of acute and chronic chemical toxicity in aquatic organisms" is available through: https://github.com/StyrbjornKall/TRIDENT.

        The code associated with the TRIDENT-2 model development and publication "TRIDENT-2" is available through: https://github.com/StyrbjornKall/TRIDENT-2.

        ## Citation
        If you use TRIDENT-1 or TRIDENT-2 in your research, please cite the relevant publication under the Publications tab.
        ''')



