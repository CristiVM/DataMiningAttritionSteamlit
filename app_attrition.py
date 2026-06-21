import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Previsão de Attrition", layout="centered")

st.header("Previsão de Attrition em Recursos Humanos")
st.write(
    "Aplicação que usa o modelo final do projeto — **Kernel SVM + SMOTE** "
    "— escolhido por ser o de menor custo total na análise de "
    "custo-benefício, treinado com as **5 variáveis mais importantes** "
    "(Permutation Importance) identificadas no notebook `FicheiroFinal.ipynb`."
)

st.divider()

JOB_ROLES = [
    "Data Scientist", "Software Engineer", "Senior Software Engineer",
    "Machine Learning Engineer", "Manager", "Analytics Manager",
    "Engineering Manager", "HR Manager", "HR Business Partner",
    "HR Executive", "Sales Executive", "Sales Representative", "Recruiter",
]

BUSINESS_TRAVEL_MAPPING = {
    "No Travel": 0,
    "Some Travel": 1,
    "Frequent Traveller": 2,
}

# As 5 features selecionadas pelo Permutation Importance
SELECTED_FEATURES = [
    "YearsAtCompany",
    "YearsSinceLastPromotion",
    "BusinessTravel",
    "OverTime",
    "JobRole",
]

# Features numéricas dentro das 5 selecionadas
NUMERICAL_IN_SELECTION = ["YearsAtCompany", "YearsSinceLastPromotion"]

# Features categóricas dentro das 5 selecionadas (excluindo BusinessTravel que é ordinal)
CATEGORICAL_IN_SELECTION = ["OverTime", "JobRole"]

# ---------------------------------------------------------------------------
# Formulário
# ---------------------------------------------------------------------------
st.subheader("Dados do trabalhador")

years_at_company = st.number_input(
    "Anos na empresa (YearsAtCompany)", min_value=0, max_value=100, value=3
)

years_since_promotion = st.number_input(
    "Anos desde a última promoção (YearsSinceLastPromotion)", min_value=0, max_value=100, value=1
)

business_travel = st.selectbox(
    "Frequência de viagens (BusinessTravel)", ["No Travel", "Some Travel", "Frequent Traveller"]
)

overtime = st.selectbox("Faz horas extra (OverTime)", ["No", "Yes"])

job_role = st.selectbox("Função (JobRole)", JOB_ROLES)

st.divider()

# ---------------------------------------------------------------------------
# Previsão
# ---------------------------------------------------------------------------
if st.button("Prever Attrition", type="primary"):

    try:
        artefacto = joblib.load("clf_attrition.pkl")
    except FileNotFoundError:
        st.error("Ficheiro `clf_attrition.pkl` não encontrado. Certifica-te de que está na mesma pasta da app.")
        st.stop()

    sc = artefacto["sc"]
    ct = artefacto["ct"]
    model = artefacto["model"]

    # ------------------------------------------------------------------
    # 1. Construir o registo com TODAS as colunas esperadas pelo pipeline
    #    (sc e ct foram ajustados ao X completo no notebook)
    # ------------------------------------------------------------------
    feature_columns = artefacto["feature_columns"]

    # Preenche tudo com zeros / valores neutros; só as 5 que interessam
    # têm de ter o valor real — o modelo final usa só essas 5 features,
    # mas o sc/ct precisam de receber o DataFrame com a estrutura completa.
    row = {col: 0 for col in feature_columns}
    row["YearsAtCompany"] = years_at_company
    row["YearsSinceLastPromotion"] = years_since_promotion
    row["BusinessTravel"] = business_travel   # string — será mapeada a seguir
    row["OverTime"] = overtime
    row["JobRole"] = job_role

    # Preenche colunas de texto que o ct espera com um valor válido
    # (evita erros de OneHotEncoder com unknown categories)
    TEXT_DEFAULTS = {
        "Gender": "Male",
        "Department": "Technology",
        "State": "California",
        "Ethnicity": "White",
        "EducationField": "Computer Science",
        "MaritalStatus": "Single",
        "JobSatisfaction": "High",
        "RelationshipSatisfaction": "High",
        "WorkLifeBalance": "Good",
        "SelfRating": "Meets Expectation",
        "ManagerRating": "Meets Expectation",
    }
    for col, val in TEXT_DEFAULTS.items():
        if col in row:
            row[col] = val

    X_input = pd.DataFrame([row], columns=feature_columns)

    # ------------------------------------------------------------------
    # 2. Pré-processamento idêntico ao notebook
    # ------------------------------------------------------------------
    numerical_features = artefacto["numerical_features"]
    mapping            = artefacto["businesstravel_mapping"]

    # 2.1 Escalar variáveis numéricas
    X_input[numerical_features] = sc.transform(X_input[numerical_features])

    # 2.2 Mapear BusinessTravel (ordinal)
    X_input["BusinessTravel"] = X_input["BusinessTravel"].str.strip().map(mapping)

    # 2.3 One-hot encoding + passthrough
    X_proc = ct.transform(X_input)
    col_names = ct.get_feature_names_out()
    X_proc_df = pd.DataFrame(X_proc, columns=col_names)

    # ------------------------------------------------------------------
    # 3. Filtrar apenas as 5 features usadas no treino do modelo final
    #    O artefacto deve conter 'selected_features'; se não contiver,
    #    tentamos reconstruir a partir do nome das colunas.
    # ------------------------------------------------------------------
    if "selected_features" in artefacto:
        selected = artefacto["selected_features"]
        X_final = X_proc_df[selected]
    else:
        # Fallback: procura colunas que correspondam às 5 features
        # (depois de encoding, os nomes têm prefixo encoder__ ou remainder__)
        keywords = ["YearsAtCompany", "YearsSinceLastPromotion",
                    "BusinessTravel", "OverTime", "JobRole"]
        selected = [c for c in col_names if any(k in c for k in keywords)]
        X_final = X_proc_df[selected]

    # ------------------------------------------------------------------
    # 4. Previsão
    # ------------------------------------------------------------------
    prediction  = model.predict(X_final)[0]
    probability = model.predict_proba(X_final)[0][1]

    st.subheader("Resultado")

    if prediction == 1:
        st.error(
            f"Risco de abandono (Attrition = Yes) — probabilidade estimada: {probability:.1%}"
        )
        st.write(
            "Recomenda-se avaliar medidas de retenção (ex.: revisão salarial, "
            "promoção, formação ou ajuste de carga de trabalho), sobretudo se "
            "este for um trabalhador de elevado desempenho."
        )
    else:
        st.success(
            f"Baixo risco de abandono (Attrition = No) — probabilidade de saída: {probability:.1%}"
        )

    st.caption(
        "Nota: modelo treinado apenas com as 5 variáveis mais relevantes "
        "(Permutation Importance) e balanceado com SMOTE — combinação "
        "identificada como a de menor custo total na análise de "
        "custo-benefício do projeto."
    )

# streamlit run app_attrition.py