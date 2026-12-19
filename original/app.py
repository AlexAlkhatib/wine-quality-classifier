# ============================================================
# 🍷 WINE QUALITY PREDICTOR
# Application de prédiction de la qualité du vin avec TensorFlow
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import io
import tempfile
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ============================================================
# 1. CONFIGURATION DE LA PAGE
# ============================================================

st.set_page_config(
    page_title="Wine Quality Predictor",
    page_icon="🍷",
    layout="wide"
)

st.title("🍷 Wine Quality Predictor")

st.markdown("""
Bienvenue dans **Wine Quality Predictor** !

Cette application utilise un réseau de neurones pour prédire
la qualité d'un vin à partir de ses caractéristiques physico-chimiques.
""")


# ============================================================
# 2. CHARGEMENT ET NETTOYAGE DES DONNÉES
# ============================================================

@st.cache_data
def load_data(file_bytes):

    # Charger le fichier CSV
    df = pd.read_csv(io.BytesIO(file_bytes))

    # Vérifier la présence de la variable cible
    if "quality" not in df.columns:
        raise ValueError(
            "Le dataset doit contenir une colonne appelée 'quality'."
        )

    # Remplacer les valeurs manquantes
    df = df.replace(["", " ", "NULL"], np.nan)

    # Convertir la qualité en valeur numérique
    df["quality"] = pd.to_numeric(df["quality"], errors="coerce")

    # Supprimer les lignes sans qualité
    df = df.dropna(subset=["quality"]).copy()

    if df.empty:
        raise ValueError("Aucune donnée exploitable dans le dataset.")

    # Supprimer les colonnes entièrement vides
    df = df.dropna(axis=1, how="all")

    # Séparer les variables numériques et catégorielles
    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = df.select_dtypes(exclude=np.number).columns.tolist()

    # Remplacer les valeurs manquantes numériques par la médiane
    for col in numeric_columns:
        if col != "quality":
            df[col] = df[col].fillna(df[col].median())

    # Remplacer les valeurs manquantes catégorielles par la valeur la plus fréquente
    for col in categorical_columns:
        mode = df[col].mode()
        if not mode.empty:
            df[col] = df[col].fillna(mode.iloc[0])
        else:
            df[col] = df[col].fillna("Inconnu")

    return df


# ============================================================
# 3. PRÉPARATION DES DONNÉES
# ============================================================

def prepare_data(df):

    # Séparer les variables explicatives et la cible
    X = df.drop(columns=["quality"]).copy()
    y = df["quality"].copy()

    # Encoder les variables catégorielles (exemple : type de vin)
    X = pd.get_dummies(X, drop_first=False)

    # Mémoriser les noms des colonnes pour les futures prédictions
    feature_columns = X.columns.tolist()

    # Normaliser les variables
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Encoder les classes de qualité
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    return X_scaled, y_encoded, scaler, encoder, feature_columns


# ============================================================
# 4. ENTRAÎNEMENT DU RÉSEAU DE NEURONES
# ============================================================

@st.cache_resource
def train_model(file_bytes):

    # Charger le dataset
    df = load_data(file_bytes)

    # Préparer les données
    X, y, scaler, encoder, feature_columns = prepare_data(df)

    # Vérifier qu'il existe plusieurs classes
    if len(encoder.classes_) < 2:
        raise ValueError(
            "Le dataset doit contenir au moins deux classes de qualité."
        )

    # Séparation entraînement / test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Définir le réseau de neurones
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(X_train.shape[1],)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(
            len(encoder.classes_),
            activation="softmax"
        )
    ])

    # Compiler le modèle
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["sparse_categorical_accuracy"]
    )

    # Arrêter l'entraînement si la validation ne s'améliore plus
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    # Entraîner le modèle
    history = model.fit(
        X_train,
        y_train,
        epochs=25,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stopping],
        verbose=0
    )

    # Évaluer le modèle sur les données de test
    test_loss, test_accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    # Prédictions
    probabilities = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)

    # Calculer les métriques
    accuracy = accuracy_score(y_test, y_pred)

    # Matrice de confusion
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(len(encoder.classes_))
    )

    # Rapport de classification
    report = classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(encoder.classes_)),
        target_names=[str(c) for c in encoder.classes_],
        zero_division=0
    )

    return (
        df,
        model,
        scaler,
        encoder,
        feature_columns,
        history,
        X_test,
        y_test,
        y_pred,
        accuracy,
        test_loss,
        cm,
        report
    )


# ============================================================
# 5. IMPORTATION DU DATASET
# ============================================================

st.sidebar.header("📂 Importation des données")

uploaded_file = st.sidebar.file_uploader(
    "Importer winequality.csv",
    type=["csv"]
)

if uploaded_file is None:

    st.info(
        "Veuillez importer votre fichier winequality.csv "
        "dans la barre latérale pour commencer."
    )

    st.stop()


# ============================================================
# 6. ENTRAÎNEMENT DU MODÈLE
# ============================================================

try:

    file_bytes = uploaded_file.getvalue()

    with st.spinner("Chargement des données et entraînement du réseau de neurones..."):

        (
            dataset,
            model,
            scaler,
            encoder,
            feature_columns,
            history,
            X_test,
            y_test,
            y_pred,
            accuracy,
            test_loss,
            cm,
            report
        ) = train_model(file_bytes)

except Exception as e:

    st.error(f"Une erreur est survenue : {e}")
    st.stop()


# ============================================================
# 7. MENU DE NAVIGATION
# ============================================================

st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Accueil",
        "Exploration des données",
        "Visualisations",
        "Performance du modèle",
        "Prédiction de la qualité",
        "Téléchargement"
    ],
    key="main_navigation"
)


# ============================================================
# 8. ACCUEIL
# ============================================================

if menu == "Accueil":

    st.header("🏠 Tableau de bord")

    # Indicateurs principaux
    col1, col2, col3 = st.columns(3)

    col1.metric("Nombre de vins", len(dataset))
    col2.metric("Nombre de caractéristiques", len(feature_columns))
    col3.metric("Nombre de classes", dataset["quality"].nunique())

    st.markdown("---")

    st.subheader("Présentation du projet")

    st.write("""
    Le but de ce projet est de prédire la qualité d'un vin
    à partir de ses caractéristiques physico-chimiques.

    Le modèle utilise un réseau de neurones artificiels
    composé de :

    - Une couche d'entrée.
    - Une couche cachée de 128 neurones avec activation ReLU.
    - Une couche Dropout de 30 %.
    - Une couche de sortie Softmax pour prédire la classe de qualité.

    Les données sont normalisées avant l'entraînement.
    """)

    st.info(
        "Le modèle prédit une classe de qualité présente dans le dataset. "
        "Il ne réalise pas une évaluation officielle ou une dégustation du vin."
    )


# ============================================================
# 9. EXPLORATION DES DONNÉES
# ============================================================

elif menu == "Exploration des données":

    st.header("🔎 Exploration des données")

    col1, col2 = st.columns(2)

    col1.metric("Nombre de lignes", dataset.shape[0])
    col2.metric("Nombre de colonnes", dataset.shape[1])

    st.subheader("Aperçu du dataset")

    st.dataframe(
        dataset.head(10),
        use_container_width=True
    )

    st.subheader("Types des variables")

    info_df = pd.DataFrame({
        "Colonne": dataset.columns,
        "Type": dataset.dtypes.astype(str).values
    })

    st.dataframe(info_df, use_container_width=True)

    st.subheader("Statistiques descriptives")

    st.dataframe(
        dataset.describe(include="all").T,
        use_container_width=True
    )

    st.subheader("Valeurs manquantes")

    missing = dataset.isna().sum().reset_index()
    missing.columns = ["Colonne", "Valeurs manquantes"]

    st.dataframe(
        missing,
        use_container_width=True
    )


# ============================================================
# 10. VISUALISATIONS
# ============================================================

elif menu == "Visualisations":

    st.header("📊 Visualisations")

    # Distribution de la qualité
    st.subheader("Distribution de la qualité des vins")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.countplot(
        data=dataset,
        x="quality",
        hue="quality",
        legend=False,
        ax=ax
    )

    ax.set_xlabel("Qualité")
    ax.set_ylabel("Nombre de vins")

    st.pyplot(fig)
    plt.close(fig)

    # Répartition des types de vin
    if "type" in dataset.columns:

        st.subheader("Répartition des types de vin")

        fig, ax = plt.subplots(figsize=(7, 4))

        dataset["type"].value_counts().plot.pie(
            autopct="%1.1f%%",
            ax=ax
        )

        ax.set_ylabel("")

        st.pyplot(fig)
        plt.close(fig)

    # Corrélations
    st.subheader("Corrélation des caractéristiques avec la qualité")

    numeric_data = dataset.select_dtypes(include=np.number)

    correlations = numeric_data.corrwith(
        dataset["quality"]
    ).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5))

    correlations.drop("quality", errors="ignore").plot.bar(ax=ax)

    ax.set_xlabel("Caractéristiques")
    ax.set_ylabel("Corrélation avec la qualité")
    ax.tick_params(axis="x", rotation=45)

    st.pyplot(fig)
    plt.close(fig)

    # Matrice de corrélation
    st.subheader("Matrice de corrélation")

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        numeric_data.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)


# ============================================================
# 11. PERFORMANCE DU MODÈLE
# ============================================================

elif menu == "Performance du modèle":

    st.header("🤖 Performance du réseau de neurones")

    col1, col2 = st.columns(2)

    col1.metric(
        "Accuracy sur le test",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "Test Loss",
        f"{test_loss:.4f}"
    )

    st.markdown("---")

    # Courbes d'apprentissage
    st.subheader("Évolution de l'entraînement")

    history_df = pd.DataFrame(history.history)
    history_df["Epoch"] = range(1, len(history_df) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    axes[0].plot(
        history_df["Epoch"],
        history_df["loss"],
        label="Training Loss"
    )

    axes[0].plot(
        history_df["Epoch"],
        history_df["val_loss"],
        label="Validation Loss"
    )

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(
        history_df["Epoch"],
        history_df["sparse_categorical_accuracy"],
        label="Training Accuracy"
    )

    axes[1].plot(
        history_df["Epoch"],
        history_df["val_sparse_categorical_accuracy"],
        label="Validation Accuracy"
    )

    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # Matrice de confusion
    st.subheader("Matrice de confusion")

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=encoder.classes_,
        yticklabels=encoder.classes_,
        ax=ax
    )

    ax.set_xlabel("Qualité prédite")
    ax.set_ylabel("Qualité réelle")

    st.pyplot(fig)
    plt.close(fig)

    # Rapport de classification
    st.subheader("Rapport de classification")

    st.code(report)


# ============================================================
# 12. PRÉDICTION D'UN NOUVEAU VIN
# ============================================================

elif menu == "Prédiction de la qualité":

    st.header("🍷 Prédire la qualité d'un vin")

    st.write("""
    Renseignez les caractéristiques physico-chimiques du vin
    pour obtenir une prédiction.
    """)

    # Identifier les colonnes numériques et catégorielles
    feature_df = dataset.drop(columns=["quality"])

    numeric_columns = feature_df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = feature_df.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    with st.form("wine_prediction_form"):

        st.subheader("Caractéristiques du vin")

        new_values = {}

        # Afficher les champs numériques
        numeric_inputs = st.columns(2)

        for i, col in enumerate(numeric_columns):

            default_value = float(feature_df[col].median())

            with numeric_inputs[i % 2]:

                new_values[col] = st.number_input(
                    col,
                    value=default_value,
                    format="%.4f"
                )

        # Afficher les champs catégoriels
        for col in categorical_columns:

            categories = sorted(
                feature_df[col].dropna().astype(str).unique().tolist()
            )

            if categories:

                new_values[col] = st.selectbox(
                    col,
                    categories
                )

        submitted = st.form_submit_button(
            "🔍 Prédire la qualité",
            use_container_width=True
        )

    if submitted:

        # Construire le nouveau vin
        new_wine = pd.DataFrame([new_values])

        # Encoder les variables catégorielles comme à l'entraînement
        new_wine = pd.get_dummies(
            new_wine,
            drop_first=False
        )

        # Aligner les colonnes avec celles utilisées à l'entraînement
        new_wine = new_wine.reindex(
            columns=feature_columns,
            fill_value=0
        )

        # Normaliser les données
        new_wine_scaled = scaler.transform(new_wine)

        # Obtenir les probabilités
        probabilities = model.predict(
            new_wine_scaled,
            verbose=0
        )[0]

        # Classe prédite
        predicted_index = int(np.argmax(probabilities))
        predicted_quality = encoder.inverse_transform(
            [predicted_index]
        )[0]

        confidence = float(probabilities[predicted_index])

        st.markdown("---")

        st.subheader("Résultat de la prédiction")

        st.success(
            f"Qualité prédite : {predicted_quality}"
        )

        st.metric(
            "Confiance du modèle pour cette classe",
            f"{confidence * 100:.2f}%"
        )

        st.progress(confidence)

        # Afficher les probabilités de toutes les classes
        st.subheader("Probabilités par classe")

        probability_df = pd.DataFrame({
            "Qualité": encoder.classes_,
            "Probabilité (%)": probabilities * 100
        })

        st.dataframe(
            probability_df,
            use_container_width=True
        )

        st.caption(
            "La confiance affichée correspond à la probabilité estimée "
            "par le réseau de neurones. Elle ne garantit pas la qualité "
            "réelle du vin."
        )


# ============================================================
# 13. TÉLÉCHARGEMENT
# ============================================================

elif menu == "Téléchargement":

    st.header("📥 Télécharger les fichiers")

    # Télécharger le dataset nettoyé
    st.subheader("Dataset nettoyé")

    csv_data = dataset.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Télécharger le dataset CSV",
        data=csv_data,
        file_name="winequality_cleaned.csv",
        mime="text/csv"
    )

    st.markdown("---")

    # Télécharger le modèle TensorFlow
    st.subheader("Modèle TensorFlow")

    if st.button("Préparer le modèle à télécharger"):

        # Sauvegarder temporairement le modèle au format Keras
        with tempfile.TemporaryDirectory() as temp_dir:

            model_path = os.path.join(
                temp_dir,
                "wine_quality_model.keras"
            )

            model.save(model_path)

            with open(model_path, "rb") as f:
                model_bytes = f.read()

        st.download_button(
            label="Télécharger le modèle .keras",
            data=model_bytes,
            file_name="wine_quality_model.keras",
            mime="application/octet-stream"
        )