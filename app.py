
import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Breast MRI Classification",
    page_icon="🩺",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "best_cnn_lstm_v2.keras"
)

CLASS_NAMES = ["ACR2", "ACR3", "ACR4", "ACR5"]

EXPECTED_SHAPE = (8, 311, 227, 1)

LAST_CONV_LAYER_NAME = "time_distributed_14"


# ============================================================
# 2. CHARGEMENT DU MODELE CNN-LSTM
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    return model


# ============================================================
# 3. CONSTRUCTION DU MODELE GRAD-CAM
# ============================================================

@st.cache_resource
def load_gradcam_model():

    model = load_model()

    try:
        last_conv_layer = model.get_layer(
            LAST_CONV_LAYER_NAME
        )

    except ValueError:
        raise ValueError(
            f"La couche {LAST_CONV_LAYER_NAME} "
            "est introuvable dans le modèle."
        )

    gradcam_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[
            last_conv_layer.output,
            model.output
        ]
    )

    return gradcam_model


# ============================================================
# 4. CALCUL GRAD-CAM
# ============================================================

def compute_gradcam(
    sequence,
    gradcam_model,
    class_index=None
):

    sequence = tf.convert_to_tensor(
        sequence,
        dtype=tf.float32
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = gradcam_model(
            sequence,
            training=False
        )

        # Choisir la classe prédite
        if class_index is None:

            class_index = tf.argmax(
                predictions[0]
            )

        # Score de la classe sélectionnée
        class_score = predictions[:, class_index]

    # Calcul des gradients
    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise ValueError(
            "Impossible de calculer les gradients Grad-CAM."
        )

    # Moyenne des gradients sur les dimensions spatiales
    weights = tf.reduce_mean(
        gradients,
        axis=(2, 3),
        keepdims=True
    )

    # Combinaison pondérée des activations
    cam = tf.reduce_sum(
        weights * conv_outputs,
        axis=-1
    )

    # Garder les activations positives
    cam = tf.nn.relu(cam)

    # Normalisation indépendante pour chaque phase
    cam_min = tf.reduce_min(
        cam,
        axis=(2, 3),
        keepdims=True
    )

    cam_max = tf.reduce_max(
        cam,
        axis=(2, 3),
        keepdims=True
    )

    cam = (
        cam - cam_min
    ) / (
        cam_max - cam_min + 1e-8
    )

    return cam.numpy()[0]


# ============================================================
# 5. CHARGEMENT ET VERIFICATION DE LA SEQUENCE
# ============================================================

def load_sequence(uploaded_file):

    sequence = np.load(
        uploaded_file,
        allow_pickle=False
    ).astype(np.float32)

    # Vérification de la forme
    if sequence.shape != EXPECTED_SHAPE:

        raise ValueError(
            f"Forme incorrecte : {sequence.shape}. "
            f"Forme attendue : {EXPECTED_SHAPE}."
        )

    # Vérification des valeurs
    if not np.all(np.isfinite(sequence)):

        raise ValueError(
            "La séquence contient des valeurs invalides."
        )

    # Vérification de la normalisation
    if sequence.min() < 0 or sequence.max() > 1:

        raise ValueError(
            "Les valeurs doivent être normalisées entre 0 et 1."
        )

    return sequence


# ============================================================
# 6. INTERFACE PRINCIPALE
# ============================================================

st.title("🩺 Breast MRI Classification")

st.subheader(
    "Classification des séquences IRM mammaires"
)

st.info(
    "Cette application utilise un modèle CNN-LSTM "
    "pour analyser 8 phases IRM et prédire une classe ACR."
)

st.warning(
    "Outil expérimental à usage académique uniquement. "
    "Les résultats ne constituent pas un diagnostic médical."
)

st.markdown("---")


# ============================================================
# 7. IMPORTATION DE LA SEQUENCE
# ============================================================

st.header("1. Charger une séquence IRM")

st.write(
    "Sélectionnez un fichier .npy contenant "
    "les 8 phases IRM W0 à W7."
)

uploaded_file = st.file_uploader(
    "Importer une séquence IRM",
    type=["npy"]
)


if uploaded_file is not None:

    try:

        # Chargement de la séquence
        sequence = load_sequence(uploaded_file)

        st.success(
            f"Séquence {uploaded_file.name} chargée correctement !"
        )

        st.write(
            f"Forme de la séquence : {sequence.shape}"
        )

        # ====================================================
        # 8. VISUALISATION DES PHASES
        # ====================================================

        st.markdown("---")

        st.header("2. Visualisation des 8 phases")

        columns = st.columns(4)

        for i in range(8):

            with columns[i % 4]:

                st.image(
                    sequence[i, :, :, 0],
                    caption=f"Phase W{i}",
                    use_container_width=True,
                    clamp=True
                )

        # ====================================================
        # 9. CLASSIFICATION
        # ====================================================

        st.markdown("---")

        st.header("3. Classification CNN-LSTM")

        if st.button(
            "Lancer la classification",
            type="primary"
        ):

            # Ajouter la dimension batch
            input_sequence = np.expand_dims(
                sequence,
                axis=0
            )

            # =================================================
            # 10. PREDICTION
            # =================================================

            with st.spinner(
                "Chargement du modèle et analyse de la séquence..."
            ):

                model = load_model()

                probabilities = model.predict(
                    input_sequence,
                    verbose=0
                )[0]

                predicted_index = int(
                    np.argmax(probabilities)
                )

                predicted_class = CLASS_NAMES[
                    predicted_index
                ]

            # =================================================
            # 11. AFFICHAGE DES RESULTATS
            # =================================================

            st.markdown("---")

            st.header("Résultats de la classification")

            st.success(
                f"Classe prédite : {predicted_class}"
            )

            st.metric(
                "Score de la classe prédite",
                f"{probabilities[predicted_index] * 100:.2f}%"
            )

            st.subheader(
                "Probabilités par classe"
            )

            for i, class_name in enumerate(CLASS_NAMES):

                score = float(probabilities[i])

                st.write(
                    f"**{class_name} : {score * 100:.2f}%**"
                )

                st.progress(score)

            st.caption(
                "Les probabilités sont des estimations du modèle "
                "et ne constituent pas une certitude clinique."
            )

            # =================================================
            # 12. EXPLAINABILITY - GRAD-CAM
            # =================================================

            st.markdown("---")

            st.header(
                "4. Explainability - Grad-CAM"
            )

            st.write(
                "Grad-CAM permet de visualiser les régions "
                "des images qui contribuent à la prédiction "
                "du modèle."
            )

            with st.spinner(
                "Génération des cartes Grad-CAM..."
            ):

                gradcam_model = load_gradcam_model()

                heatmaps = compute_gradcam(
                    input_sequence,
                    gradcam_model,
                    class_index=predicted_index
                )

            st.success(
                "Cartes Grad-CAM générées avec succès !"
            )

            st.subheader(
                "Visualisation des 8 cartes de chaleur"
            )

            columns = st.columns(4)

            for i in range(8):

                # Image originale
                original_image = sequence[
                    i, :, :, 0
                ]

                # Redimensionnement de la heatmap
                heatmap = tf.image.resize(
                    heatmaps[i][..., np.newaxis],
                    (311, 227)
                ).numpy().squeeze()

                # Création de la figure
                fig, ax = plt.subplots(
                    figsize=(4, 4)
                )

                ax.imshow(
                    original_image,
                    cmap="gray"
                )

                ax.imshow(
                    heatmap,
                    cmap="jet",
                    alpha=0.4,
                    vmin=0,
                    vmax=1
                )

                ax.set_title(
                    f"Phase W{i}"
                )

                ax.axis("off")

                with columns[i % 4]:

                    st.pyplot(
                        fig,
                        use_container_width=True
                    )

                plt.close(fig)

            st.caption(
                "Les zones colorées représentent les régions "
                "qui contribuent à la prédiction du modèle. "
                "Grad-CAM ne détecte pas nécessairement des lésions "
                "et ne constitue pas une interprétation clinique."
            )

            # =================================================
            # 13. EXPLICATION DE LA PREDICTION
            # =================================================

            st.markdown("---")

            st.header(
                "5. Explication de la prédiction"
            )

            best_score = float(
                probabilities[predicted_index]
            ) * 100

            st.subheader(
                "Pourquoi cette classe a-t-elle été prédite ?"
            )

            st.write(
                f"Le modèle CNN-LSTM a prédit la classe "
                f"**{predicted_class}**, avec un score estimé "
                f"de **{best_score:.2f}%**."
            )

            # Comparaison des classes
            st.subheader(
                "Comparaison des classes"
            )

            sorted_indices = np.argsort(
                probabilities
            )[::-1]

            for index in sorted_indices:

                st.write(
                    f"- **{CLASS_NAMES[index]}** : "
                    f"{probabilities[index] * 100:.2f}%"
                )

            # Interprétation visuelle
            st.subheader(
                "Interprétation visuelle"
            )

            st.write(
                "Les cartes Grad-CAM permettent de visualiser "
                "les régions des images qui contribuent positivement "
                "à la prédiction de la classe sélectionnée."
            )

            st.write(
                "L'analyse porte sur les 8 phases IRM "
                "de la séquence, de W0 à W7."
            )

            # Limites de l'explication
            st.info(
                "Les zones colorées représentent les contributions "
                "des caractéristiques visuelles à la décision du modèle. "
                "Elles ne constituent pas une détection de lésions "
                "ni une preuve de pathologie."
            )

            st.warning(
                "Cette prédiction est expérimentale et ne constitue "
                "pas un diagnostic médical."
            )

    except Exception as e:

        st.error(
            f"Une erreur est survenue : {e}"
        )

else:

    st.info(
        "Veuillez importer un fichier .npy pour commencer."
    )


# ============================================================
# 14. FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Breast MRI Classification | CNN-LSTM V2 | "
    "Academic Research Project"
)
