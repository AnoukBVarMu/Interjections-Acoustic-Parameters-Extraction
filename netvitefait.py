import pandas as pd
import os

# --- CONFIGURATION ---
# Assure-toi que ce script est dans le même dossier que ton fichier CSV
FICHIER_RESULTATS = "donnees_acoustiques.csv"

FICHIERS_A_SUPPRIMER = [
    "FR_1175287_F_Disgust_VInt.wav",
    "FR_1175293_F_Competition_VInt.wav",
    "FR_1175330_F_Pain_VInt.wav",
    "EN_846972_F_Relief_2_VV.wav",
    "EN_846972_F_Grief_6_VV.wav",
    "EN_846972_F_Grief_4_VV.wav",
    "EN_846972_F_Grief_2_VV.wav",
    "EN_846972_F_Grief_1_VV.wav"
]

def nettoyer_tableau():
    if not os.path.exists(FICHIER_RESULTATS):
        print(f"❌ Le fichier {FICHIER_RESULTATS} est introuvable.")
        return

    # Chargement du tableau
    df = pd.read_csv(FICHIER_RESULTATS)
    taille_initiale = len(df)
    
    print(f"📊 Taille du tableau avant nettoyage : {taille_initiale} lignes.")

    # On conserve uniquement les lignes dont le nom n'est PAS dans la liste
    df_propre = df[~df['fichier'].isin(FICHIERS_A_SUPPRIMER)]
    
    taille_finale = len(df_propre)
    lignes_supprimees = taille_initiale - taille_finale

    # Sauvegarde
    df_propre.to_csv(FICHIER_RESULTATS, index=False)
    
    print(f"🗑️ {lignes_supprimees} ligne(s) ont été supprimées avec succès.")
    print(f"✨ Taille du tableau après nettoyage : {taille_finale} lignes.")

    # Petite vérification si certains fichiers de la liste n'étaient pas dans le CSV
    if lignes_supprimees < len(FICHIERS_A_SUPPRIMER):
        fichiers_trouves = df[df['fichier'].isin(FICHIERS_A_SUPPRIMER)]['fichier'].tolist()
        manquants = set(FICHIERS_A_SUPPRIMER) - set(fichiers_trouves)
        print("\n⚠️ Note : Certains fichiers de ta liste n'étaient déjà plus dans le CSV :")
        for m in manquants:
            print(f"  - {m}")

if __name__ == "__main__":
    nettoyer_tableau()