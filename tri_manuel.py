
import os
import shutil
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import sys

# --- CONFIGURATION DES DOSSIERS ---
# Le dossier où se trouvent tous les fichiers à trier actuellement
SOURCE_DIR = "/Users/anouk/Desktop/Boulot/Stages/Stage Humans/Interjections/projet_stage/resultats/1_VERBAL/EN Cuts & Fiables"

# Création des sous-dossiers de destination
DIR_RETOUCHER = os.path.join(SOURCE_DIR, "A_Retoucher")
DIR_OK = os.path.join(SOURCE_DIR, "OK_Verbal")
DIR_NON_VERBAL = os.path.join(SOURCE_DIR, "Non_Verbal_A_Ecarter")

# On s'assure que les dossiers de destination existent
for dossier in [DIR_RETOUCHER, DIR_OK, DIR_NON_VERBAL]:
    os.makedirs(dossier, exist_ok=True)

def jouer_audio(chemin):
    """Joue l'audio en arrière-plan (spécifique macOS)"""
    os.system(f"afplay '{chemin}' &")

def trier_corpus():
    # On liste uniquement les fichiers .wav qui sont directement dans le dossier source
    fichiers = sorted([f for f in os.listdir(SOURCE_DIR) if f.endswith(".wav")])
    total = len(fichiers)
    
    if total == 0:
        print("🎉 Tous les fichiers ont été triés ! Le dossier source est vide.")
        return

    print(f"🚀 Début du triage : {total} fichiers restants.")

    for i, nom in enumerate(fichiers, 1):
        chemin_source = os.path.join(SOURCE_DIR, nom)
        
        try:
            y, sr = librosa.load(chemin_source, sr=None)
        except Exception as e:
            print(f"⚠️ Erreur de lecture sur {nom} : {e}")
            continue

        print(f"\n📁 [{i}/{total}] Fichier en cours : {nom}")
        
        # --- AFFICHAGE GRAPHIQUE ---
        plt.ion()
        fig, ax = plt.subplots(2, 1, figsize=(12, 7))
        
        # 1. Forme d'onde
        librosa.display.waveshow(y, sr=sr, ax=ax[0], alpha=0.6)
        ax[0].set_title(f"Fichier : {nom} | Durée : {len(y)/sr:.2f}s")
        
        # 2. Spectrogramme
        S = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
        librosa.display.specshow(S, x_axis='time', y_axis='hz', sr=sr, ax=ax[1], cmap='magma')
        
        plt.tight_layout()
        plt.show(block=False) # Permet au terminal de continuer à tourner

        # Première lecture automatique
        jouer_audio(chemin_source)

        # --- MENU DE TRI ---
        while True:
            choix = input("Choix -> [a] À retoucher (clics) | [b] OK | [c] Non-Verbal | [r] Rejouer | [q] Quitter : ").lower()
            
            if choix == 'r':
                jouer_audio(chemin_source)
                continue
            elif choix == 'q':
                print("👋 Arrêt de la session de tri.")
                plt.close('all')
                sys.exit()
            elif choix == 'a':
                destination = os.path.join(DIR_RETOUCHER, nom)
                statut = "🛠️ À RETOUCHER"
                break
            elif choix == 'b':
                destination = os.path.join(DIR_OK, nom)
                statut = "✅ OK"
                break
            elif choix == 'c':
                destination = os.path.join(DIR_NON_VERBAL, nom)
                statut = "👽 NON-VERBAL"
                break
            else:
                print("❌ Touche non reconnue. Réessaie.")

        # On ferme le graphique actuel
        plt.close(fig)
        
        # On déplace physiquement le fichier
        shutil.move(chemin_source, destination)
        print(f"--> Déplacé vers : {statut}")

if __name__ == "__main__":
    trier_corpus()