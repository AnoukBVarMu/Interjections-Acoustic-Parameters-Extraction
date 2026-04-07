import os
import librosa
import numpy as np
import shutil
import time
import sys

# --- CONFIGURATION ---
SOURCE_DIR = "/Users/anouk/Desktop/Boulot/Stages/Stage Humans/Interjections/projet_stage/resultats/1_VERBAL/FR Cuts & Fiables"
TRAITES_DIR = "/Users/anouk/Desktop/Boulot/Stages/Stage Humans/Interjections/projet_stage/resultats/1_VERBAL/FR_Traites"
MAIN_DIR = "/Users/anouk/Desktop/Boulot/Stages/Stage Humans/Interjections/projet_stage/resultats/1_VERBAL/FR Main"

os.makedirs(MAIN_DIR, exist_ok=True)

def jouer_comparaison(chemin_orig, chemin_mod):
    """Joue l'original puis le modifié"""
    print("🔈 Lecture : ORIGINAL...")
    os.system(f"afplay '{chemin_orig}'")
    time.sleep(0.5)
    print("🔊 Lecture : MODIFIÉ...")
    os.system(f"afplay '{chemin_mod}'")

def sont_differents(chemin1, chemin2):
    """Vérifie si le fichier a réellement été modifié (contenu audio)"""
    try:
        y1, _ = librosa.load(chemin1, sr=None)
        y2, _ = librosa.load(chemin2, sr=None)
        if len(y1) != len(y2): return True
        return not np.array_equal(y1, y2)
    except:
        return False

def inspecter_modifications():
    fichiers = sorted([f for f in os.listdir(TRAITES_DIR) if f.endswith(".wav")])
    modifies = []

    print("🔍 Recherche des fichiers modifiés (veuillez patienter)...")
    for nom in fichiers:
        c_orig = os.path.join(SOURCE_DIR, nom)
        c_mod = os.path.join(TRAITES_DIR, nom)
        if os.path.exists(c_orig) and sont_differents(c_orig, c_mod):
            modifies.append(nom)

    total = len(modifies)
    if total == 0:
        print("✅ Aucun fichier modifié détecté par rapport aux originaux.")
        return

    print(f"🎯 {total} fichiers modifiés à contrôler.\n")

    for idx, nom in enumerate(modifies, 1):
        c_orig = os.path.join(SOURCE_DIR, nom)
        c_mod = os.path.join(TRAITES_DIR, nom)
        
        print(f"📂 [{idx}/{total}] : {nom}")
        jouer_comparaison(c_orig, c_mod)

        while True:
            ans = input("Verdict -> [o] OK (Garder) | [n] KO (Rejeter) | [r] Rejouer | [q] Quitter : ").lower()
            
            if ans == 'r':
                jouer_comparaison(c_orig, c_mod)
                continue
            
            if ans == 'q':
                sys.exit()
            
            if ans == 'n':
                # On retire de Traites
                os.remove(c_mod)
                # On place l'original dans FR Main
                shutil.copy(c_orig, os.path.join(MAIN_DIR, nom))
                print(f"❌ Rejeté. Original déplacé vers FR Main.")
                break
            
            if ans == 'o':
                print(f"✅ Validé.")
                break

    print("\n" + "═"*40)
    print("🏆 Session de contrôle terminée !")
    print(f"📁 Fichiers sains restant dans FR_Traites.")
    print(f"📁 Fichiers problématiques (originaux) dans FR Main.")

if __name__ == "__main__":
    inspecter_modifications()