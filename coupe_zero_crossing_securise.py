import os
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
import sys

# --- CONFIGURATION DES DOSSIERS ---
DIR_RETOUCHER = "/Users/anouk/Desktop/Boulot/Stages/Stage Humans/Interjections/projet_stage/resultats/1_VERBAL/FR Cuts & Fiables/A_Retoucher"
DIR_CLEAN = "/Users/anouk/Desktop/Boulot/Stages/Stage Humans/Interjections/projet_stage/resultats/1_VERBAL/FR Clean"

os.makedirs(DIR_CLEAN, exist_ok=True)

def trouver_zero_crossing_montant(y, index_cible):
    """Cherche le passage par zéro (en montant) le plus proche"""
    zero_crossings = np.where((y[:-1] <= 0) & (y[1:] > 0))[0]
    if len(zero_crossings) == 0: return index_cible
    return zero_crossings[np.argmin(np.abs(zero_crossings - index_cible))]

def jouer_comparaison(y_orig, y_mod, sr, idx_debut, idx_fin):
    start_orig = max(0, idx_debut - int(0.3 * sr))
    end_orig = min(len(y_orig), idx_fin + int(0.3 * sr))
    start_mod = max(0, idx_debut - int(0.3 * sr))
    end_mod = min(len(y_mod), idx_debut + int(0.3 * sr))
    
    print("🔈 Écoute : AVANT la coupe...")
    sf.write("temp_pre.wav", y_orig[start_orig:end_orig], sr)
    os.system("afplay temp_pre.wav")
    
    print("🔊 Écoute : APRÈS la coupe (soudure)...")
    sf.write("temp_post.wav", y_mod[start_mod:end_mod], sr)
    os.system("afplay temp_post.wav")

def traiter_fichiers():
    fichiers = sorted([f for f in os.listdir(DIR_RETOUCHER) if f.endswith(".wav")])
    print(f"🔬 Outil de Coupe avec Zoom (Sniper Mode) prêt.")

    for nom in fichiers:
        chemin_in = os.path.join(DIR_RETOUCHER, nom)
        chemin_out = os.path.join(DIR_CLEAN, nom)
        
        y, sr = librosa.load(chemin_in, sr=None)
        y_travail = y.copy()
        modifie = False
        nombre_coupes = 0

        print(f"\n📂 OUVERTURE : {nom}")
        os.system(f"afplay '{chemin_in}' &")
        
        while True:
            plt.close('all')
            fig, ax = plt.subplots(2, 1, figsize=(14, 8))
            fig.canvas.mpl_connect('key_press_event', lambda event: sys.exit() if event.key == 'escape' else None)

            # --- AFFICHAGE GLOBAL ---
            librosa.display.waveshow(y_travail, sr=sr, ax=ax[0], alpha=0.5)
            S = librosa.amplitude_to_db(np.abs(librosa.stft(y_travail)), ref=np.max)
            librosa.display.specshow(S, x_axis='time', sr=sr, ax=ax[1], cmap='magma')
            
            # On fixe les limites pour voir tout le fichier
            duree_totale = len(y_travail) / sr
            ax[0].set_xlim(0, duree_totale)
            ax[1].set_xlim(0, duree_totale)
            
            titre = f"{nom} | Coupes : {nombre_coupes} | [Entrée] : Terminer le fichier"
            ax[0].set_title(titre)
            plt.tight_layout()
            
            print("\n👀 ÉTAPE 1 : Clique n'importe où sur la zone malade pour ZOOMER.")
            print("   (Ou appuie sur 'Entrée' pour passer au fichier suivant).")
            
            # 1 clic pour zoomer
            pts_zoom = plt.ginput(1, timeout=-1) 
            
            if not pts_zoom: # L'utilisateur appuie sur Entrée -> fichier terminé
                break
                
            t_zoom = pts_zoom[0][0]
            
            # --- APPLICATION DU ZOOM (± 0.2 secondes autour du clic) ---
            t_start_zoom = max(0, t_zoom - 0.03)
            t_end_zoom = min(duree_totale, t_zoom + 0.03)
            
            ax[0].set_xlim(t_start_zoom, t_end_zoom)
            ax[1].set_xlim(t_start_zoom, t_end_zoom)
            ax[0].set_title("🔎 MODE PRÉCISION : Clique sur le DÉBUT puis sur la FIN exacte de la coupe.")
            plt.draw() # Force la mise à jour graphique avec le zoom
            
            print("\n🎯 ÉTAPE 2 : Clique sur le DÉBUT puis sur la FIN de la saturation.")
            print("   (Si tu t'es trompée, appuie sur 'Entrée' pour dézoomer).")
            
            # 2 clics pour couper
            pts_coupe = plt.ginput(2, timeout=-1)
            
            if len(pts_coupe) < 2:
                print("↩️ Action annulée, retour à la vue globale.")
                continue # Retourne au début de la boucle (dézoome)
                
            t_debut, t_fin = sorted([pts_coupe[0][0], pts_coupe[1][0]])
            idx_debut_user = int(t_debut * sr)
            idx_fin_user = int(t_fin * sr)

            # Magnétisme
            idx_debut_parfait = trouver_zero_crossing_montant(y_travail, idx_debut_user)
            idx_fin_parfait = trouver_zero_crossing_montant(y_travail, idx_fin_user)

            # Affichage de la zone rouge
            ax[0].axvspan(idx_debut_parfait/sr, idx_fin_parfait/sr, color='red', alpha=0.3)
            plt.draw()
            
            # Application de la coupe
            y_prop = np.concatenate((y_travail[:idx_debut_parfait], y_travail[idx_fin_parfait:]))
            
            jouer_comparaison(y_travail, y_prop, sr, idx_debut_parfait, idx_fin_parfait)
            
            ans = input("Verdict -> [y] Valider | [n] Annuler ce clic | [q] Quitter : ").lower()
            
            if ans == 'q': sys.exit()
            if ans == 'y': 
                y_travail = y_prop
                modifie = True
                nombre_coupes += 1
                print("✅ Soudure parfaite.")

        if modifie:
            sf.write(chemin_out, y_travail, sr)
            print(f"💾 Fichier exporté avec {nombre_coupes} coupe(s) vers : FR Clean")
        else:
            print(f"⏩ Aucune modification pour {nom}.")

if __name__ == "__main__":
    traiter_fichiers()