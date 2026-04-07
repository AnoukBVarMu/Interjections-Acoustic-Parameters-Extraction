import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import parselmouth
from parselmouth.praat import call
import librosa
import librosa.display
import sys

# --- CONFIGURATION ---
BASE_DIR = "/Users/anouk/Desktop/Boulot/Stages/Stage Humans/Interjections/projet_stage/resultats/1_VERBAL"
FICHIER_RESULTATS = "donnees_acoustiques.csv" 

def trouver_fichier(nom_fichier, dossier_racine):
    for root, dirs, files in os.walk(dossier_racine):
        if nom_fichier in files:
            return os.path.join(root, nom_fichier)
    return None

def dessiner_zones_voisees(ax, pitch):
    times = pitch.xs()
    freqs = pitch.selected_array['frequency']
    voise = freqs > 0
    
    zones, debut = [], None
    for i, est_voise in enumerate(voise):
        if est_voise and debut is None: debut = times[i]
        elif not est_voise and debut is not None:
            zones.append((debut, times[i]))
            debut = None
    if debut is not None: zones.append((debut, times[-1]))
        
    for z in zones:
        ax.axvspan(z[0], z[1], color='lime', alpha=0.2)

def chirurgie_reprise_totale():
    if not os.path.exists(FICHIER_RESULTATS):
        print(f"❌ Fichier {FICHIER_RESULTATS} introuvable.")
        sys.exit()
        
    df = pd.read_csv(FICHIER_RESULTATS)
    
    # NOUVEAU FILTRE : On prend TOUS les fichiers analysés au Lasso
    fichiers_a_reparer = df[df['methode'] == 'Guide_50Hz']
    
    if fichiers_a_reparer.empty:
        print("✅ Aucun fichier 'Guide_50Hz' trouvé dans le tableau.")
        sys.exit()
        
    print(f"🎯 Cible verrouillée : {len(fichiers_a_reparer)} fichiers 'Guide_50Hz' à vérifier.")

    for index, row in fichiers_a_reparer.iterrows():
        nom = row['fichier']
        chemin = trouver_fichier(nom, BASE_DIR)
        
        if not chemin:
            print(f"⚠️ Audio introuvable : {nom}")
            continue
            
        snd_original = parselmouth.Sound(chemin)
        y, sr = librosa.load(chemin, sr=None)
        
        # On repart des limites trouvées par ton lasso
        f0_min_strict = max(50, row['minF0'] - 20) if pd.notna(row['minF0']) else 75
        f0_max_strict = row['maxF0'] + 20 if pd.notna(row['maxF0']) else 500
        
        snd_values = snd_original.values.copy()
        sf = snd_original.sampling_frequency

        while True:
            snd_travail = parselmouth.Sound(snd_values, sf)
            pitch = snd_travail.to_pitch(time_step=0.01, pitch_floor=f0_min_strict, pitch_ceiling=f0_max_strict)

            plt.close('all')
            fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
            
            S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=8192, hop_length=256)), ref=np.max)
            librosa.display.specshow(S, x_axis='time', y_axis='hz', sr=sr, hop_length=256, ax=ax, cmap='magma', alpha=0.8)
            
            dessiner_zones_voisees(ax, pitch)
            
            pitch_values = pitch.selected_array['frequency'].copy()
            pitch_values[pitch_values == 0] = np.nan 
            ax.plot(pitch.xs(), pitch_values, 'o-', color='cyan', markersize=2, linewidth=1.5, label='F0 Automatique')
            
            ax.set_ylim(0, 1000)
            ax.set_title(f"VERIFICATION : {nom} | Zones vertes = Voix calculée")
            ax.legend()
            plt.tight_layout()
            plt.show(block=False)
            plt.pause(0.1)
            
            os.system(f"afplay '{chemin}' &")
            
            print(f"\n{'='*50}")
            print(f"🔍 Fichier : {nom}")
            print("\n📋 ACTIONS :")
            print("  [v] ✅ Valider et calculer Jitter/Shimmer/HNR")
            print("  [c] ⚙️  Contraindre les limites (Resserrer le tunnel de recherche)")
            print("  [r] ✂️  Gommer du vert (Retirer le voisement sur un bruit/erreur)")
            print("  [n] 🚫 Forcer NaN (Si la ligne bleue est irrécupérable, on met du vide)")
            print("  [i] ⏭️  Ignorer (Passer au fichier suivant sans rien modifier)")
            print("  [q] 🚪 Quitter")
            
            choix = input("\n👉 Choix [v/c/r/n/i/q] : ").lower()
            
            if choix == 'q': sys.exit()
            elif choix == 'i': break 
            
            elif choix == 'c':
                try:
                    f0_min_strict = float(input(f"   Nouveau min (actuel {f0_min_strict:.0f}) : ") or f0_min_strict)
                    f0_max_strict = float(input(f"   Nouveau max (actuel {f0_max_strict:.0f}) : ") or f0_max_strict)
                    print("🔄 Recalcul de la ligne bleue en cours...")
                except ValueError: pass

            elif choix == 'r':
                print("\n✂️ Clique au DÉBUT puis à la FIN de la zone verte à gommer.")
                pts = plt.ginput(2, timeout=-1) 
                if len(pts) == 2:
                    t_start, t_end = sorted([pts[0][0], pts[1][0]])
                    idx_start, idx_end = int(t_start * sf), int(t_end * sf)
                    snd_values[:, idx_start:idx_end] = 0
                    print("🔄 Zone effacée. Mise à jour de l'affichage...")

            elif choix == 'n':
                df.at[index, 'jitter'] = np.nan
                df.at[index, 'shimmer'] = np.nan
                df.at[index, 'harm_HNR'] = np.nan
                df.to_csv(FICHIER_RESULTATS, index=False)
                print("🗑️ Les métriques de perturbation ont été remises à NaN (Non-évaluables).")
                break

            elif choix == 'v':
                point_process = call([snd_travail, pitch], "To PointProcess (cc)")
                try:
                    jitter = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
                    shimmer = call([snd_original, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
                    harmonicity = snd_travail.to_harmonicity(time_step=0.01, minimum_pitch=f0_min_strict)
                    hnr = call(harmonicity, "Get mean", 0, 0)
                except Exception:
                    print("⚠️ Praat n'arrive pas à calculer les perturbations. Valeurs mises à NaN.")
                    jitter, shimmer, hnr = np.nan, np.nan, np.nan

                df.at[index, 'jitter'] = jitter
                df.at[index, 'shimmer'] = shimmer
                df.at[index, 'harm_HNR'] = hnr
                
                df.to_csv(FICHIER_RESULTATS, index=False)
                print(f"💾 Succès ! Mises à jour effectuées -> Jitter: {jitter:.4f} | HNR: {hnr:.1f}dB")
                break

if __name__ == "__main__":
    chirurgie_reprise_totale()