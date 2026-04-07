import os
import shutil
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import parselmouth
from parselmouth.praat import call
import librosa
import librosa.display
from scipy.interpolate import interp1d
import sys

# --- CONFIGURATION ---
DIR_OK = "/Users/anouk/Desktop/Boulot/Stages/Stage Humans/Interjections/projet_stage/resultats/1_VERBAL/EN OK"
DIR_SUPPRIMER = "/Users/anouk/Desktop/Boulot/Stages/Stage Humans/Interjections/projet_stage/resultats/1_VERBAL/A_Supprimer"
FICHIER_RESULTATS = "donnees_acoustiques.csv"

# Ta liste cible (j'ai ajouté le .wav manquant au premier)
FICHIERS_CIBLES = [
    "EN_846991_F_Disgust_0_VV.wav",
    "EN_847006_M_Amusement_0_VV.wav",
    "EN_847014_M_Disgust_0_VV.wav",
    "EN_847051_F_Pleasure_0_VV.wav",
    "EN_847052_F_Amusement_0_VV.wav"
]

# Les 17 colonnes demandées
COLONNES = [
    "fichier", "total_duration", "prop_voiced", "amplitude", 
    "meanF0", "minF0", "maxF0", "startF0", "endF0", "F0CV", 
    "jitter", "shimmer", "harm_HNR", 
    "spectralcentroid", "spectralslope", "roughness", "methode"
]

os.makedirs(DIR_SUPPRIMER, exist_ok=True)

F0_MIN_DEFAUT = 75
F0_MAX_DEFAUT = 600

def extraire_praat(snd, f0min, f0max, base_metrics):
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=f0min, pitch_ceiling=f0max)
    f0_values = pitch.selected_array['frequency']
    f0_values = f0_values[f0_values > 0] 
    
    if len(f0_values) == 0: return pitch, None
        
    meanF0, minF0, maxF0 = np.mean(f0_values), np.min(f0_values), np.max(f0_values)
    startF0, endF0 = f0_values[0], f0_values[-1]
    f0CV = np.std(f0_values) / meanF0 if meanF0 > 0 else 0
    prop_voiced = (len(f0_values) * 0.01) / base_metrics["total_duration"]

    point_process = call([snd, pitch], "To PointProcess (cc)")
    jitter = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shimmer = call([snd, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    harmonicity = snd.to_harmonicity(time_step=0.01, minimum_pitch=f0min)
    hnr = call(harmonicity, "Get mean", 0, 0)
    
    metriques = base_metrics.copy()
    metriques.update({
        "meanF0": meanF0, "minF0": minF0, "maxF0": maxF0, "startF0": startF0, "endF0": endF0,
        "F0CV": f0CV, "prop_voiced": prop_voiced, "jitter": jitter, "shimmer": shimmer, 
        "harm_HNR": hnr, "methode": "Praat_Auto"
    })
    return pitch, metriques

def traiter_cibles():
    # 1. Chargement du CSV maître pour la mise à jour
    if os.path.exists(FICHIER_RESULTATS):
        df_master = pd.read_csv(FICHIER_RESULTATS)
    else:
        df_master = pd.DataFrame(columns=COLONNES)

    print(f"🎯 Lancement de la révision ciblée sur {len(FICHIERS_CIBLES)} fichiers.")

    for nom in FICHIERS_CIBLES:
        chemin = os.path.join(DIR_OK, nom)
        
        if not os.path.exists(chemin):
            print(f"❌ Introuvable dans le dossier : {nom}")
            continue
            
        snd = parselmouth.Sound(chemin)
        y, sr = librosa.load(chemin, sr=None)
        
        total_duration = snd.duration
        amplitude = np.sqrt(np.mean(snd.values**2))
        cent = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        roughness = np.mean(librosa.feature.spectral_flatness(y=y))
        
        freqs_slope = librosa.fft_frequencies(sr=sr)
        S_mean = np.mean(np.abs(librosa.stft(y)), axis=1)
        slope, _ = np.polyfit(freqs_slope, np.log1p(S_mean), 1)
        
        base_metrics = {
            "total_duration": total_duration, "amplitude": amplitude,
            "spectralcentroid": cent, "spectralslope": slope, "roughness": roughness
        }
        
        current_f0min, current_f0max = F0_MIN_DEFAUT, F0_MAX_DEFAUT
        metriques = None

        while True:
            pitch, metriques_praat = extraire_praat(snd, current_f0min, current_f0max, base_metrics)
            metriques = metriques_praat
            
            plt.close('all')
            fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
            
            S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=8192, hop_length=256)), ref=np.max)
            librosa.display.specshow(S, x_axis='time', y_axis='hz', sr=sr, hop_length=256, ax=ax, cmap='magma', alpha=0.8)
            
            pitch_values = pitch.selected_array['frequency']
            pitch_values[pitch_values == 0] = np.nan 
            ax.plot(pitch.xs(), pitch_values, 'o-', color='cyan', markersize=2, linewidth=1.5, label='F0 Automatique')
            
            ax.set_ylim(0, 700)
            ax.set_title(f"Fichier : {nom} | Centroid: {cent:.0f}Hz | Pente: {slope:.4f}")
            ax.legend()
            plt.tight_layout()
            plt.show(block=False)
            plt.pause(0.1)
            
            os.system(f"afplay '{chemin}' &")
            
            print(f"\n{'-'*50}")
            print(f"📊 Fichier : {nom}")
            
            # Affichage de l'ancienne valeur si elle existe
            if nom in df_master['fichier'].values:
                ancien_f0 = df_master.loc[df_master['fichier'] == nom, 'meanF0'].values[0]
                ancienne_methode = df_master.loc[df_master['fichier'] == nom, 'methode'].values[0]
                print(f"   Données actuelles dans le CSV : F0 = {ancien_f0:.1f} Hz | Méthode = {ancienne_methode}")
            
            if metriques: print(f"   ✨ NOUVEAU F0 -> Moy: {metriques['meanF0']:.1f}Hz")
            else: print("   ⚠️ Aucun voisement détecté.")
                
            print("\n📋 ACTIONS :")
            print("  [v] ✅ Valider et ÉCRASER l'ancienne ligne")
            print("  [c] ⚙️  Corriger les limites Praat")
            print("  [g] 🧲 Mode Guidé (+/- 30Hz)")
            print("  [s] 🗑️  Supprimer (A_Supprimer)")
            print("  [i] ⏭️  Ignorer (Garder l'ancienne ligne)")
            print("  [q] 🚪 Quitter")
            
            choix = input("\n👉 Choix [v/c/g/s/i/q] : ").lower()
            
            if choix == 'q': sys.exit()
            elif choix == 'i': break 
            elif choix == 's':
                shutil.move(chemin, os.path.join(DIR_SUPPRIMER, nom))
                # Retire aussi la ligne du CSV
                if nom in df_master['fichier'].values:
                    df_master = df_master[df_master['fichier'] != nom]
                    df_master.to_csv(FICHIER_RESULTATS, index=False)
                print(f"🗑️ Déplacé vers A_Supprimer (et retiré du CSV).")
                break 
                
            elif choix == 'c':
                try:
                    current_f0min = float(input(f"   Nouveau min (actuel {current_f0min}) : ") or current_f0min)
                    current_f0max = float(input(f"   Nouveau max (actuel {current_f0max}) : ") or current_f0max)
                except ValueError: pass
                
            elif choix == 'g':
                print("\n🧲 Clique sur la fondamentale. Appuie sur 'Entrée' à la fin.")
                pts = plt.ginput(n=-1, timeout=-1) 
                
                if len(pts) >= 2:
                    t_user, f0_user = [p[0] for p in pts], [p[1] for p in pts]
                    f_guide = interp1d(t_user, f0_user, kind='linear', bounds_error=False, fill_value="extrapolate")
                    
                    S_mag, _ = librosa.magphase(librosa.stft(y, n_fft=4096, hop_length=128))
                    freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
                    times = librosa.frames_to_time(np.arange(S_mag.shape[1]), sr=sr, hop_length=128)
                    
                    f0_tracked, t_tracked = [], []
                    seuil_silence = np.max(S_mag) * 0.04 
                    
                    for i, t in enumerate(times):
                        if min(t_user) <= t <= max(t_user):
                            t_tracked.append(t)
                            guide_val = f_guide(t)
                            mask = (freqs >= guide_val - 30) & (freqs <= guide_val + 30)
                            
                            if np.any(mask):
                                local_S, local_freqs = S_mag[mask, i], freqs[mask]
                                peak_idx = np.argmax(local_S)
                                if local_S[peak_idx] > seuil_silence: f0_tracked.append(local_freqs[peak_idx])
                                else: f0_tracked.append(np.nan) 
                            else: f0_tracked.append(np.nan)
                    
                    f0_tracked = np.array(f0_tracked)
                    f0_clean = f0_tracked[~np.isnan(f0_tracked)]
                    
                    if len(f0_clean) > 0:
                        meanF0, minF0, maxF0 = np.mean(f0_clean), np.min(f0_clean), np.max(f0_clean)
                        
                        metriques = base_metrics.copy()
                        metriques.update({
                            "meanF0": meanF0, "minF0": minF0, "maxF0": maxF0,
                            "startF0": f0_clean[0], "endF0": f0_clean[-1],
                            "F0CV": np.std(f0_clean) / meanF0 if meanF0 > 0 else 0,
                            "prop_voiced": (len(f0_clean) * (128 / sr)) / total_duration,
                            "jitter": np.nan, "shimmer": np.nan, "harm_HNR": np.nan, 
                            "methode": "Guide_50Hz"
                        })
                        
                        ax.plot(t_tracked, f0_tracked, 'x-', color='lime', markersize=3, linewidth=1.5)
                        plt.draw()
                        
                        if input(f"   ✅ Valider ce tracking ? [y/n] : ").lower() == 'y': choix = 'v'
                        else: continue

            if choix == 'v':
                if metriques:
                    metriques["fichier"] = nom
                    
                    # --- MISE À JOUR CHIRURGICALE DU CSV ---
                    if nom in df_master['fichier'].values:
                        idx = df_master.index[df_master['fichier'] == nom][0]
                        for col in COLONNES:
                            df_master.at[idx, col] = metriques.get(col, np.nan)
                        action = "mise à jour"
                    else:
                        nouvelle_ligne = pd.DataFrame([metriques], columns=COLONNES)
                        df_master = pd.concat([df_master, nouvelle_ligne], ignore_index=True)
                        action = "ajoutée"

                    df_master.to_csv(FICHIER_RESULTATS, index=False)
                    print(f"💾 Ligne {action} avec succès dans le CSV maitre.")
                break

if __name__ == "__main__":
    traiter_cibles()