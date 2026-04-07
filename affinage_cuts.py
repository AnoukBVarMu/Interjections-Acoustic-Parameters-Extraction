import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import soundfile as sf
import csv
import sys
from sklearn.ensemble import RandomForestRegressor

# --- CONFIGURATION ---
VERBAL_DIR = "resultats/1_VERBAL"
LOG_REFINEMENT = "ajustement_cuts.csv"
LOG_CLASSIFIEUR = "apprentissage_modele.csv"
SEUIL_INITIAL = 0.15

# --- 1. EXTRACTION DES FEATURES (LA "VUE" DE L'IA) ---
def extraire_signatures_audio(y, sr):
    """Analyse la texture du son (clic vs voix vs souffle)"""
    try:
        centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
        zcr = np.mean(librosa.feature.zero_crossing_rate(y))
        return [centroid, rolloff, zcr]
    except:
        return [0, 0, 0]

# --- 2. ENTRAÎNEMENT DU MODÈLE DE COUPE ---
def entrainer_ia_visuelle():
    """Apprend à placer les bornes selon la texture sonore"""
    if not os.path.exists(LOG_REFINEMENT): return None
    try:
        df = pd.read_csv(LOG_REFINEMENT)
        df_train = df[df['source'].isin(['Manuel', 'IA_validée'])].dropna()
        if len(df_train) < 15: return None 

        X, y_start, y_end = [], [], []
        for _, row in df_train.iterrows():
            chemin = os.path.join(VERBAL_DIR, row['id_segment'])
            if os.path.exists(chemin):
                y_audio, sr = librosa.load(chemin, sr=None)
                feats = extraire_signatures_audio(y_audio, sr)
                X.append(feats + [float(row['duree_initiale']), float(row['ratio_utilise'])])
                y_start.append(float(row['final_start']))
                y_end.append(float(row['final_end']))

        regr = RandomForestRegressor(n_estimators=100, random_state=42)
        regr.fit(X, np.column_stack((y_start, y_end)))
        return regr
    except: return None

# --- 3. SUGGESTION HYBRIDE (RMS + IA) ---
def suggerer_cut_ia(y, sr, ratio, modele_ia):
    # Base mathématique : Energie RMS
    rms = librosa.feature.rms(y=y)[0]
    times = librosa.frames_to_time(range(len(rms)), sr=sr)
    seuil_abs = np.max(rms) * ratio
    indices = np.where(rms > seuil_abs)[0]
    
    s_brut = times[indices[0]] if len(indices)>0 else 0
    e_brut = times[indices[-1]] if len(indices)>0 else len(y)/sr

    if modele_ia:
        feats = [extraire_signatures_audio(y, sr) + [len(y)/sr, ratio]]
        pred = modele_ia.predict(feats)[0]
        # On affine la suggestion brute avec l'expérience de l'IA
        return (s_brut + pred[0]) / 2, (e_brut + pred[1]) / 2
    
    return s_brut, e_brut

def corriger_apprentissage_principal(id_segment):
    if not os.path.exists(LOG_CLASSIFIEUR): return
    lignes = []
    with open(LOG_CLASSIFIEUR, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if row and row[0] == id_segment.replace(".wav", "").replace("_VV", ""):
                row[4] = 'n'
            lignes.append(row)
    with open(LOG_CLASSIFIEUR, 'w', newline='') as f:
        csv.writer(f).writerows(lignes)

# --- 4. BOUCLE PRINCIPALE ---
def affiner_corpus():
    fichiers = sorted([f for f in os.listdir(VERBAL_DIR) if f.endswith(".wav")])
    total = len(fichiers)
    
    print(f"\n🚀 Démarrage de l'Affinage par IA Visuelle ({total} fichiers)")

    for idx, nom in enumerate(fichiers, 1):
        modele_ia = entrainer_ia_visuelle() # L'IA apprend à chaque fichier
        chemin = os.path.join(VERBAL_DIR, nom)
        y, sr = librosa.load(chemin, sr=None)
        duree = len(y)/sr
        
        s_ia, e_ia = suggerer_cut_ia(y, sr, SEUIL_INITIAL, modele_ia)
        
        plt.ion()
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        librosa.display.waveshow(y, sr=sr, ax=axes[0], alpha=0.3)
        axes[0].axvspan(s_ia, e_ia, color='green', alpha=0.2, label='IA Apprenante')
        axes[0].set_title(f"[{idx}/{total}] {nom}", fontsize=10)
        
        S = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
        librosa.display.specshow(S, sr=sr, x_axis='time', y_axis='hz', cmap='magma', ax=axes[1])
        
        for ax in axes:
            ax.xaxis.set_major_locator(ticker.MultipleLocator(0.2))
            ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.05))
            ax.grid(True, which='both', linestyle='--', alpha=0.3)
            ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))

        plt.tight_layout()
        plt.show()
        os.system(f"afplay '{chemin}' > /dev/null 2>&1 &")

        while True:
            print("—"*40)
            print(f"🔹 {nom}")
            choix = input(f"Action -> [a] Accepter | [k] Garder | [m] Manuel | [d] Supprimer | [r] Rejouer : ").lower()
            
            if choix == 'q': plt.close('all'); sys.exit()
            if choix == 'r': os.system(f"afplay '{chemin}' &"); continue
            
            if choix == 'd':
                os.system("killall afplay > /dev/null 2>&1")
                plt.close(fig); os.remove(chemin)
                corriger_apprentissage_principal(nom); src = "supprimé"; break
            elif choix == 'k':
                f_s, f_e, src = 0, duree, "conservé"; break
            elif choix == 'a':
                f_s, f_e, src = s_ia, e_ia, "IA_validée"; break
            elif choix == 'm':
                print("--- Manuel ---")
                i_s = input(f"  Début [{s_ia:.3f}] : ").lower()
                f_s = s_ia if i_s in ['', 'ok'] else float(i_s)
                i_e = input(f"  Fin [{e_ia:.3f}] : ").lower()
                f_e = e_ia if i_e in ['', 'ok'] else float(i_e)
                src = "Manuel"; break
        
        if src != "supprimé":
            plt.close(fig)
            if src != "conservé":
                y_final = y[int(max(0,f_s)*sr):int(min(duree,f_e)*sr)]
                sf.write(chemin, y_final, sr)
            
            file_exists = os.path.exists(LOG_REFINEMENT)
            with open(LOG_REFINEMENT, 'a', newline='') as f:
                writer = csv.writer(f)
                if not file_exists: writer.writerow(["id_segment", "duree_initiale", "final_start", "final_end", "source", "ratio_utilise"])
                writer.writerow([nom, f"{duree:.3f}", f"{f_s:.3f}", f"{f_e:.3f}", src, f"{SEUIL_INITIAL:.4f}"])

if __name__ == "__main__":
    affiner_corpus()