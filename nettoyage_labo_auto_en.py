import os
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import csv
import sys
from faster_whisper import WhisperModel
from sklearn.ensemble import RandomForestClassifier

# --- CONFIGURATION ---
BASE_PATH = "/Users/anouk/Desktop/Boulot/Stages/Stage Humans/Interjections/Soundfiles/EN_GB"
VERBAL_DIR = "resultats/1_VERBAL"
NON_VERBAL_DIR = "resultats/2_NON_VERBAL"
BY_HAND_DIR = "resultats/3_BY_HAND"
LOG_FILE = "apprentissage_modele.csv"
LANGUE_CODE = 1 
PADDING_END = 0.5  # Ajoute 500ms de sécurité à la fin de chaque cut

stats = {"total": 0, "auto": 0, "humain": 0}
for d in [VERBAL_DIR, NON_VERBAL_DIR, BY_HAND_DIR]: os.makedirs(d, exist_ok=True)

# (Fonction entrainer_ia identique à FR)
def entrainer_ia():
    if not os.path.exists(LOG_FILE): return None
    try:
        df = pd.read_csv(LOG_FILE)
        if 'lang' not in df.columns:
            df['lang'] = 0
            df.to_csv(LOG_FILE, index=False)
        df_train = df[df['label'].isin(['v', 'n'])].dropna()
        if len(df_train) < 50: return None
        X = df_train[['no_speech_prob', 'avg_logprob', 'lang']]
        y = df_train['label']
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X, y)
        return clf
    except: return None

def extraire_genre_depuis_csv(session_path):
    csv_path = os.path.join(session_path, "trials.csv")
    try:
        df = pd.read_csv(csv_path)
        gender_raw = df['Gender'].dropna().iloc[0]
        mapping = {"Woman": "F", "Man": "M", "Non binary": "N"}
        return mapping.get(gender_raw, "X")
    except: return "X"

def demander_avis_humain(chemin_audio, audio_data, sr, texte, prediction):
    stats["humain"] += 1
    os.system(f"afplay '{chemin_audio}' > /dev/null 2>&1 &") 
    while True:
        print(f"\n" + "—"*50)
        print(f"🧐 EVALUATION (EN) : \"{texte}\"")
        print(f"🤖 IA SUGGESTION : {prediction.upper()} (Confidence < 95%)")
        choix = input("Action -> [v] Verbal | [n] Non-Verbal | [m] Mixte | [b] By Hand | [s] Skip | [q] Quit : ").lower()
        
        if choix == 'q': os.system("killall afplay > /dev/null 2>&1"); sys.exit()
        if choix in ['v', 'n', 'b', 's']: return choix, None
        if choix == 'r': os.system("killall afplay > /dev/null 2>&1"); os.system(f"afplay '{chemin_audio}' &")
        if choix == 'm':
            plt.figure(figsize=(10, 4))
            S = librosa.amplitude_to_db(np.abs(librosa.stft(audio_data)), ref=np.max)
            librosa.display.specshow(S, sr=sr, x_axis='time', y_axis='hz', cmap='magma')
            plt.show(block=False)
            while True:
                val = input("✂️ Cut time (sec) or [r] : ").lower()
                if val == 'r': os.system(f"afplay '{chemin_audio}' &")
                else:
                    try: res = float(val); plt.close(); return 'm', res
                    except: print("⚠️ Number required.")

def traiter_session(session_folder):
    session_path = os.path.join(BASE_PATH, session_folder)
    binaries_path = os.path.join(session_path, "binaries")
    if not os.path.exists(binaries_path): return
    session_id = session_folder.split('_')[-1]
    genre = extraire_genre_depuis_csv(session_path)
    fichiers = [f for f in os.listdir(binaries_path) if "blockNr_3" in f]
    
    for nom_fichier in fichiers:
        contexte = nom_fichier.split('_')[6].replace('.wav', '')
        y, sr = librosa.load(os.path.join(binaries_path, nom_fichier), sr=None)
        segments, _ = model.transcribe(os.path.join(binaries_path, nom_fichier), language="en")

        for i, segment in enumerate(segments):
            txt = segment.text.strip()
            if not txt: continue
            stats["total"] += 1
            
            # --- AJOUT DE LA MARGE DE SÉCURITÉ (PADDING) ---
            duree_totale = len(y) / sr
            fin_avec_marge = min(segment.end + PADDING_END, duree_totale)
            audio_seg = y[int(segment.start * sr):int(fin_avec_marge * sr)]
            
            # Fichier temporaire pour l'écoute
            tmp_p = "temp_eval.wav"
            sf.write(tmp_p, audio_seg, sr)
            
            decision, cut_t, est_auto = None, None, False

            # --- LOGIQUE DE DÉCISION (IA OU HUMAIN) ---
            if cerveau_ia:
                # Caractéristiques : [No Speech, LogProb, Code Langue]
                carac = [[segment.no_speech_prob, segment.avg_logprob, LANGUE_CODE]]
                probas = cerveau_ia.predict_proba(carac)[0]
                conf = max(probas)
                pred = cerveau_ia.classes_[np.argmax(probas)]
                
                if conf >= 0.95:
                    decision, est_auto = pred, True
                    print(f"🤖 AUTO ({conf:.1%}) : {nom_fichier} -> {decision.upper()}")
                else:
                    decision, cut_t = demander_avis_humain(tmp_p, audio_seg, sr, txt, pred)
            else:
                decision, cut_t = demander_avis_humain(tmp_p, audio_seg, sr, txt, "Aucune")

            if decision == 's': continue # Sauter le segment
            
            # Construction du nom de base
            lang_prefix = "FR" if LANGUE_CODE == 0 else "EN"
            id_export = f"{lang_prefix}_{session_id}_{genre}_{contexte}_{i}"

            # --- EXPORTATION ET AFFICHAGE ---
            if decision == 'v':
                out = f"{id_export}_VV.wav"
                sf.write(os.path.join(VERBAL_DIR, out), audio_seg, sr)
                print(f"📦 Exporté : {out}")
                
            elif decision == 'n':
                out = f"{id_export}_NV.wav"
                sf.write(os.path.join(NON_VERBAL_DIR, out), audio_seg, sr)
                print(f"📦 Exporté : {out}")
                
            elif decision == 'b':
                out = f"{id_export}_BH.wav"
                sf.write(os.path.join(BY_HAND_DIR, out), audio_seg, sr)
                print(f"📦 Exporté : {out}")
                
            elif decision == 'm':
                c_s = int(cut_t * sr) # Point de coupe défini par l'humain
                out_nv, out_vv = f"{id_export}_NV.wav", f"{id_export}_VV.wav"
                sf.write(os.path.join(NON_VERBAL_DIR, out_nv), audio_seg[:c_s], sr)
                sf.write(os.path.join(VERBAL_DIR, out_vv), audio_seg[c_s:], sr)
                print(f"✂️  Mixte Exporté : {out_nv} ET {out_vv}")
            
            # --- LOGGING POUR LE CERVEAU UNIVERSEL (Seulement si Humain) ---
            if not est_auto:
                with open(LOG_FILE, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    # Structure : ID, Texte, No_speech, LogProb, Label, Langue
                    writer.writerow([id_export, txt, segment.no_speech_prob, segment.avg_logprob, decision, LANGUE_CODE])
                    f.flush()

if __name__ == "__main__":
    cerveau_ia = entrainer_ia()
    model = WhisperModel("small", device="cpu", compute_type="int8")
    for s in sorted([d for d in os.listdir(BASE_PATH) if d.startswith("Session")]): traiter_session(s)