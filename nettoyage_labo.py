import os
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import csv
from faster_whisper import WhisperModel

# --- CONFIGURATION ---
BASE_PATH = "/Users/anouk/Desktop/Boulot/Stages/Stage Humans/Interjections/Soundfiles/FR_FR"
VERBAL_DIR = "resultats/1_VERBAL"
NON_VERBAL_DIR = "resultats/2_NON_VERBAL"
BY_HAND_DIR = "resultats/3_BY_HAND"
LOG_FILE = "apprentissage_modele.csv"
TEMP_FILE = "temp_clean_fr.wav"

# Initialisation des dossiers
for d in [VERBAL_DIR, NON_VERBAL_DIR, BY_HAND_DIR]: 
    os.makedirs(d, exist_ok=True)

# Création du CSV neuf (Standard IA : virgules, 5 colonnes)
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["id_segment", "texte", "no_speech_prob", "avg_logprob", "label"])

print("🚀 Chargement de Whisper (Version Production)...")
model = WhisperModel("small", device="cpu", compute_type="int8")

def extraire_genre_depuis_csv(session_path):
    csv_path = os.path.join(session_path, "trials.csv")
    try:
        df = pd.read_csv(csv_path)
        gender_raw = df['Gender'].dropna().iloc[0]
        mapping = {"Woman": "F", "Man": "M", "Non binary": "N"}
        return mapping.get(gender_raw, "X")
    except:
        return "X"

def demander_avis_humain(chemin_audio, audio_data, sr, texte, prob, logprob):
    os.system(f"afplay '{chemin_audio}' &") 
    while True:
        print(f"\n" + "—"*50)
        print(f"🧐 ÉVALUATION : \"{texte}\"")
        print(f"Scores -> Risque bruit: {prob:.2f} | Clarté: {logprob:.2f}")
        
        choix = input("Action -> [v] Verbal | [n] Non-Verbal | [m] Mixte | [b] By Hand | [r] Rejouer | [s] Sauter | [q] Quitter : ").lower()
        
        if choix == 'q': exit()
        if choix in ['v', 'n', 's', 'b']: return choix, None
        if choix == 'r':
            os.system("killall afplay > /dev/null 2>&1")
            os.system(f"afplay '{chemin_audio}' &")
        if choix == 'm':
            plt.figure(figsize=(10, 4))
            S = np.abs(librosa.stft(audio_data))
            D = librosa.amplitude_to_db(S, ref=np.max)
            librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='hz', cmap='magma')
            plt.title(f"Segmentation : {texte}")
            plt.show(block=False)
            while True:
                val = input("✂️ Temps de coupe (sec) ou [r] : ").lower()
                if val == 'r':
                    os.system("killall afplay > /dev/null 2>&1")
                    os.system(f"afplay '{chemin_audio}' &")
                else:
                    try:
                        t = float(val)
                        plt.close()
                        return 'm', t
                    except ValueError: print("Entrez un nombre.")

def traiter_session(session_folder):
    session_path = os.path.join(BASE_PATH, session_folder)
    binaries_path = os.path.join(session_path, "binaries")
    if not os.path.exists(binaries_path): return

    lang_id, session_id = "FR", session_folder.split('_')[-1]
    genre = extraire_genre_depuis_csv(session_path)
    fichiers = [f for f in os.listdir(binaries_path) if f.lower().endswith(('.wav', '.mp3')) and "blockNr_3" in f]
    
    print(f"\n📂 SESSION {session_id} | Genre: {genre} | {len(fichiers)} fichiers.")

    for nom_fichier in fichiers:
        # Nettoyage contexte
        parties_nom = nom_fichier.split('_')
        contexte = parties_nom[6].replace('.wav', '').replace('.mp3', '') if len(parties_nom) > 6 else "Inconnu"
        base_nom_final = f"{lang_id}_{session_id}_{genre}_{contexte}"

        chemin_audio = os.path.join(binaries_path, nom_fichier)
        y, sr = librosa.load(chemin_audio, sr=None)
        yt, _ = librosa.effects.trim(y, top_db=25)
        sf.write(TEMP_FILE, yt, sr)
        
        segments, _ = model.transcribe(TEMP_FILE, beam_size=5, language="fr")
        
        for i, segment in enumerate(segments):
            txt, audio_seg = segment.text.strip(), yt[int(segment.start * sr):int(segment.end * sr)]
            if not txt: continue
            
            tmp_p = "temp_eval.wav"
            sf.write(tmp_p, audio_seg, sr)

            # --- DÉCISION ---
            # Seuils automatiques (plus stricts pour éviter les faux positifs)
            if segment.no_speech_prob < 0.08 and segment.avg_logprob > -0.30:
                decision, cut_t = 'v', None
            elif segment.no_speech_prob > 0.92:
                decision, cut_t = 'skip', None
            else:
                decision, cut_t = demander_avis_humain(tmp_p, audio_seg, sr, txt, segment.no_speech_prob, segment.avg_logprob)

            if decision == 'skip': continue
            
            suffixe = f"_{i}" if i > 0 else ""
            id_log = f"{base_nom_final}{suffixe}"

            # --- EXPORT ---
            if decision == 'v':
                sf.write(os.path.join(VERBAL_DIR, f"{id_log}_VV.wav"), audio_seg, sr)
            elif decision == 'n':
                sf.write(os.path.join(NON_VERBAL_DIR, f"{id_log}_NV.wav"), audio_seg, sr)
            elif decision == 'b':
                sf.write(os.path.join(BY_HAND_DIR, f"{id_log}_BH.wav"), audio_seg, sr)
            elif decision == 'm':
                c_s = int(cut_t * sr)
                sf.write(os.path.join(NON_VERBAL_DIR, f"{id_log}_NV.wav"), audio_seg[:c_s], sr)
                sf.write(os.path.join(VERBAL_DIR, f"{id_log}_VV.wav"), audio_seg[c_s:], sr)

            # --- LOGGING (Apprentissage) ---
            if decision != 's':
                with open(LOG_FILE, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([id_log, txt, segment.no_speech_prob, segment.avg_logprob, decision])

if __name__ == "__main__":
    toutes_sessions = sorted([d for d in os.listdir(BASE_PATH) if d.startswith("Session")])
    try:
        for session in toutes_sessions:
            traiter_session(session)
    except KeyboardInterrupt:
        print("\n🛑 Session arrêtée.")
    finally:
        for tmp in [TEMP_FILE, "temp_eval.wav"]:
            if os.path.exists(tmp): os.remove(tmp)