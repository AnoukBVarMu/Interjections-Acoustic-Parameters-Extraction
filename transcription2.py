import os
import pandas as pd
import speech_recognition as sr
import sys

# --- CONFIGURATION ---
BASE_DIR = "/Users/anouk/Desktop/Boulot/Stages/Stage Humans/Interjections/projet_stage/resultats/1_VERBAL"
FICHIER_RESULTATS = "donnees_acoustiques.csv"

# Ta liste cible (j'ai ajouté le 'v' manquant à l'extension du 4ème fichier)
FICHIERS_CIBLES = [
    "FR_1175372_M_Achievement_VInt.wav",
    "FR_1175372_M_Fear_VInt.wav",
    "FR_1175409_F_Sadness_VV.wav",
    "FR_1175423_F_Competition_0_VV.wav",
    "FR_1175299_M_Achievement_VInt.wav",
    "FR_1175358_F_Pleasure_VInt.wav",
    "FR_1175401_M_SurprisePos_VV.wav",
    "EN_846977_F_Alarm_0_VV.wav",
    "EN_846978_F_Amusement_0_VV.wav",
    "EN_846982_F_Alarm_0_VV.wav",
    "EN_846982_F_Pain_0_VV.wav",
    "EN_846983_M_Achievement_0_VV.wav",
    "EN_846991_F_Competition_0_VV.wav",
    "EN_847011_F_Alarm_0_VV.wav",
    "EN_847014_M_SurprisePos_0_VV.wav",
    "EN_846984_M_Alarm_0_VV.wav"
]

def trouver_fichier(nom_fichier, dossier_racine):
    """Fouille dans tous les sous-dossiers pour trouver l'audio"""
    for root, dirs, files in os.walk(dossier_racine):
        if nom_fichier in files:
            return os.path.join(root, nom_fichier)
    return None

def lancer_transcription_ciblee():
    if not os.path.exists(FICHIER_RESULTATS):
        print(f"❌ Fichier {FICHIER_RESULTATS} introuvable.")
        sys.exit()
        
    df = pd.read_csv(FICHIER_RESULTATS)
    
    if 'Words' not in df.columns:
        df['Words'] = None
        
    # On cible uniquement les fichiers de ta liste
    fichiers_a_transcrire = df[df['fichier'].isin(FICHIERS_CIBLES)]
    
    if fichiers_a_transcrire.empty:
        print("✅ Aucun fichier de ta liste n'a été trouvé dans le CSV !")
        sys.exit()
        
    print(f"🎯 Lancement de la révision sur {len(fichiers_a_transcrire)} fichiers.")
    
    recognizer = sr.Recognizer()

    for index, row in fichiers_a_transcrire.iterrows():
        nom = row['fichier']
        chemin = trouver_fichier(nom, BASE_DIR)
        
        if not chemin:
            print(f"⚠️ Audio introuvable dans tes dossiers : {nom}")
            continue
            
        langue_ia = "fr-FR" if nom.startswith("FR") else "en-US"
        
        suggestion_ia = ""
        try:
            with sr.AudioFile(chemin) as source:
                audio_data = recognizer.record(source)
                suggestion_ia = recognizer.recognize_google(audio_data, language=langue_ia)
        except sr.UnknownValueError:
            suggestion_ia = "[Incompréhensible pour l'IA]"
        except sr.RequestError:
            suggestion_ia = "[Erreur de connexion à l'API]"
            
        os.system(f"afplay '{chemin}' &")
        
        print(f"\n{'='*60}")
        print(f"🎧 Fichier : {nom}")
        
        ancien_mot = row.get('Words', '')
        if pd.notna(ancien_mot) and ancien_mot != "":
            print(f"   📝 Transcription actuelle : \033[93m{ancien_mot}\033[0m")
            
        print(f"   🤖 Suggestion IA ({langue_ia}) : \033[96m{suggestion_ia}\033[0m")
        
        while True:
            print("\n👉 Que veux-tu écrire dans la case 'Words' ?")
            print("  - Tape ta propre transcription (ex: 'pfff', 'han')")
            print("  - Tape [v] pour valider la suggestion de l'IA")
            print("  - Tape [r] pour réécouter l'audio")
            print("  - Tape [i] pour ignorer et conserver l'ancienne transcription")
            print("  - Tape [q] pour quitter")
            
            choix = input("\n✍️  Saisie : ").strip()
            
            if choix.lower() == 'q':
                sys.exit()
            
            elif choix.lower() == 'r':
                print("🔄 Relecture...")
                os.system(f"afplay '{chemin}' &")
                continue 
                
            elif choix.lower() == 'i':
                print("⏭️ Fichier ignoré. L'ancienne transcription est conservée.")
                break 
                
            elif choix.lower() == 'v':
                if suggestion_ia.startswith("["):
                    print("⚠️ L'IA n'a rien compris, tu ne peux pas valider un vide.")
                    continue
                transcription_finale = suggestion_ia
                
                df.at[index, 'Words'] = transcription_finale
                df.to_csv(FICHIER_RESULTATS, index=False)
                print(f"💾 Ligne écrasée (Suggestion IA) : '{transcription_finale}'")
                break 

            elif choix == '':
                print("⚠️ Tu dois taper une transcription, ou utiliser les commandes [v, r, i, q].")
                continue
                
            else:
                transcription_finale = choix
                df.at[index, 'Words'] = transcription_finale
                df.to_csv(FICHIER_RESULTATS, index=False)
                print(f"💾 Ligne écrasée (Manuel) : '{transcription_finale}'")
                break 

if __name__ == "__main__":
    lancer_transcription_ciblee()