import os
import pandas as pd
import speech_recognition as sr
import sys

# --- CONFIGURATION ---
BASE_DIR = "/Users/anouk/Desktop/Boulot/Stages/Stage Humans/Interjections/projet_stage/resultats/1_VERBAL"
FICHIER_RESULTATS = "donnees_acoustiques.csv"

def trouver_fichier(nom_fichier, dossier_racine):
    """Fouille dans tous les sous-dossiers pour trouver l'audio"""
    for root, dirs, files in os.walk(dossier_racine):
        if nom_fichier in files:
            return os.path.join(root, nom_fichier)
    return None

def lancer_transcription():
    if not os.path.exists(FICHIER_RESULTATS):
        print(f"❌ Fichier {FICHIER_RESULTATS} introuvable.")
        sys.exit()
        
    df = pd.read_csv(FICHIER_RESULTATS)
    
    # 1. Création de la colonne si elle n'existe pas
    if 'Words' not in df.columns:
        df['Words'] = None
        print("✨ Colonne 'Words' ajoutée au tableau.")
        
    # 2. On cible uniquement les fichiers non transcrits
    fichiers_a_transcrire = df[df['Words'].isna() | (df['Words'] == "")]
    
    if fichiers_a_transcrire.empty:
        print("✅ Tous les fichiers ont déjà été transcrits !")
        sys.exit()
        
    print(f"🎯 Il reste {len(fichiers_a_transcrire)} fichiers à écouter.")
    
    # Initialisation de l'IA de transcription
    recognizer = sr.Recognizer()

    for index, row in fichiers_a_transcrire.iterrows():
        nom = row['fichier']
        chemin = trouver_fichier(nom, BASE_DIR)
        
        if not chemin:
            print(f"⚠️ Audio introuvable : {nom}")
            continue
            
        # Déduction de la langue pour aider l'IA (basé sur tes noms de fichiers)
        langue_ia = "fr-FR" if nom.startswith("FR") else "en-US"
        
        # Interrogation de l'IA (en silence, avant de te jouer l'audio)
        suggestion_ia = ""
        try:
            with sr.AudioFile(chemin) as source:
                audio_data = recognizer.record(source)
                # On utilise l'API gratuite de Google
                suggestion_ia = recognizer.recognize_google(audio_data, language=langue_ia)
        except sr.UnknownValueError:
            suggestion_ia = "[Incompréhensible pour l'IA]"
        except sr.RequestError:
            suggestion_ia = "[Erreur de connexion à l'API]"
            
        # Première lecture automatique
        os.system(f"afplay '{chemin}' &")
        
        print(f"\n{'='*60}")
        print(f"🎧 Fichier : {nom}")
        print(f"🤖 Suggestion IA ({langue_ia}) : \033[96m{suggestion_ia}\033[0m")
        
        # Boucle de décision pour permettre le Replay
        while True:
            print("\n👉 Que veux-tu écrire dans la case 'Words' ?")
            print("  - Tape ta propre transcription (ex: 'pfff', 'han', 'oh my god')")
            print("  - Tape [v] pour valider la suggestion de l'IA")
            print("  - Tape [r] pour réécouter l'audio")
            print("  - Tape [i] pour ignorer ce fichier pour le moment")
            print("  - Tape [q] pour quitter et sauvegarder ta progression")
            
            choix = input("\n✍️  Saisie : ").strip()
            
            if choix.lower() == 'q':
                sys.exit()
            
            elif choix.lower() == 'r':
                print("🔄 Relecture...")
                os.system(f"afplay '{chemin}' &")
                continue # On remonte au début du "while True" sans avancer
                
            elif choix.lower() == 'i':
                print("⏭️ Fichier ignoré.")
                break # On sort de la boucle "while", ce qui passe au fichier d'après
                
            elif choix.lower() == 'v':
                # Si l'utilisateur valide la suggestion IA
                if suggestion_ia.startswith("["):
                    print("⚠️ L'IA n'a rien compris, tu ne peux pas valider un vide. Tape ta propre transcription ou ignore [i].")
                    continue
                transcription_finale = suggestion_ia
                
                # Sauvegarde
                df.at[index, 'Words'] = transcription_finale
                df.to_csv(FICHIER_RESULTATS, index=False)
                print(f"💾 Enregistré (Suggestion IA) : '{transcription_finale}'")
                break # On passe au fichier suivant

            elif choix == '':
                # Sécurité anti-fausse manip
                print("⚠️ Tu dois taper une transcription, ou utiliser les commandes [v, r, i, q].")
                continue
                
            else:
                # L'utilisateur a tapé sa propre vérité
                transcription_finale = choix
                
                # Sauvegarde
                df.at[index, 'Words'] = transcription_finale
                df.to_csv(FICHIER_RESULTATS, index=False)
                print(f"💾 Enregistré (Manuel) : '{transcription_finale}'")
                break # On passe au fichier suivant

if __name__ == "__main__":
    lancer_transcription()