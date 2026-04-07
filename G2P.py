import os
import pandas as pd
import subprocess
import shutil
import sys
import string
from spellchecker import SpellChecker

# --- CONFIGURATION ---
BASE_DIR = "/Users/anouk/Desktop/Boulot/Stages/Stage Humans/Interjections/projet_stage/resultats/1_VERBAL"
FICHIER_RESULTATS = "donnees_acoustiques.csv"

def trouver_fichier(nom_fichier, dossier_racine):
    for root, dirs, files in os.walk(dossier_racine):
        if nom_fichier in files:
            return os.path.join(root, nom_fichier)
    return None

def trouver_espeak():
    chemins_possibles = ['/opt/homebrew/bin/espeak', '/usr/local/bin/espeak', 'espeak']
    for chemin in chemins_possibles:
        if shutil.which(chemin):
            return chemin
    return None

def generer_ipa_direct(mot, langue_espeak):
    espeak_exe = trouver_espeak()
    if not espeak_exe:
        return "[Erreur : espeak introuvable]"
    try:
        resultat = subprocess.check_output([espeak_exe, '-q', '--ipa', '-v', langue_espeak, mot])
        return resultat.decode('utf-8').strip().replace('_', ' ')
    except Exception as e:
        return f"[Erreur subprocess : {e}]"

def est_mot_classique(texte, langue_espeak, dico_fr, dico_en):
    """Vérifie si tous les mots de la phrase existent dans le dictionnaire"""
    if pd.isna(texte) or texte.strip() == "":
        return False
    # On enlève la ponctuation (ex: "oh!" devient "oh")
    texte_propre = texte.translate(str.maketrans('', '', string.punctuation))
    mots = texte_propre.lower().split()
    
    if not mots:
        return False
        
    dico = dico_fr if langue_espeak == "fr-fr" else dico_en
    # Si la liste des mots inconnus est vide, c'est que le mot est 100% classique
    return len(dico.unknown(mots)) == 0

def lancer_transcription_phonetique():
    if not os.path.exists(FICHIER_RESULTATS):
        print(f"❌ Fichier {FICHIER_RESULTATS} introuvable.")
        sys.exit()
        
    df = pd.read_csv(FICHIER_RESULTATS)
    
    # AJUSTEMENT 1 : On ne crée la colonne que si elle n'existe pas du tout
    if 'IPA' not in df.columns:
        df['IPA'] = None
        print("✨ Colonne 'IPA' ajoutée au tableau.")
        
    # AJUSTEMENT 2 : On filtre strictement pour ne garder que ce qui n'a pas été fait
    masque = (df['Words'].notna()) & (df['Words'] != "") & (df['Words'] != "NO IDEA") & (df['IPA'].isna() | (df['IPA'] == ""))
    fichiers_a_traiter = df[masque]
    
    if fichiers_a_traiter.empty:
        print("✅ Le tableau est à jour ! Tous les mots ont déjà été transcrits en phonétique.")
        sys.exit()
        
    print(f"🎯 Il reste {len(fichiers_a_traiter)} transcriptions phonétiques à analyser.")
    
    print("📚 Chargement des dictionnaires (Français & Anglais) en cours...")
    dico_fr = SpellChecker(language='fr')
    dico_en = SpellChecker(language='en')

    for index, row in fichiers_a_traiter.iterrows():
        nom = row['fichier']
        mot = str(row['Words']).strip()
        chemin = trouver_fichier(nom, BASE_DIR)
        
        if not chemin:
            print(f"⚠️ Audio introuvable : {nom}")
            continue
            
        langue_espeak = "fr-fr" if nom.startswith("FR") else "en-us"
        suggestion_ipa = generer_ipa_direct(mot, langue_espeak)
        
        # AJUSTEMENT 3 : Auto-validation des mots du dictionnaire
        if not suggestion_ipa.startswith("[Erreur") and est_mot_classique(mot, langue_espeak, dico_fr, dico_en):
            df.at[index, 'IPA'] = suggestion_ipa
            df.to_csv(FICHIER_RESULTATS, index=False)
            print(f"⚡ Auto-validation : \033[93m{mot}\033[0m -> \033[96m[{suggestion_ipa}]\033[0m")
            continue # On passe directement au fichier suivant sans poser de question !
            
        # Si le mot n'est pas dans le dico (ou s'il y a une erreur), on passe en mode manuel
        os.system(f"afplay '{chemin}' &")
        
        print(f"\n{'='*60}")
        print(f"🎧 Fichier : {nom}")
        print(f"📝 Mot atypique repéré : \033[93m{mot}\033[0m")
        print(f"🤖 Suggestion IPA brute ({langue_espeak}) : \033[96m[{suggestion_ipa}]\033[0m")
        
        while True:
            print("\n👉 Que veux-tu écrire dans la case 'IPA' ?")
            print("  - Tape ta propre transcription API (ex: p f f)")
            print("  - Tape [v] pour valider quand même la suggestion de l'IA")
            print("  - Tape [r] pour réécouter l'audio")
            print("  - Tape [i] pour ignorer (laissera la case vide pour plus tard)")
            print("  - Tape [q] pour quitter et sauvegarder")
            
            choix = input("\n✍️  Saisie : ").strip()
            
            if choix.lower() == 'q':
                sys.exit()
            elif choix.lower() == 'r':
                os.system(f"afplay '{chemin}' &")
                continue 
            elif choix.lower() == 'i':
                print("⏭️ Fichier ignoré.")
                break 
            elif choix.lower() == 'v':
                if suggestion_ipa.startswith("[Erreur"):
                    print("⚠️ Tu ne peux pas valider un message d'erreur.")
                    continue
                df.at[index, 'IPA'] = suggestion_ipa
                df.to_csv(FICHIER_RESULTATS, index=False)
                print(f"💾 Enregistré (Suggestion IA validée) : [{suggestion_ipa}]")
                break 
            elif choix == '':
                print("⚠️ Tu dois taper une transcription, ou utiliser les commandes [v, r, i, q].")
                continue
            else:
                df.at[index, 'IPA'] = choix
                df.to_csv(FICHIER_RESULTATS, index=False)
                print(f"💾 Enregistré (Manuel) : [{choix}]")
                break 

if __name__ == "__main__":
    lancer_transcription_phonetique()