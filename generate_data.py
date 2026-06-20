import pandas as pd
import random

def generate_large_dataset():
    data = []
    
    # Define some templates and words for each language
    languages = {
        "en": {
            "toxic": ["fuck", "bitch", "asshole", "shit", "bastard", "idiot", "loser", "hate", "kill"],
            "safe": ["Hello", "How are you?", "Have a nice day", "Good morning", "I like this", "Great work", "Thanks"],
            "templates_toxic": ["You are a {word}", "I {word} you", "This is {word}", "Stop being a {word}"],
            "templates_safe": ["{word}", "Hey, {word}", "I just want to say {word}"]
        },
        "fr": {
            "toxic": ["merde", "putain", "salope", "connard", "enculé", "abruti", "salaud", "pute"],
            "safe": ["Bonjour", "Comment ça va?", "Merci beaucoup", "Bonne journée", "J'aime ça", "Excellent travail", "Salut"],
            "templates_toxic": ["Tu es un {word}", "C'est {word}", "Va te faire {word}", "Quel {word}"],
            "templates_safe": ["{word}", "Merci, {word}", "Je vous dis {word}"]
        },
        "de": {
            "toxic": ["scheiße", "ficker", "hurensohn", "schlampe", "arschloch", "bastard", "idiot", "depp"],
            "safe": ["Guten Tag", "Wie geht es Ihnen?", "Vielen Dank", "Schönen Tag noch", "Ich mag das", "Gute Arbeit", "Hallo"],
            "templates_toxic": ["Du bist ein {word}", "Das ist {word}", "Halt den Mund, {word}", "So ein {word}"],
            "templates_safe": ["{word}", "Danke, {word}", "Ich wünsche {word}"]
        },
        "es": {
            "toxic": ["mierda", "puta", "cabrón", "pendejo", "idiota", "imbécil", "basura", "asco"],
            "safe": ["Hola", "¿Cómo estás?", "Muchas gracias", "Buen día", "Me gusta esto", "Buen trabajo", "Saludos"],
            "templates_toxic": ["Eres un {word}", "Esto es una {word}", "Vete a la {word}", "Qué {word}"],
            "templates_safe": ["{word}", "Gracias, {word}", "Te deseo {word}"]
        },
        "it": {
            "toxic": ["merda", "cazzo", "vaffanculo", "stronzo", "puttana", "coglione", "cretino", "scemo"],
            "safe": ["Buongiorno", "Come va?", "Grazie mille", "Buona giornata", "Mi piace questo", "Ottimo lavoro", "Ciao"],
            "templates_toxic": ["Sei un {word}", "Che {word}", "Vai a quel {word}", "Questa è {word}"],
            "templates_safe": ["{word}", "Grazie, {word}", "Ti dico {word}"]
        },
        "pt": {
            "toxic": ["porra", "caralho", "merda", "puta", "idiota", "estúpido", "babaca", "lixo"],
            "safe": ["Olá", "Tudo bem?", "Muito obrigado", "Bom dia", "Gosto disto", "Bom trabalho", "Saudações"],
            "templates_toxic": ["Você é um {word}", "Isso é {word}", "Vá para a {word}", "Que {word}"],
            "templates_safe": ["{word}", "Obrigado, {word}", "Desejo {word}"]
        },
        "hi": { # Simplified Hindi/Hinglish
            "toxic": ["chutiya", "kamina", "sala", "gadha", "pagal", "badtamiz"],
            "safe": ["Namaste", "Kya haal hai?", "Dhanyawad", "Shubh din", "Acha kaam", "Pranam"],
            "templates_toxic": ["Tu {word} hai", "Abey {word}", "Ek number ka {word}", "Chup kar {word}"],
            "templates_safe": ["{word}", "Ji {word}", "Aapko {word}"]
        }
    }

    for lang, content in languages.items():
        # Generate toxic examples
        for _ in range(25):
            template = random.choice(content["templates_toxic"])
            word = random.choice(content["toxic"])
            data.append({"text": template.format(word=word), "hate_label": 1})
        
        # Generate safe examples
        for _ in range(25):
            template = random.choice(content["templates_safe"])
            word = random.choice(content["safe"])
            data.append({"text": template.format(word=word), "hate_label": 0})

    df = pd.DataFrame(data)
    # Shuffle
    df = df.sample(frac=1).reset_index(drop=True)
    df.to_csv("data/large_multilingual_dataset.csv", index=False)
    print(f"Generated {len(df)} examples in data/large_multilingual_dataset.csv")

if __name__ == "__main__":
    generate_large_dataset()
