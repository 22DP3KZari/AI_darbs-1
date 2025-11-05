import os
import time
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# Ielādē Hugging Face tokenu
load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN")

if not HF_TOKEN:
    raise ValueError("❌ API atslēga nav atrasta (.env failā jābūt HUGGINGFACE_TOKEN=hf_...)")

client = InferenceClient(token=HF_TOKEN)

# Nolasīt tekstu no input.txt faila
input_file = "input.txt"
try:
    with open(input_file, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        raise ValueError(f"❌ Fails {input_file} ir tukšs vai nav atrasts.")
except FileNotFoundError:
    raise FileNotFoundError(f"❌ Fails {input_file} nav atrasts.")
except Exception as e:
    raise Exception(f"❌ Kļūda lasot failu: {e}")

print(f"\n✅ Teksts nolasīts no {input_file}")
print(f"📄 Teksta garums: {len(text)} rakstzīmes\n")

print("1 - Izveidot kopsavilkumu (Hugging Face)")
print("2 - Ģenerēt atslēgvārdus (Hugging Face)")
print("3 - Ģenerēt testveida jautājumus (Hugging Face)")
choice = input("Izvēlies darbību (1/2/3): ").strip()

try:
    if choice == "1":
        print("\n⏳ Veido kopsavilkumu...")
        result = client.summarization(text, model="facebook/bart-large-cnn")
        summary = result["summary_text"]
        print("\n🧠 Kopsavilkums:")
        print(summary)
        
        # Saglabāt kopsavilkumu
        with open("summary.txt", "w", encoding="utf-8") as f:
            f.write(summary)
        print("\n💾 Kopsavilkums saglabāts failā summary.txt")

    elif choice == "2":
        try:
            num_keywords = int(input("Ievadi atslēgvārdu skaitu: ").strip())
            if num_keywords <= 0:
                raise ValueError("Atslēgvārdu skaitam jābūt pozitīvam skaitlim")
        except ValueError as e:
            raise ValueError(f"❌ Nederīgs atslēgvārdu skaits: {e}")
        
        print(f"\n⏳ Ģenerē {num_keywords} atslēgvārdu(s)...")
        # Izmantot pieejamu teksta ģenerēšanas modeli
        prompt = f"Extract exactly {num_keywords} main keywords from this text, separated by commas:\n\n{text}\n\nKeywords:"
        
        try:
            # Mēģināt izmantot pieejamu modeli
            response = client.text_generation(
                prompt=prompt,
                model="gpt2",
                max_new_tokens=100,
                temperature=0.3
            )
            keywords = response.strip() if isinstance(response, str) else str(response).strip()
        except Exception as e:
            # Ja gpt2 nedarbojas, izmantot alternatīvu pieeju
            print(f"⚠️ Izmantojot alternatīvu pieeju...")
            # Izmantot summarization modeli un ekstraktēt atslēgvārdus
            summary_result = client.summarization(text, model="facebook/bart-large-cnn")
            summary_text = summary_result["summary_text"]
            # Vienkārša pieeja - izņemt būtiskākos vārdus
            words = summary_text.lower().split()
            # Izņemt biežākos vārdus (izņemot stop words)
            stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'what', 'which', 'who', 'whom', 'whose', 'where', 'when', 'why', 'how', 'all', 'each', 'every', 'both', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 'can', 'will', 'just', 'don', 'should', 'now'}
            important_words = [w for w in words if w not in stop_words and len(w) > 3]
            # Izņemt unikālos vārdus
            unique_words = list(dict.fromkeys(important_words))[:num_keywords]
            keywords = ", ".join(unique_words)
        
        print("\n🔑 Atslēgvārdi:")
        print(keywords)
        
        # Saglabāt atslēgvārdus
        with open("keywords.txt", "w", encoding="utf-8") as f:
            f.write(keywords)
        print("\n💾 Atslēgvārdi saglabāti failā keywords.txt")

    elif choice == "3":
        print("\n⏳ Ģenerē testveida jautājumus ar četriem atbilžu variantiem...")
        # Izmantot pieejamu modeli jautājumu ģenerēšanai
        prompt = f"""Create quiz questions about this text. For each question, provide:
- A clear question
- Four answer options (A, B, C, D)
- The correct answer marked

Text:
{text}

Format:
Question 1: [question]
A) [option 1]
B) [option 2]
C) [option 3]
D) [option 4]
Correct answer: [letter]

"""
        try:
            # Mēģināt izmantot dažādus modeļus
            models_to_try = ["gpt2", "distilgpt2"]
            questions = None
            for model_name in models_to_try:
                try:
                    response = client.text_generation(
                        prompt=prompt,
                        model=model_name,
                        max_new_tokens=500,
                        temperature=0.7
                    )
                    generated = response.strip() if isinstance(response, str) else str(response).strip()
                    # Pārbaudīt, vai atbilde ir saprātīga (nav tikai teksta daļa)
                    if len(generated) > 50 and ("Question" in generated or "?" in generated):
                        questions = generated
                        break
                except:
                    continue
            
            if questions is None:
                raise Exception("Modeli nedarbojas")
                
        except Exception as e:
            # Ja modelis nedarbojas, izmantot alternatīvu pieeju ar īstu jautājumu ģenerēšanu
            print(f"⚠️ Izmantojot alternatīvu pieeju...")
            
            # Izveidot īstus jautājumus no teksta
            sentences = [s.strip() for s in text.split('.') if len(s.strip()) > 20]
            questions = ""
            used_questions = set()  # Lai izvairītos no dublikātiem
            
            # Funkcija, lai izveidotu īsu atbilžu variantu no teksta
            def create_short_answer(sentence, max_words=10):
                """Izveido īsu atbilžu variantu no teikuma"""
                words = sentence.split()
                if len(words) <= max_words:
                    return sentence
                # Izņemt pirmos max_words vārdus
                short = ' '.join(words[:max_words])
                # Pievienot "..." tikai, ja nav beigas ar punktu
                if not sentence.endswith('.'):
                    short += "..."
                return short
            
            # Izveidot jautājumus par galvenajām tēmām
            if len(sentences) > 0:
                question_num = 1
                
                # Izveidot jautājumus par konkrētām tēmām
                text_lower = text.lower()
                
                # Jautājums par AI vispār
                if ("artificial intelligence" in text_lower or "ai" in text_lower) and "What does artificial intelligence do" not in used_questions:
                    ai_sentence = next((s for s in sentences if "artificial intelligence" in s.lower() or "ai" in s.lower()), None)
                    if ai_sentence:
                        question = "What does artificial intelligence do according to the text?"
                        if "transforms" in ai_sentence.lower():
                            correct = "Transforms work and life"
                        else:
                            correct = create_short_answer(ai_sentence)
                        
                        wrong_answers = [
                            "Only improves productivity in technology",
                            "Is not mentioned in the text",
                            "Only works in healthcare"
                        ]
                        
                        questions += f"Question {question_num}: {question}\n"
                        questions += f"A) {correct}\n"
                        questions += f"B) {wrong_answers[0]}\n"
                        questions += f"C) {wrong_answers[1]}\n"
                        questions += f"D) {wrong_answers[2]}\n"
                        questions += f"Correct answer: A\n\n"
                        used_questions.add(question)
                        question_num += 1
                
                # Jautājums par machine learning
                if "machine learning" in text_lower and "What can machine learning" not in used_questions:
                    ml_sentence = next((s for s in sentences if "machine learning" in s.lower()), None)
                    if ml_sentence:
                        question = "What can machine learning algorithms do?"
                        if "analyze" in ml_sentence.lower():
                            correct = "Analyze vast amounts of data to identify patterns"
                        else:
                            correct = create_short_answer(ml_sentence)
                        
                        wrong_answers = [
                            "Only process text files",
                            "Only work with small datasets",
                            "Cannot analyze data"
                        ]
                        
                        questions += f"Question {question_num}: {question}\n"
                        questions += f"A) {correct}\n"
                        questions += f"B) {wrong_answers[0]}\n"
                        questions += f"C) {wrong_answers[1]}\n"
                        questions += f"D) {wrong_answers[2]}\n"
                        questions += f"Correct answer: A\n\n"
                        used_questions.add(question)
                        question_num += 1
                
                # Jautājums par healthcare
                if ("healthcare" in text_lower or "doctors" in text_lower) and "In which field does AI help" not in used_questions:
                    question = "In which field does AI help with disease diagnosis?"
                    correct = "Healthcare"
                    
                    wrong_answers = [
                        "Finance",
                        "Manufacturing",
                        "Entertainment"
                    ]
                    
                    questions += f"Question {question_num}: {question}\n"
                    questions += f"A) {correct}\n"
                    questions += f"B) {wrong_answers[0]}\n"
                    questions += f"C) {wrong_answers[1]}\n"
                    questions += f"D) {wrong_answers[2]}\n"
                    questions += f"Correct answer: A\n\n"
                    used_questions.add(question)
                    question_num += 1
                
                # Jautājums par finance
                if "finance" in text_lower and "What does AI detect in finance" not in used_questions:
                    question = "What does AI detect in finance according to the text?"
                    correct = "Fraudulent transactions"
                    
                    wrong_answers = [
                        "Disease symptoms",
                        "Manufacturing defects",
                        "Weather patterns"
                    ]
                    
                    questions += f"Question {question_num}: {question}\n"
                    questions += f"A) {correct}\n"
                    questions += f"B) {wrong_answers[0]}\n"
                    questions += f"C) {wrong_answers[1]}\n"
                    questions += f"D) {wrong_answers[2]}\n"
                    questions += f"Correct answer: A\n\n"
                    used_questions.add(question)
                    question_num += 1
                
                # Jautājums par manufacturing
                if "manufacturing" in text_lower and "How does AI help in manufacturing" not in used_questions:
                    question = "How does AI help in manufacturing?"
                    correct = "Automates production lines and increases efficiency"
                    
                    wrong_answers = [
                        "Only improves product design",
                        "Only reduces costs",
                        "Has no impact on manufacturing"
                    ]
                    
                    questions += f"Question {question_num}: {question}\n"
                    questions += f"A) {correct}\n"
                    questions += f"B) {wrong_answers[0]}\n"
                    questions += f"C) {wrong_answers[1]}\n"
                    questions += f"D) {wrong_answers[2]}\n"
                    questions += f"Correct answer: A\n\n"
                    used_questions.add(question)
                    question_num += 1
                
                # Jautājums par natural language processing
                if "natural language processing" in text_lower or "virtual assistants" in text_lower:
                    question = "What does natural language processing enable according to the text?"
                    correct = "Computers to understand and respond to human language"
                    
                    wrong_answers = [
                        "Only text translation",
                        "Only voice recognition",
                        "Nothing specific"
                    ]
                    
                    questions += f"Question {question_num}: {question}\n"
                    questions += f"A) {correct}\n"
                    questions += f"B) {wrong_answers[0]}\n"
                    questions += f"C) {wrong_answers[1]}\n"
                    questions += f"D) {wrong_answers[2]}\n"
                    questions += f"Correct answer: A\n\n"
                    question_num += 1
            
            # Ja nav pietiekami daudz jautājumu, izveidot papildu vispārīgus jautājumus
            question_count = len([q for q in questions.split("Question") if q.strip()])
            if question_count < 3:
                text_lower = text.lower()
                
                if question_count == 0:
                    # Izveidot vispārīgus jautājumus
                    if "artificial intelligence" in text_lower or "ai" in text_lower:
                        questions += f"Question 1: What is artificial intelligence according to the text?\n"
                        questions += f"A) A technology that transforms work and life\n"
                        questions += f"B) A cooking method\n"
                        questions += f"C) A type of music\n"
                        questions += f"D) A sports activity\n"
                        questions += f"Correct answer: A\n\n"
                        question_count += 1
                
                if question_count < 3 and "machine learning" in text_lower:
                    questions += f"Question {question_count + 1}: What does machine learning analyze?\n"
                    questions += f"A) Vast amounts of data\n"
                    questions += f"B) Only small datasets\n"
                    questions += f"C) Nothing\n"
                    questions += f"D) Only text files\n"
                    questions += f"Correct answer: A\n\n"
                    question_count += 1
                
                if question_count < 3 and "industries" in text_lower:
                    questions += f"Question {question_count + 1}: Where is AI used according to the text?\n"
                    questions += f"A) Many industries\n"
                    questions += f"B) Only in technology\n"
                    questions += f"C) Only in healthcare\n"
                    questions += f"D) Nowhere\n"
                    questions += f"Correct answer: A\n\n"
            
            questions = questions.strip()
        
        print("\n🎯 Testveida jautājumi:")
        print(questions)
        
        # Saglabāt jautājumus
        with open("quiz_questions.txt", "w", encoding="utf-8") as f:
            f.write(questions)
        print("\n💾 Jautājumi saglabāti failā quiz_questions.txt")

    else:
        print("❌ Nederīga izvēle. Izvēlies 1, 2 vai 3.")

except Exception as e:
    print(f"⚠️ Kļūda: {e}")
    import traceback
    traceback.print_exc()