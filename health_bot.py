import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Dense, GRU
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import json

# ---------------------------
# 1. Dataset (60 healthcare Q&A pairs)
# ---------------------------
questions = [
    "what is fever",
    "what is headache",
    "how to reduce fever",
    "how to reduce stress",
    "what is cold",
    "what causes cough",
    "how to treat cough",
    "what is flu",
    "what are symptoms of flu",
    "how many hours sleep needed",
    "how to lower blood pressure",
    "what is diabetes",
    "what are symptoms of diabetes",
    "what is high cholesterol",
    "how to reduce cholesterol",
    "what is asthma",
    "how to manage asthma",
    "what is a sore throat",
    "how to treat sore throat",
    "what is dehydration",
    "how to prevent dehydration",
    "what is anemia",
    "how to treat anemia",
    "what is allergy",
    "how to treat allergy",
    "what is infection",
    "how to prevent infection",
    "what is indigestion",
    "how to reduce indigestion",
    "what is constipation",
    "how to treat constipation",
    "what is diarrhea",
    "how to manage diarrhea",
    "what is anxiety",
    "how to reduce anxiety",
    "what is depression",
    "how to seek help for depression",
    "what is pneumonia",
    "what are signs of pneumonia",
    "what is heart attack",
    "what to do in heart attack",
    "what is stroke",
    "what are stroke symptoms",
    "what is vaccination",
    "why vaccination important",
    "what is a headache after screen time",
    "how to avoid screen time headache",
    "what is UV protection",
    "how to protect from sun",
    "what is healthy diet",
    "what is BMI",
    "how to calculate BMI",
    "what is pregnancy care",
    "how to take care during pregnancy",
    "what is first aid for burns",
    "how to treat minor burns",
    "what is Otitis (ear infection)",
    "how to care for ear pain",
    "what is insomnia",
    "how to improve sleep quality"
]

answers = [
    "<start> fever is when body temperature is higher than normal, often due to infection <end>",
    "<start> headache is pain in the head that can be caused by stress, dehydration or illness <end>",
    "<start> rest, drink fluids, and take fever reducing medicines if needed; see a doctor if high <end>",
    "<start> manage stress with deep breathing, sleep, exercise and talking to someone <end>",
    "<start> common cold is a viral infection causing runny nose, sneezing and sore throat <end>",
    "<start> cough can be caused by cold, infection, allergies or irritation in airways <end>",
    "<start> drink warm fluids, rest, steam inhalation and consult doctor if persistent <end>",
    "<start> flu is influenza, a viral illness with fever, body aches and cough <end>",
    "<start> flu symptoms include fever, cough, sore throat, body aches and fatigue <end>",
    "<start> adults generally need 7 to 9 hours of sleep per night for good health <end>",
    "<start> lower blood pressure with healthy diet, less salt, exercise and doctor advice <end>",
    "<start> diabetes is a condition where blood sugar is too high due to insulin problems <end>",
    "<start> diabetes symptoms include frequent urination, thirst, fatigue and weight changes <end>",
    "<start> high cholesterol is high levels of fats in blood that raise heart disease risk <end>",
    "<start> reduce cholesterol with healthy diet, exercise and medications if doctor prescribes <end>",
    "<start> asthma is a lung condition causing wheeze, cough and breathing difficulty <end>",
    "<start> manage asthma with inhalers, avoiding triggers and following medical advice <end>",
    "<start> sore throat is pain or scratchiness in the throat often due to infection <end>",
    "<start> rest, warm salt water gargle, fluids and see a doctor if severe <end>",
    "<start> dehydration is when the body loses more fluid than it takes in <end>",
    "<start> prevent dehydration by drinking water regularly, especially in heat or illness <end>",
    "<start> anemia is low hemoglobin causing tiredness and weakness <end>",
    "<start> treat anemia with iron rich foods, supplements and doctor guidance <end>",
    "<start> allergy is immune reaction to substances like pollen or dust causing symptoms <end>",
    "<start> allergy can be treated with antihistamines and avoiding triggers; see doctor <end>",
    "<start> infection is when harmful organisms enter the body and cause illness <end>",
    "<start> prevent infection with hand washing, hygiene and keeping wounds clean <end>",
    "<start> indigestion is discomfort after eating often with bloating or heartburn <end>",
    "<start> reduce indigestion by eating slowly, avoiding spicy food and small meals <end>",
    "<start> constipation is infrequent or hard bowel movements often resolved with fiber and fluids <end>",
    "<start> treat constipation with more water, fiber, exercise and mild laxatives if needed <end>",
    "<start> diarrhea is frequent watery stools often due to infection or food issues <end>",
    "<start> manage diarrhea with fluids, oral rehydration and see doctor if severe <end>",
    "<start> anxiety is excessive worry that affects daily life <end>",
    "<start> reduce anxiety with breathing exercises, therapy and professional help if needed <end>",
    "<start> depression is persistent low mood and loss of interest; seek support and treatment <end>",
    "<start> seek help for depression from a doctor, counselor and trusted people <end>",
    "<start> pneumonia is infection of lungs causing cough, fever and breathing trouble <end>",
    "<start> signs include high fever, productive cough, chest pain and difficulty breathing <end>",
    "<start> heart attack is blockage of blood to heart causing chest pain, sweating and nausea <end>",
    "<start> call emergency services, keep person calm and give aspirin if advised <end>",
    "<start> stroke happens when blood flow to brain is interrupted causing sudden weakness or slurred speech <end>",
    "<start> signs include face droop, arm weakness and speech difficulty — call emergency <end>",
    "<start> vaccination is giving a vaccine to protect against infectious diseases <end>",
    "<start> vaccination prevents serious illness and protects the community <end>",
    "<start> screen time headache is pain from eye strain and poor posture from devices <end>",
    "<start> avoid by taking breaks, good lighting and adjusting screen settings <end>",
    "<start> UV protection means protecting skin and eyes from ultraviolet rays <end>",
    "<start> protect with sunscreen, hats, sunglasses and avoiding peak sun hours <end>",
    "<start> healthy diet includes variety of vegetables, fruits, protein and whole grains <end>",
    "<start> BMI is body mass index, a ratio of weight to height used to assess body size <end>",
    "<start> calculate BMI by dividing weight in kg by height in meters squared <end>",
    "<start> pregnancy care includes regular checkups, healthy diet and avoiding harmful substances <end>",
    "<start> during pregnancy take prenatal vitamins, follow doctor advice and rest <end>",
    "<start> first aid for burns: cool with running water, cover loosely and seek help for serious burns <end>",
    "<start> treat minor burns with cool water, clean covering and pain relief if needed <end>",
    "<start> otitis or ear infection is pain often with fever and reduced hearing <end>",
    "<start> care for ear pain with warm compress and consult a doctor for persistent cases <end>",
    "<start> insomnia is difficulty falling or staying asleep <end>",
    "<start> improve sleep with regular routine, less caffeine and good sleep habits <end>"
]

# ---------------------------
# 2. Tokenization
# ---------------------------
tokenizer = Tokenizer(filters='', oov_token=None)  # keep punctuation minimal, keep <start>/<end>
tokenizer.fit_on_texts(questions + answers)
word_index = tokenizer.word_index
vocab_size = len(word_index) + 1

# Convert text to sequences
encoder_input_seq = tokenizer.texts_to_sequences(questions)
decoder_input_seq = tokenizer.texts_to_sequences(answers)

# Create decoder target sequences by removing the <start> token (shifted)
decoder_target_seq = []
for ans in answers:
    # remove <start> (first token) and keep rest (including <end>)
    tokens = ans.split()
    if tokens[0].lower() == "<start>":
        shifted = ' '.join(tokens[1:])
    else:
        shifted = ' '.join(tokens)
    seq = tokenizer.texts_to_sequences([shifted])[0]
    decoder_target_seq.append(seq)

# Padding
max_len = 20
encoder_input = pad_sequences(encoder_input_seq, maxlen=max_len, padding='post')
decoder_input = pad_sequences(decoder_input_seq, maxlen=max_len, padding='post')
decoder_target = pad_sequences(decoder_target_seq, maxlen=max_len, padding='post')

# ---------------------------
# 3. Create GRU Seq2Seq Model
# ---------------------------
embed_dim = 128
gru_units = 128

# Encoder
encoder_inputs = Input(shape=(max_len,), name='encoder_inputs')
enc_emb = Embedding(vocab_size, embed_dim, mask_zero=True, name='encoder_embedding')(encoder_inputs)
encoder_gru = GRU(gru_units, return_state=True, name='encoder_gru')
encoder_output, state_h = encoder_gru(enc_emb)

# Decoder
decoder_inputs = Input(shape=(max_len,), name='decoder_inputs')
dec_emb = Embedding(vocab_size, embed_dim, mask_zero=True, name='decoder_embedding')(decoder_inputs)
decoder_gru = GRU(gru_units, return_sequences=True, name='decoder_gru')
decoder_outputs = decoder_gru(dec_emb, initial_state=[state_h])
decoder_dense = Dense(vocab_size, activation='softmax', name='decoder_dense')
outputs = decoder_dense(decoder_outputs)

# Final Model
model = Model([encoder_inputs, decoder_inputs], outputs)
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
model.summary()

# ---------------------------
# 4. Train Model
# ---------------------------
# decoder_target needs shape (samples, timesteps) for sparse_categorical_crossentropy
# If your Keras version expects (samples, timesteps, 1) you can expand dims:
# decoder_target_exp = np.expand_dims(decoder_target, -1)
# Here sparse_categorical_crossentropy accepts (samples, timesteps) labels.

epochs = 300  # adjust based on compute; try 200-500
model.fit([encoder_input, decoder_input], decoder_target, epochs=epochs, batch_size=8, verbose=1)

# Optionally save model and tokenizer
model.save("health_gru_seq2seq.h5")
with open("tokenizer.json", "w", encoding="utf-8") as f:
    f.write(json.dumps(tokenizer.to_json(), ensure_ascii=False))

# ---------------------------
# 5. Prediction Function (step-by-step decoder)
# ---------------------------
reverse_word_index = {i: w for w, i in word_index.items()}

def clean_text(txt):
    return txt.lower().strip()

def chatbot_response(user_input, max_dec_len=20):
    user_input = clean_text(user_input)
    seq = tokenizer.texts_to_sequences([user_input])
    seq = pad_sequences(seq, maxlen=max_len, padding='post')

    # Start token id
    start_id = tokenizer.word_index.get('<start>')
    if start_id is None:
        return "Sorry, tokenizer missing <start> token."

    target_seq = [start_id]
    decoded_words = []

    for i in range(max_dec_len):
        dec_input = pad_sequences([target_seq], maxlen=max_len, padding='post')
        preds = model.predict([seq, dec_input], verbose=0)  # shape (1, max_len, vocab)
        # we want the prediction for the current position (len(target_seq)-1)
        pos = len(target_seq) - 1
        predicted_id = np.argmax(preds[0, pos])
        word = reverse_word_index.get(predicted_id, "")

        if word == "" or word == "<end>":
            break

        decoded_words.append(word)
        target_seq.append(predicted_id)

    return " ".join(decoded_words)

# ---------------------------
# 6. Test Chatbot (interactive)
# ---------------------------
print("Chatbot ready! Type 'exit' to quit.")
while True:
    q = input("\nYou: ").strip()
    if q.lower() == "exit":
        break
    print("Bot:", chatbot_response(q))
