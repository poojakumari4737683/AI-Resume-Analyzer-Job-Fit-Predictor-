def detect_fake_resume(text):

    suspicious_words = [
        "expert in everything",
        "100 years experience",
        "guaranteed success"
    ]

    for word in suspicious_words:

        if word in text.lower():

            return "Suspicious Resume"

    return "Looks Genuine"