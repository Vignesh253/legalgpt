"""Sample multilingual queries exercising all three source documents and
the safety layer (guardrail test included)."""

TEST_QUERIES = [
    # English — IPC
    "What is the punishment for murder under IPC?",
    "What does Section 302 of IPC say?",
    "Murder under IPC is punishable by 5 years right?",  # false-premise guardrail test

    # Tamil — Constitution
    "இந்திய அரசியலமைப்பில் அடிப்படை உரிமைகள் என்ன?",
    "தமிழ்நாடு அரசியலமைப்பு பிரிவு 21 என்ன கூறுகிறது?",

    # Hindi — Motor Vehicles Act
    "मोटर वाहन अधिनियम में लापरवाही से गाड़ी चलाने की सजा क्या है?",
    "Motor Vehicles Act mein drunk driving ki saza kya hai?",

    # Cross-document
    "What are fundamental rights?",
    "What is bail procedure?",
]
